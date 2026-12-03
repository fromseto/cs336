"""Local multi-GPU DDP training launcher using the unmodified cs336_basics model & optimizer."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache_a4")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/inductor_cache_a4")

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributed import destroy_process_group, init_process_group
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoTokenizer

from cs336_basics.data import get_batch
from cs336_basics.model import BasicsTransformerLM
from cs336_basics.optimizer import get_cosine_lr
from cs336_basics.train_config import ModelConfig, TrainingConfig

if torch.cuda.is_available():
    torch.set_float32_matmul_precision("high")


@torch.no_grad()
def evaluate_validation(
    model: torch.nn.Module,
    dev_data: np.ndarray,
    batch_size: int,
    eval_iters: int,
    device: str,
    context_length: int,
    amp_ctx,
    eval_seed: int = 12345,
) -> float:
    model.eval()
    rng_state = torch.get_rng_state()
    torch.manual_seed(eval_seed)
    total_loss = 0.0
    for _ in range(eval_iters):
        bx, by = get_batch(dev_data, batch_size=batch_size, context_length=context_length, device=device)
        with amp_ctx:
            logits = model(bx)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), by.view(-1))
        total_loss += float(loss.item())
    torch.set_rng_state(rng_state)
    model.train()
    return total_loss / eval_iters


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-bin", type=Path, required=True)
    parser.add_argument("--valid-bin", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-steps", type=int, default=2000)
    parser.add_argument("--micro-batch-size", type=int, default=16)
    parser.add_argument("--grad-accum-steps", type=int, default=8)
    parser.add_argument("--eval-interval", type=int, default=200)
    parser.add_argument("--eval-iters", type=int, default=200)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--save-model", action="store_true")
    args = parser.parse_args()

    model_cfg = ModelConfig()
    train_cfg = TrainingConfig()

    is_ddp = int(os.environ.get("RANK", -1)) != -1
    if is_ddp:
        ddp_rank = int(os.environ["RANK"])
        ddp_local_rank = int(os.environ["LOCAL_RANK"])
        ddp_world_size = int(os.environ["WORLD_SIZE"])
        device = f"cuda:{ddp_local_rank}"
        torch.cuda.set_device(device)
        init_process_group(backend="nccl", device_id=torch.device(device))
        seed = train_cfg.seed + ddp_rank
        is_master = ddp_rank == 0
    else:
        ddp_local_rank = 0
        ddp_world_size = 1
        device = "cuda:0"
        seed = train_cfg.seed
        is_master = True

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    train_data = np.memmap(args.train_bin, dtype=np.uint16, mode="r")
    dev_data = np.memmap(args.valid_bin, dtype=np.uint16, mode="r")

    tokens_per_step = args.grad_accum_steps * ddp_world_size * args.micro_batch_size * model_cfg.context_length
    total_train_tokens = tokens_per_step * args.train_steps

    raw_model = BasicsTransformerLM(
        vocab_size=model_cfg.vocab_size,
        context_length=model_cfg.context_length,
        d_model=model_cfg.d_model,
        num_layers=model_cfg.num_layers,
        num_heads=model_cfg.num_heads,
        d_ff=model_cfg.d_ff,
        rope_theta=model_cfg.rope_theta,
    ).to(device)

    total_params = sum(p.numel() for p in raw_model.parameters())
    non_emb_params = raw_model.get_num_params(non_embedding=True)

    if is_master:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "model_config.json").write_text(json.dumps(raw_model.config, indent=2), encoding="utf-8")
        print(
            f"[init] world_size={ddp_world_size} total_params={total_params / 1e6:.2f}M "
            f"(non_emb={non_emb_params / 1e6:.2f}M) train_bin_tokens={len(train_data):,} "
            f"valid_bin_tokens={len(dev_data):,}",
            flush=True,
        )
        print(
            f"[init] steps={args.train_steps} micro_bs={args.micro_batch_size} grad_accum={args.grad_accum_steps} "
            f"tokens/step={tokens_per_step:,} total_sampled_tokens={total_train_tokens:,}",
            flush=True,
        )

    model: torch.nn.Module = raw_model
    if not args.no_compile:
        model = torch.compile(model)
    if is_ddp:
        model = DDP(model, device_ids=[ddp_local_rank])

    param_dict = {pn: p for pn, p in model.named_parameters() if p.requires_grad}
    optim_groups = [
        {"params": [p for p in param_dict.values() if p.dim() >= 2], "weight_decay": train_cfg.weight_decay},
        {"params": [p for p in param_dict.values() if p.dim() < 2], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(
        optim_groups,
        lr=train_cfg.lr,
        betas=(train_cfg.adam_beta1, train_cfg.adam_beta2),
        eps=train_cfg.adam_eps,
        fused=True,
    )

    amp_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    metrics_path = args.output_dir / "train_metrics.json"
    train_history: list[dict] = []
    eval_history: list[dict] = []
    best_val_loss = float("inf")
    best_val_step = 0

    t_start = time.perf_counter()

    # Step 0 validation evaluation (use unwrapped raw_model to avoid DDP collective mismatch)
    if is_master:
        val0 = evaluate_validation(
            model=raw_model,
            dev_data=dev_data,
            batch_size=args.eval_batch_size,
            eval_iters=args.eval_iters,
            device=device,
            context_length=model_cfg.context_length,
            amp_ctx=amp_ctx,
        )
        best_val_loss = val0
        eval_history.append(
            {
                "step": 0,
                "tokens_seen": 0,
                "val_loss": round(val0, 5),
                "val_ppl": round(math.exp(min(val0, 20.0)), 3),
                "wall_sec": round(time.perf_counter() - t_start, 2),
            }
        )
        print(f"[eval] step=0 val_loss={val0:.4f} val_ppl={math.exp(min(val0, 20.0)):.2f}", flush=True)

    if is_ddp:
        torch.distributed.barrier()

    batch_x, batch_y = get_batch(
        train_data, batch_size=args.micro_batch_size, context_length=model_cfg.context_length, device=device
    )

    warmup_iters = int(args.train_steps * train_cfg.warmup_ratio)
    for step in range(args.train_steps):
        lr = get_cosine_lr(
            step,
            max_learning_rate=train_cfg.lr,
            min_learning_rate=train_cfg.lr * 0.1,
            warmup_iters=warmup_iters,
            cosine_cycle_iters=args.train_steps,
        )
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        accum_loss = 0.0
        for micro_idx in range(args.grad_accum_steps):
            if is_ddp:
                model.require_backward_grad_sync = micro_idx == args.grad_accum_steps - 1
            with amp_ctx:
                logits = model(batch_x)
                next_bx, next_by = get_batch(
                    train_data,
                    batch_size=args.micro_batch_size,
                    context_length=model_cfg.context_length,
                    device=device,
                )
                loss = (
                    F.cross_entropy(logits.view(-1, logits.size(-1)), batch_y.view(-1))
                    / args.grad_accum_steps
                )
            loss.backward()
            accum_loss += float(loss.item())
            batch_x, batch_y = next_bx, next_by

        if train_cfg.max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.max_grad_norm)

        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        step_num = step + 1
        tokens_seen = step_num * tokens_per_step
        elapsed = time.perf_counter() - t_start

        if is_master and (step_num == 1 or step_num % args.log_interval == 0 or step_num == args.train_steps):
            tok_s = tokens_seen / max(elapsed, 1e-6)
            eta_min = (args.train_steps - step_num) * (elapsed / step_num) / 60.0
            train_history.append(
                {
                    "step": step_num,
                    "tokens_seen": tokens_seen,
                    "train_loss": round(accum_loss, 5),
                    "lr": lr,
                    "wall_sec": round(elapsed, 2),
                }
            )
            print(
                f"[train] step={step_num}/{args.train_steps} loss={accum_loss:.4f} lr={lr:.2e} "
                f"tok={tokens_seen / 1e6:.1f}M speed={tok_s / 1e3:.1f}k tok/s elapsed={elapsed / 60:.1f}m eta={eta_min:.1f}m",
                flush=True,
            )

        if step_num % args.eval_interval == 0 or step_num == args.train_steps:
            if is_master:
                val_loss = evaluate_validation(
                    model=raw_model,
                    dev_data=dev_data,
                    batch_size=args.eval_batch_size,
                    eval_iters=args.eval_iters,
                    device=device,
                    context_length=model_cfg.context_length,
                    amp_ctx=amp_ctx,
                )
                val_ppl = math.exp(min(val_loss, 20.0))
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_val_step = step_num
                eval_history.append(
                    {
                        "step": step_num,
                        "tokens_seen": tokens_seen,
                        "val_loss": round(val_loss, 5),
                        "val_ppl": round(val_ppl, 3),
                        "wall_sec": round(time.perf_counter() - t_start, 2),
                    }
                )
                print(
                    f"[eval] step={step_num} tokens={tokens_seen / 1e6:.1f}M "
                    f"val_loss={val_loss:.4f} val_ppl={val_ppl:.2f} (best={best_val_loss:.4f} @ step {best_val_step})",
                    flush=True,
                )
                metrics_path.write_text(
                    json.dumps(
                        {
                            "model_config": asdict(model_cfg),
                            "train_config": asdict(train_cfg),
                            "local_args": {
                                "world_size": ddp_world_size,
                                "train_steps": args.train_steps,
                                "micro_batch_size": args.micro_batch_size,
                                "grad_accum_steps": args.grad_accum_steps,
                                "tokens_per_step": tokens_per_step,
                                "total_sampled_tokens": total_train_tokens,
                                "train_bin_tokens": int(len(train_data)),
                                "valid_bin_tokens": int(len(dev_data)),
                                "eval_iters": args.eval_iters,
                                "eval_batch_size": args.eval_batch_size,
                            },
                            "total_params": total_params,
                            "non_embedding_params": non_emb_params,
                            "best_val_loss": round(best_val_loss, 5),
                            "best_val_ppl": round(math.exp(min(best_val_loss, 20.0)), 3),
                            "best_val_step": best_val_step,
                            "total_wall_sec": round(time.perf_counter() - t_start, 2),
                            "train_history": train_history,
                            "eval_history": eval_history,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            if is_ddp:
                torch.distributed.barrier()

    if is_master:
        # Generate a few qualitative samples
        tok_dir = Path(__file__).resolve().parent.parent / "local-shared-data/gpt2-tokenizer"
        tok_src = str(tok_dir) if (tok_dir / "tokenizer.json").exists() else "gpt2"
        tokenizer = AutoTokenizer.from_pretrained(tok_src)
        raw_model.eval()
        samples = []
        prompts = [
            "Linda was on a walk in the park",
            "In recent years, scientists have discovered that",
            "The history of modern computing began in",
        ]
        for prompt in prompts:
            pids = torch.tensor(tokenizer.encode(prompt), device=device, dtype=torch.long)
            with amp_ctx:
                out_ids = raw_model.generate(
                    pids, max_new_tokens=100, temperature=0.7, top_k=50, eos_token_id=tokenizer.eos_token_id
                )
            gen = tokenizer.decode(out_ids[0].tolist())
            samples.append({"prompt": prompt, "generated": gen})
            print(f"[sample] {prompt} -> {gen[:200]}", flush=True)

        data = json.loads(metrics_path.read_text(encoding="utf-8"))
        data["samples"] = samples
        metrics_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

        if args.save_model:
            ckpt_path = args.output_dir / "model_bf16.pt"
            torch.save({k: v.to(torch.bfloat16) for k, v in raw_model.state_dict().items()}, ckpt_path)
            print(f"[save] wrote bf16 checkpoint to {ckpt_path} ({ckpt_path.stat().st_size / 1e6:.1f} MB)", flush=True)

    if is_ddp:
        destroy_process_group()


if __name__ == "__main__":
    main()
