"""Custom PyTorch supervised fine-tuning (SFT) script for Section 4.2.2 (no HF Trainer).

Uses `PackedSFTDataset` and `iterate_batches` from `cs336_alignment.safety`.
Default hyperparameters follow the handout: seq_length=512, total batch_size=32,
lr=2e-5, cosine decay, 3% linear warmup, weight_decay=0.1, grad clipping=1.0.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Subset
from transformers import AutoModelForCausalLM, AutoTokenizer

from cs336_alignment.safety import PackedSFTDataset, iterate_batches


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cosine_lr(step: int, total_steps: int, base_lr: float, warmup_ratio: float = 0.03, min_lr_ratio: float = 0.1) -> float:
    warmup_steps = max(1, int(total_steps * warmup_ratio))
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


@torch.no_grad()
def evaluate_loss(model: torch.nn.Module, val_loader, device: torch.device, max_batches: int | None = None) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for b_idx, batch in enumerate(val_loader):
        if max_batches is not None and b_idx >= max_batches:
            break
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        logits = model(input_ids).logits
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1), reduction="sum")
        total_loss += float(loss.item())
        total_tokens += labels.numel()
    model.train()
    return total_loss / max(1, total_tokens)


def prepare_subset_jsonl_gz(src: Path, dst: Path, max_docs: int, seed: int) -> Path:
    rows = []
    with gzip.open(src, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(line)
    rng = random.Random(seed)
    rng.shuffle(rows)
    selected = rows[:max_docs]
    dst.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(dst, "wt", encoding="utf-8") as f:
        f.writelines(selected)
    return dst


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="/tmp/a5_hf_cache/models/OLMo-2-0425-1B")
    parser.add_argument(
        "--train-path",
        type=Path,
        default=Path("data/safety_augmented_ultrachat_200k_single_turn/train.jsonl.gz"),
    )
    parser.add_argument(
        "--val-path",
        type=Path,
        default=Path("data/safety_augmented_ultrachat_200k_single_turn/test.jsonl.gz"),
    )
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("/tmp/a5_checkpoints/olmo2_1b_sft"))
    parser.add_argument("--log-dir", type=Path, default=Path("results/supplement/sft"))
    parser.add_argument("--seq-length", type=int, default=512)
    parser.add_argument("--microbatch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--max-train-docs", type=int, default=None)
    parser.add_argument("--max-val-docs", type=int, default=2000)
    parser.add_argument("--max-val-batches", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(f"cuda:{args.gpu}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    ).to(device)
    model.train()

    train_data_path = args.train_path
    if args.max_train_docs is not None:
        train_data_path = prepare_subset_jsonl_gz(
            args.train_path,
            Path("/tmp/a5_sft_train_subset.jsonl.gz"),
            args.max_train_docs,
            args.seed,
        )
    val_data_path = args.val_path
    if args.max_val_docs is not None:
        val_data_path = prepare_subset_jsonl_gz(
            args.val_path,
            Path("/tmp/a5_sft_val_subset.jsonl.gz"),
            args.max_val_docs,
            args.seed,
        )

    print(f"[SFT] Packing train dataset from {train_data_path}...", flush=True)
    t_pack = time.perf_counter()
    train_dataset = PackedSFTDataset(
        tokenizer=tokenizer,
        dataset_path=train_data_path,
        seq_length=args.seq_length,
        shuffle=True,
        seed=args.seed,
    )
    val_dataset = PackedSFTDataset(
        tokenizer=tokenizer,
        dataset_path=val_data_path,
        seq_length=args.seq_length,
        shuffle=False,
    )
    if len(val_dataset) > args.max_val_batches * args.microbatch_size:
        val_dataset = Subset(val_dataset, list(range(args.max_val_batches * args.microbatch_size)))
    print(
        f"[SFT] Packed {len(train_dataset)} train chunks, {len(val_dataset)} val chunks "
        f"(seq_len={args.seq_length}) in {time.perf_counter() - t_pack:.1f}s",
        flush=True,
    )

    val_loader = iterate_batches(val_dataset, batch_size=args.microbatch_size, shuffle=False)
    microbatches_per_epoch = math.ceil(len(train_dataset) / args.microbatch_size)
    steps_per_epoch = microbatches_per_epoch // args.gradient_accumulation_steps
    total_steps = max(1, steps_per_epoch * args.epochs)
    effective_batch_size = args.microbatch_size * args.gradient_accumulation_steps

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )

    config_out = {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "effective_batch_size": effective_batch_size,
        "num_train_chunks": len(train_dataset),
        "num_val_chunks": len(val_dataset),
        "total_optimizer_steps": total_steps,
    }
    (args.log_dir / "config.json").write_text(json.dumps(config_out, indent=2), encoding="utf-8")

    train_log = args.log_dir / "train_metrics.jsonl"
    val_log = args.log_dir / "val_metrics.jsonl"

    t0 = time.perf_counter()
    init_val_loss = evaluate_loss(model, val_loader, device, max_batches=args.max_val_batches)
    with val_log.open("w", encoding="utf-8") as vf:
        vf.write(json.dumps({"step": 0, "val_loss": init_val_loss, "wall_sec": 0.0}) + "\n")
    print(f"[SFT step 0/{total_steps}] val_loss={init_val_loss:.4f}", flush=True)

    opt_step = 0
    accum_loss = 0.0
    tokens_seen = 0
    optimizer.zero_grad(set_to_none=True)

    with train_log.open("w", encoding="utf-8") as tf:
        for epoch in range(args.epochs):
            train_loader = iterate_batches(train_dataset, batch_size=args.microbatch_size, shuffle=True)
            for idx, batch in enumerate(train_loader):
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                labels = batch["labels"].to(device, non_blocking=True)
                logits = model(input_ids).logits
                raw_loss = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1))
                (raw_loss / args.gradient_accumulation_steps).backward()
                accum_loss += float(raw_loss.item()) / args.gradient_accumulation_steps
                tokens_seen += labels.numel()

                if (idx + 1) % args.gradient_accumulation_steps == 0:
                    lr = cosine_lr(opt_step, total_steps, args.learning_rate, args.warmup_ratio)
                    for pg in optimizer.param_groups:
                        pg["lr"] = lr
                    gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm).item())
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    opt_step += 1

                    wall = time.perf_counter() - t0
                    tok_per_sec = tokens_seen / max(1e-6, wall)
                    rec = {
                        "step": opt_step,
                        "epoch": epoch,
                        "train_loss": accum_loss,
                        "lr": lr,
                        "grad_norm": gnorm,
                        "tokens_seen": tokens_seen,
                        "tokens_per_sec": round(tok_per_sec, 1),
                        "wall_sec": round(wall, 2),
                    }
                    tf.write(json.dumps(rec) + "\n")
                    tf.flush()

                    if opt_step % args.log_every == 0 or opt_step == 1:
                        print(
                            f"[SFT step {opt_step}/{total_steps}] loss={accum_loss:.4f} "
                            f"lr={lr:.2e} gnorm={gnorm:.3f} {tok_per_sec:.0f} tok/s",
                            flush=True,
                        )
                    accum_loss = 0.0

                    if opt_step % args.eval_every == 0 or opt_step == total_steps:
                        v_loss = evaluate_loss(model, val_loader, device, max_batches=args.max_val_batches)
                        v_rec = {"step": opt_step, "val_loss": v_loss, "wall_sec": round(time.perf_counter() - t0, 2)}
                        with val_log.open("a", encoding="utf-8") as vf:
                            vf.write(json.dumps(v_rec) + "\n")
                        print(f"[SFT eval step {opt_step}/{total_steps}] val_loss={v_loss:.4f}", flush=True)

    final_val_loss = evaluate_loss(model, val_loader, device, max_batches=args.max_val_batches)
    total_sec = time.perf_counter() - t0
    summary = {
        "initial_val_loss": round(init_val_loss, 4),
        "final_val_loss": round(final_val_loss, 4),
        "total_optimizer_steps": opt_step,
        "tokens_seen": tokens_seen,
        "elapsed_seconds": round(total_sec, 2),
        "avg_tokens_per_sec": round(tokens_seen / max(1e-6, total_sec), 1),
        "checkpoint_dir": str(args.checkpoint_dir),
    }
    (args.log_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"[SFT] Saving checkpoint to {args.checkpoint_dir}...", flush=True)
    model.save_pretrained(str(args.checkpoint_dir))
    tokenizer.save_pretrained(str(args.checkpoint_dir))
    print(f"[SFT] Done: {summary}", flush=True)


if __name__ == "__main__":
    main()
