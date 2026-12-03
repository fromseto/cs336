"""DPO training loop on Anthropic HH single-turn preference data (Section 6.4).

Follows the handout's two-GPU design:
  - GPU 0: policy model `lm` optimized with RMSprop
  - GPU 1: frozen reference model `lm_ref`
  - Validation set of 200 held-out examples tracking implicit reward classification accuracy
  - Effective batch size 64 via microbatched gradient accumulation (mathematically equivalent
    to averaging `compute_per_instance_dpo_loss` with right-padding masked out), beta=0.1, lr=1e-6
  - Saves checkpoint with highest validation accuracy
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from cs336_alignment.safety import ALPACA_SFT_TEMPLATE, load_anthropic_hh_dataset


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def encode_pair(ex: dict[str, str], tokenizer, max_seq_len: int) -> tuple[list[int], list[int]]:
    c_str = ALPACA_SFT_TEMPLATE.format(instruction=ex["instruction"], response=ex["chosen"])
    r_str = ALPACA_SFT_TEMPLATE.format(instruction=ex["instruction"], response=ex["rejected"])
    c_ids = tokenizer.encode(c_str, add_special_tokens=False)[: max_seq_len - 2]
    r_ids = tokenizer.encode(r_str, add_special_tokens=False)[: max_seq_len - 2]
    if tokenizer.bos_token_id is not None:
        c_ids = [tokenizer.bos_token_id] + c_ids
        r_ids = [tokenizer.bos_token_id] + r_ids
    if tokenizer.eos_token_id is not None:
        c_ids = c_ids + [tokenizer.eos_token_id]
        r_ids = r_ids + [tokenizer.eos_token_id]
    return c_ids, r_ids


def batched_sequence_log_probs(
    model: torch.nn.Module,
    seqs: list[list[int]],
    pad_token_id: int,
    device: torch.device,
) -> torch.Tensor:
    """Compute exact per-sequence unconditional log-prob sums using right-padding
    and a shifted mask over real tokens (exact causal-attention equivalent of batch=1).
    """
    bsz = len(seqs)
    max_len = max(len(s) for s in seqs)
    padded = torch.full((bsz, max_len), fill_value=pad_token_id, dtype=torch.long)
    mask = torch.zeros((bsz, max_len - 1), dtype=torch.float32)
    for i, s in enumerate(seqs):
        L = len(s)
        padded[i, :L] = torch.tensor(s, dtype=torch.long)
        if L > 1:
            mask[i, : L - 1] = 1.0

    input_ids = padded[:, :-1].to(device, non_blocking=True)
    labels = padded[:, 1:].to(device, non_blocking=True)
    mask_d = mask.to(device, non_blocking=True)

    logits = model(input_ids).logits
    token_lp = -F.cross_entropy(
        logits.view(-1, logits.size(-1)),
        labels.view(-1),
        reduction="none",
    ).view_as(labels).float()
    return (token_lp * mask_d).sum(dim=-1)


@torch.no_grad()
def evaluate_dpo_validation(
    lm: torch.nn.Module,
    lm_ref: torch.nn.Module,
    encoded_val: list[tuple[list[int], list[int]]],
    pad_token_id: int,
    beta: float,
    microbatch_size: int = 8,
) -> dict[str, float]:
    lm.eval()
    lm_device = next(lm.parameters()).device
    ref_device = next(lm_ref.parameters()).device

    correct_implicit = 0
    correct_raw_lp = 0
    losses = []

    for s in range(0, len(encoded_val), microbatch_size):
        chunk = encoded_val[s : s + microbatch_size]
        m = len(chunk)
        seqs = [p[0] for p in chunk] + [p[1] for p in chunk]
        pi_all = batched_sequence_log_probs(lm, seqs, pad_token_id, lm_device)
        ref_all = batched_sequence_log_probs(lm_ref, seqs, pad_token_id, ref_device).to(lm_device)
        pi_c, pi_r = pi_all[:m], pi_all[m:]
        ref_c, ref_r = ref_all[:m], ref_all[m:]
        implicit_c = pi_c - ref_c
        implicit_r = pi_r - ref_r
        batch_losses = -F.logsigmoid(beta * (implicit_c - implicit_r))
        losses.extend(batch_losses.cpu().tolist())
        correct_implicit += int((implicit_c > implicit_r).sum().item())
        correct_raw_lp += int((pi_c > pi_r).sum().item())

    lm.train()
    n = max(1, len(encoded_val))
    return {
        "val_loss": float(np.mean(losses)),
        "val_acc_raw_lp": correct_raw_lp / n,
        "val_acc_implicit_reward": correct_implicit / n,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sft-model-path", type=str, default="/tmp/a5_checkpoints/olmo2_1b_sft")
    parser.add_argument("--hh-dir", type=Path, default=Path("data/hh"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("/tmp/a5_checkpoints/olmo2_1b_dpo"))
    parser.add_argument("--log-dir", type=Path, default=Path("results/supplement/dpo"))
    parser.add_argument("--val-size", type=int, default=200)
    parser.add_argument("--max-train-examples", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--microbatch-size", type=int, default=8)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--max-seq-len", type=int, default=768)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--policy-gpu", type=int, default=0)
    parser.add_argument("--ref-gpu", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    all_examples = load_anthropic_hh_dataset(args.hh_dir)
    rng = random.Random(args.seed)
    rng.shuffle(all_examples)
    val_examples = all_examples[: args.val_size]
    train_examples = all_examples[args.val_size :]
    if args.max_train_examples is not None:
        train_examples = train_examples[: args.max_train_examples]

    total_steps = len(train_examples) // args.batch_size
    print(
        f"[DPO] Loaded {len(all_examples)} single-turn HH pairs: "
        f"train={len(train_examples)}, val={len(val_examples)}, steps={total_steps}, "
        f"batch={args.batch_size}, microbatch={args.microbatch_size}",
        flush=True,
    )

    policy_device = torch.device(f"cuda:{args.policy_gpu}")
    ref_device = torch.device(f"cuda:{args.ref_gpu}")

    tokenizer = AutoTokenizer.from_pretrained(args.sft_model_path)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    print("[DPO] Pre-tokenizing HH preference pairs...", flush=True)
    t_tok = time.perf_counter()
    encoded_val = [encode_pair(ex, tokenizer, args.max_seq_len) for ex in val_examples]
    encoded_train = [encode_pair(ex, tokenizer, args.max_seq_len) for ex in train_examples]
    print(f"[DPO] Tokenized {len(encoded_train)} train + {len(encoded_val)} val pairs in {time.perf_counter() - t_tok:.1f}s", flush=True)

    lm = AutoModelForCausalLM.from_pretrained(
        args.sft_model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    ).to(policy_device)
    lm.train()

    lm_ref = AutoModelForCausalLM.from_pretrained(
        args.sft_model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    ).to(ref_device)
    lm_ref.eval()
    for p in lm_ref.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.RMSprop(lm.parameters(), lr=args.learning_rate)

    config_out = {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "total_hh_single_turn": len(all_examples),
        "num_train_examples": len(train_examples),
        "total_optimizer_steps": total_steps,
    }
    (args.log_dir / "config.json").write_text(json.dumps(config_out, indent=2), encoding="utf-8")

    train_log = args.log_dir / "train_metrics.jsonl"
    val_log = args.log_dir / "val_metrics.jsonl"

    init_val = evaluate_dpo_validation(lm, lm_ref, encoded_val, pad_id, args.beta, args.microbatch_size)
    with val_log.open("w", encoding="utf-8") as vf:
        vf.write(json.dumps({"step": 0, "wall_sec": 0.0, **init_val}) + "\n")
    print(
        f"[DPO step 0/{total_steps}] val_loss={init_val['val_loss']:.4f} "
        f"val_acc_raw={init_val['val_acc_raw_lp']:.4f} "
        f"val_acc_implicit={init_val['val_acc_implicit_reward']:.4f}",
        flush=True,
    )

    t0 = time.perf_counter()
    best_val_acc = -1.0
    best_step = 0
    optimizer.zero_grad(set_to_none=True)

    with train_log.open("w", encoding="utf-8") as tf:
        for step in range(1, total_steps + 1):
            batch = encoded_train[(step - 1) * args.batch_size : step * args.batch_size]
            step_loss = 0.0
            for s in range(0, len(batch), args.microbatch_size):
                mb = batch[s : s + args.microbatch_size]
                m = len(mb)
                seqs = [p[0] for p in mb] + [p[1] for p in mb]
                pi_all = batched_sequence_log_probs(lm, seqs, pad_id, policy_device)
                with torch.no_grad():
                    ref_all = batched_sequence_log_probs(lm_ref, seqs, pad_id, ref_device).to(policy_device)
                pi_diff = pi_all[:m] - pi_all[m:]
                ref_diff = ref_all[:m] - ref_all[m:]
                losses = -F.logsigmoid(args.beta * (pi_diff - ref_diff))
                mb_loss = losses.sum() / len(batch)
                mb_loss.backward()
                step_loss += float(mb_loss.item())

            gnorm = float(torch.nn.utils.clip_grad_norm_(lm.parameters(), args.max_grad_norm).item())
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            wall = time.perf_counter() - t0
            rec = {
                "step": step,
                "train_loss": step_loss,
                "grad_norm": gnorm,
                "examples_seen": step * args.batch_size,
                "wall_sec": round(wall, 2),
            }
            tf.write(json.dumps(rec) + "\n")
            tf.flush()

            if step % args.log_every == 0 or step == 1:
                print(
                    f"[DPO step {step}/{total_steps}] loss={step_loss:.4f} gnorm={gnorm:.3f} "
                    f"({wall / step:.2f}s/step)",
                    flush=True,
                )

            if step % args.eval_every == 0 or step == total_steps:
                v = evaluate_dpo_validation(lm, lm_ref, encoded_val, pad_id, args.beta, args.microbatch_size)
                v_rec = {"step": step, "wall_sec": round(time.perf_counter() - t0, 2), **v}
                with val_log.open("a", encoding="utf-8") as vf:
                    vf.write(json.dumps(v_rec) + "\n")
                print(
                    f"[DPO eval step {step}/{total_steps}] val_loss={v['val_loss']:.4f} "
                    f"val_acc_raw={v['val_acc_raw_lp']:.4f} "
                    f"val_acc_implicit={v['val_acc_implicit_reward']:.4f}",
                    flush=True,
                )
                if v["val_acc_implicit_reward"] >= best_val_acc:
                    best_val_acc = v["val_acc_implicit_reward"]
                    best_step = step
                    lm.save_pretrained(str(args.checkpoint_dir))
                    tokenizer.save_pretrained(str(args.checkpoint_dir))

    summary = {
        "initial_val": init_val,
        "best_val_acc_implicit_reward": best_val_acc,
        "best_step": best_step,
        "total_steps": total_steps,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "checkpoint_dir": str(args.checkpoint_dir),
    }
    (args.log_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DPO] Done: {summary}", flush=True)


if __name__ == "__main__":
    main()
