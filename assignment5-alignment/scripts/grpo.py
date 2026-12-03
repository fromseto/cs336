"""GRPO / RLVR training loop for OLMo-2-0425-1B on GSM8K (Sections 4, 5, 6, 7).

Places the Hugging Face policy + AdamW optimizer on GPU 0 (`--policy-gpu`)
and the vLLM rollout server (`cs336_alignment.vllm_utils.VLLMServer`) on GPU 1 (`--vllm-gpu`).
Uses a multiprocessing pool for exact parallel CPU reward grading and supports
reusing an already-initialized `VLLMServer` across sequential sweep runs.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from cs336_alignment.checkpoint import get_model_and_tokenizer
from cs336_alignment.drgrpo_grader import question_only_reward_fn, r1_zero_reward_fn
from cs336_alignment.grpo import (
    compute_group_normalized_rewards,
    compute_pass_at_k,
    get_response_log_probs,
    grpo_train_step,
    tokenize_prompt_and_output,
)
from cs336_alignment.vllm_utils import VLLMServer

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "cs336_alignment" / "prompts"

PROMPT_FILES = {
    "r1_zero": PROMPTS_DIR / "r1_zero.prompt",
    "r1_zero_three_shot": PROMPTS_DIR / "r1_zero_three_shot_gsm8k.prompt",
    "question_only": PROMPTS_DIR / "question_only.prompt",
}


def _grade_r1_zero_pair(pair: tuple[str, str]) -> dict[str, float]:
    return r1_zero_reward_fn(pair[0], pair[1])


def _grade_question_only_pair(pair: tuple[str, str]) -> dict[str, float]:
    return question_only_reward_fn(pair[0], pair[1])


def score_batch_parallel(
    pool: ProcessPoolExecutor | None,
    use_r1_stop: bool,
    responses: list[str],
    ground_truths: list[str],
) -> tuple[torch.Tensor, list[dict[str, float]], dict[str, float]]:
    fn = _grade_r1_zero_pair if use_r1_stop else _grade_question_only_pair
    pairs = list(zip(responses, ground_truths))
    if pool is not None and len(pairs) >= 16:
        results = list(pool.map(fn, pairs, chunksize=max(1, len(pairs) // 24)))
    else:
        results = [fn(p) for p in pairs]

    rewards = torch.tensor([float(r["reward"]) for r in results], dtype=torch.float32)
    fmt = torch.tensor([float(r.get("format_reward", 0.0)) for r in results], dtype=torch.float32)
    ans = torch.tensor([float(r.get("answer_reward", r["reward"])) for r in results], dtype=torch.float32)
    meta = {
        "mean_reward": float(rewards.mean().item()) if len(results) else 0.0,
        "std_reward": float(rewards.std().item()) if len(results) > 1 else 0.0,
        "min_reward": float(rewards.min().item()) if len(results) else 0.0,
        "max_reward": float(rewards.max().item()) if len(results) else 0.0,
        "mean_format_reward": float(fmt.mean().item()) if len(results) else 0.0,
        "mean_answer_reward": float(ans.mean().item()) if len(results) else 0.0,
    }
    return rewards, results, meta


def load_gsm8k(path: Path, limit: int | None = None, shuffle_seed: int | None = None) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                rows.append(
                    {
                        "question": obj["question"],
                        "ground_truth": obj["answer"].split("####")[-1].strip(),
                    }
                )
    if shuffle_seed is not None:
        rng = random.Random(shuffle_seed)
        rng.shuffle(rows)
    if limit is not None:
        rows = rows[:limit]
    return rows


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def compute_old_log_probs_batched(
    model: torch.nn.Module,
    tokenizer,
    prompts: list[str],
    responses: list[str],
    device: torch.device,
    batch_size: int = 8,
) -> torch.Tensor:
    """Compute per-token log-probabilities under the sampling policy pi_0 for a full
    rollout batch, aligned with `tokenize_prompt_and_output(prompts, responses, tokenizer)`.
    """
    was_training = model.training
    model.eval()
    tokenized = tokenize_prompt_and_output(prompts, responses, tokenizer)
    full_input_ids = tokenized["input_ids"]
    full_labels = tokenized["labels"]
    n, seq_len = full_input_ids.shape
    old_lp = torch.empty((n, seq_len), dtype=torch.bfloat16, device="cpu")

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        mb_in = full_input_ids[start:end].to(device=device)
        mb_lab = full_labels[start:end].to(device=device)
        out = get_response_log_probs(model, mb_in, mb_lab, return_token_entropy=False)
        old_lp[start:end] = out["log_probs"].detach().to(device="cpu", dtype=torch.bfloat16)

    if was_training:
        model.train()
    return old_lp


def evaluate_validation(
    server: VLLMServer,
    val_examples: list[dict[str, str]],
    prompt_template: str,
    use_r1_stop: bool,
    temperature: float,
    max_tokens: int,
    seed: int,
    reward_pool: ProcessPoolExecutor | None = None,
) -> tuple[dict[str, float], list[dict]]:
    prompts = [prompt_template.format(question=ex["question"]) for ex in val_examples]
    sp: dict = {
        "temperature": temperature,
        "max_tokens": max_tokens,
        "n": 1,
        "seed": seed,
    }
    if use_r1_stop:
        sp["stop"] = ["</answer>"]
        sp["include_stop_str_in_output"] = True

    t0 = time.perf_counter()
    completions = server.generate_completions(prompts, sp)
    responses = [c.text for c in completions]
    gts = [ex["ground_truth"] for ex in val_examples]
    _, results, rmeta = score_batch_parallel(reward_pool, use_r1_stop, responses, gts)
    elapsed = time.perf_counter() - t0

    lengths = [len(c.token_ids) for c in completions]
    samples = []
    for i in range(min(12, len(val_examples))):
        ex = val_examples[i]
        comp = completions[i]
        scores = results[i]
        samples.append(
            {
                "idx": i,
                "question": ex["question"],
                "ground_truth": ex["ground_truth"],
                "response": comp.text,
                "num_tokens": len(comp.token_ids),
                "finish_reason": comp.finish_reason,
                "reward": float(scores["reward"]),
                "format_reward": float(scores["format_reward"]),
            }
        )

    metrics = {
        "val_reward": rmeta["mean_reward"],
        "val_format_reward": rmeta["mean_format_reward"],
        "val_answer_reward": rmeta["mean_answer_reward"],
        "val_avg_response_len": float(np.mean(lengths)),
        "val_elapsed_sec": round(elapsed, 2),
    }
    return metrics, samples


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--model-id", type=str, default="/tmp/a5_hf_cache/models/OLMo-2-0425-1B")
    p.add_argument("--prompt-name", type=str, choices=list(PROMPT_FILES.keys()), default="r1_zero")
    p.add_argument("--train-path", type=Path, default=Path("data/gsm8k/train.jsonl"))
    p.add_argument("--val-path", type=Path, default=Path("data/gsm8k/test.jsonl"))
    p.add_argument("--n-train-examples", type=int, default=6400)
    p.add_argument("--n-val-examples", type=int, default=1024)
    p.add_argument("--num-rollout-steps", type=int, default=80)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--log-rollouts-every", type=int, default=40)
    p.add_argument("--learning-rate", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--rollout-batch-size", type=int, default=256)
    p.add_argument("--train-batch-size", type=int, default=256)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--gradient-accumulation-steps", type=int, default=32)
    p.add_argument("--sampling-temperature", type=float, default=1.0)
    p.add_argument("--sampling-max-tokens", type=int, default=512)
    p.add_argument("--baseline", type=str, choices=["mean", "none"], default="mean")
    p.add_argument("--advantage-normalizer", type=str, choices=["std", "none", "mean"], default="std")
    p.add_argument("--advantage-eps", type=float, default=1e-6)
    p.add_argument(
        "--importance-reweighting-method",
        type=str,
        choices=["none", "noclip", "grpo", "gspo", "cispo"],
        default="none",
    )
    p.add_argument("--cliprange", type=float, default=None)
    p.add_argument("--loss-normalization", type=str, choices=["sequence", "constant"], default="sequence")
    p.add_argument("--normalization-constant", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--policy-gpu", type=int, default=0)
    p.add_argument("--vllm-gpu", type=int, default=1)
    p.add_argument("--vllm-port", type=int, default=8000)
    p.add_argument("--vllm-gpu-memory-utilization", type=float, default=0.85)
    p.add_argument("--reward-workers", type=int, default=12)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--save-final-model", action="store_true")
    p.add_argument("--gradient-checkpointing", action="store_true")
    return p


def run_experiment(
    args: argparse.Namespace,
    shared_server: VLLMServer | None = None,
    shared_pool: ProcessPoolExecutor | None = None,
) -> None:
    assert args.rollout_batch_size % args.group_size == 0
    assert args.rollout_batch_size % args.train_batch_size == 0
    assert args.train_batch_size % args.gradient_accumulation_steps == 0

    if args.loss_normalization == "constant" and args.normalization_constant is None:
        args.normalization_constant = args.train_batch_size * args.sampling_max_tokens

    args.output_dir.mkdir(parents=True, exist_ok=True)
    done_marker = args.output_dir / "DONE"
    if done_marker.exists():
        print(f"[skip] Run already completed at {args.output_dir}", flush=True)
        return

    set_all_seeds(args.seed)
    config_dict = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    (args.output_dir / "config.json").write_text(json.dumps(config_dict, indent=2), encoding="utf-8")

    prompt_template = PROMPT_FILES[args.prompt_name].read_text(encoding="utf-8")
    use_r1_stop = args.prompt_name in ("r1_zero", "r1_zero_three_shot")
    reward_fn = r1_zero_reward_fn if use_r1_stop else question_only_reward_fn

    train_examples = load_gsm8k(args.train_path, limit=args.n_train_examples, shuffle_seed=12345)
    val_examples = load_gsm8k(args.val_path, limit=args.n_val_examples, shuffle_seed=None)
    prompts_per_rollout = args.rollout_batch_size // args.group_size

    policy_device_str = f"cuda:{args.policy_gpu}"
    policy_device = torch.device(policy_device_str)

    print(
        f"[init] output_dir={args.output_dir} seed={args.seed} prompt={args.prompt_name} "
        f"lr={args.learning_rate} steps={args.num_rollout_steps} "
        f"rbs={args.rollout_batch_size} tbs={args.train_batch_size} "
        f"baseline={args.baseline} norm={args.advantage_normalizer} "
        f"reweight={args.importance_reweighting_method} clip={args.cliprange} "
        f"loss_norm={args.loss_normalization} Z={args.normalization_constant}",
        flush=True,
    )

    policy, tokenizer = get_model_and_tokenizer(args.model_id, device=policy_device_str)
    if args.gradient_checkpointing:
        policy.gradient_checkpointing_enable()
    policy.train()

    optimizer = torch.optim.AdamW(
        policy.parameters(),
        lr=args.learning_rate,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )

    owns_server = shared_server is None
    server = shared_server
    if owns_server:
        server = VLLMServer(
            model_id=args.model_id,
            port=args.vllm_port,
            gpu=args.vllm_gpu,
            seed=args.seed,
            gpu_memory_utilization=args.vllm_gpu_memory_utilization,
        )
        server.start()
        server.init_weight_sync(policy_device_str)

    owns_pool = shared_pool is None and args.reward_workers > 1
    pool = ProcessPoolExecutor(max_workers=args.reward_workers) if owns_pool else shared_pool

    try:
        server.sync_policy_weights(policy)

        train_log_path = args.output_dir / "train_metrics.jsonl"
        val_log_path = args.output_dir / "val_metrics.jsonl"
        rollouts_log_path = args.output_dir / "rollouts.jsonl"

        run_t0 = time.perf_counter()

        val_metrics, val_samples = evaluate_validation(
            server=server,
            val_examples=val_examples,
            prompt_template=prompt_template,
            use_r1_stop=use_r1_stop,
            temperature=args.sampling_temperature,
            max_tokens=args.sampling_max_tokens,
            seed=args.seed,
            reward_pool=pool,
        )
        val_record = {"step": 0, "wall_sec": round(time.perf_counter() - run_t0, 2), **val_metrics}
        with val_log_path.open("w", encoding="utf-8") as vf:
            vf.write(json.dumps(val_record) + "\n")
        with rollouts_log_path.open("w", encoding="utf-8") as rf:
            rf.write(json.dumps({"step": 0, "split": "val", "samples": val_samples}, ensure_ascii=False) + "\n")
        print(
            f"[step 0] val_reward={val_metrics['val_reward']:.4f} "
            f"val_fmt={val_metrics['val_format_reward']:.4f} "
            f"val_len={val_metrics['val_avg_response_len']:.1f} ({val_metrics['val_elapsed_sec']}s)",
            flush=True,
        )

        batch_rng = random.Random(args.seed)
        num_off_policy_updates = args.rollout_batch_size // args.train_batch_size
        need_old_lp = args.importance_reweighting_method != "none"

        with train_log_path.open("w", encoding="utf-8") as tf:
            for step in range(1, args.num_rollout_steps + 1):
                step_t0 = time.perf_counter()
                sampled = batch_rng.sample(train_examples, prompts_per_rollout)
                unique_prompts = [prompt_template.format(question=ex["question"]) for ex in sampled]

                sp: dict = {
                    "temperature": args.sampling_temperature,
                    "max_tokens": args.sampling_max_tokens,
                    "n": args.group_size,
                    "seed": args.seed * 10000 + step,
                }
                if use_r1_stop:
                    sp["stop"] = ["</answer>"]
                    sp["include_stop_str_in_output"] = True

                gen_t0 = time.perf_counter()
                completions = server.generate_completions(unique_prompts, sp)
                gen_sec = time.perf_counter() - gen_t0

                repeated_prompts = [p for p in unique_prompts for _ in range(args.group_size)]
                repeated_gts = [ex["ground_truth"] for ex in sampled for _ in range(args.group_size)]
                rollout_responses = [c.text for c in completions]
                avg_train_len = float(np.mean([len(c.token_ids) for c in completions]))

                grade_t0 = time.perf_counter()
                raw_rewards, _, reward_meta = score_batch_parallel(
                    pool, use_r1_stop, rollout_responses, repeated_gts
                )
                grade_sec = time.perf_counter() - grade_t0

                advantages, adv_meta = compute_group_normalized_rewards(
                    raw_rewards=raw_rewards,
                    group_size=args.group_size,
                    baseline=args.baseline,
                    advantage_eps=args.advantage_eps,
                    advantage_normalizer=args.advantage_normalizer,
                )
                pass_meta = compute_pass_at_k(raw_rewards, group_size=args.group_size)

                old_lp_full = None
                if need_old_lp:
                    old_lp_full = compute_old_log_probs_batched(
                        model=policy,
                        tokenizer=tokenizer,
                        prompts=repeated_prompts,
                        responses=rollout_responses,
                        device=policy_device,
                        batch_size=max(4, min(16, args.train_batch_size)),
                    )

                train_t0 = time.perf_counter()
                sub_losses = []
                sub_gnorms = []
                sub_ents = []
                sub_clips = []
                sub_ratios = []
                sub_active = []

                for u in range(num_off_policy_updates):
                    s = u * args.train_batch_size
                    e = s + args.train_batch_size
                    sub_old = old_lp_full[s:e] if old_lp_full is not None else None
                    loss_t, meta = grpo_train_step(
                        model=policy,
                        tokenizer=tokenizer,
                        optimizer=optimizer,
                        gradient_accumulation_steps=args.gradient_accumulation_steps,
                        max_grad_norm=args.max_grad_norm,
                        reward_fn=reward_fn,
                        repeated_prompts=repeated_prompts[s:e],
                        rollout_responses=rollout_responses[s:e],
                        repeated_ground_truths=repeated_gts[s:e],
                        group_size=args.group_size,
                        baseline=args.baseline,
                        advantage_eps=args.advantage_eps,
                        advantage_normalizer=args.advantage_normalizer,
                        importance_reweighting_method=args.importance_reweighting_method,
                        old_log_probs=sub_old,
                        cliprange=args.cliprange,
                        loss_normalization=args.loss_normalization,
                        normalization_constant=args.normalization_constant,
                        precomputed_advantages=advantages[s:e],
                        precomputed_reward_meta=reward_meta,
                    )
                    sub_losses.append(float(loss_t.item()))
                    sub_gnorms.append(float(meta["grad_norm"]))
                    if meta.get("active_microbatches", 0) > 0:
                        sub_ents.append(float(meta["token_entropy"]))
                        sub_clips.append(float(meta["clip_fraction"]))
                        sub_ratios.append(float(meta.get("ratio_mean", 1.0)))
                    sub_active.append(float(meta["active_fraction"]))

                train_sec = time.perf_counter() - train_t0

                sync_t0 = time.perf_counter()
                server.sync_policy_weights(policy)
                sync_sec = time.perf_counter() - sync_t0

                step_sec = time.perf_counter() - step_t0
                rec = {
                    "step": step,
                    "wall_sec": round(time.perf_counter() - run_t0, 2),
                    "step_sec": round(step_sec, 2),
                    "gen_sec": round(gen_sec, 2),
                    "grade_sec": round(grade_sec, 2),
                    "train_sec": round(train_sec, 2),
                    "sync_sec": round(sync_sec, 2),
                    "loss": float(np.mean(sub_losses)),
                    "grad_norm": float(np.mean(sub_gnorms)),
                    "token_entropy": float(np.mean(sub_ents)) if sub_ents else 0.0,
                    "clip_fraction": float(np.mean(sub_clips)) if sub_clips else 0.0,
                    "ratio_mean": float(np.mean(sub_ratios)) if sub_ratios else 1.0,
                    "active_fraction": float(np.mean(sub_active)),
                    "train_reward": reward_meta["mean_reward"],
                    "train_format_reward": reward_meta["mean_format_reward"],
                    "train_answer_reward": reward_meta["mean_answer_reward"],
                    "train_avg_response_len": avg_train_len,
                    "frac_zero_advantage": adv_meta["frac_zero_advantage"],
                    **pass_meta,
                }
                tf.write(json.dumps(rec) + "\n")
                tf.flush()

                if step % args.log_rollouts_every == 0 or step == args.num_rollout_steps:
                    train_samples = [
                        {
                            "idx": idx,
                            "question": sampled[idx // args.group_size]["question"],
                            "ground_truth": repeated_gts[idx],
                            "response": rollout_responses[idx],
                            "reward": float(raw_rewards[idx].item()),
                            "advantage": float(advantages[idx].item()),
                        }
                        for idx in range(min(8, len(rollout_responses)))
                    ]
                    with rollouts_log_path.open("a", encoding="utf-8") as rf:
                        rf.write(
                            json.dumps({"step": step, "split": "train", "samples": train_samples}, ensure_ascii=False)
                            + "\n"
                        )

                if step % args.eval_every == 0 or step == args.num_rollout_steps:
                    val_metrics, val_samples = evaluate_validation(
                        server=server,
                        val_examples=val_examples,
                        prompt_template=prompt_template,
                        use_r1_stop=use_r1_stop,
                        temperature=args.sampling_temperature,
                        max_tokens=args.sampling_max_tokens,
                        seed=args.seed,
                        reward_pool=pool,
                    )
                    val_record = {"step": step, "wall_sec": round(time.perf_counter() - run_t0, 2), **val_metrics}
                    with val_log_path.open("a", encoding="utf-8") as vf:
                        vf.write(json.dumps(val_record) + "\n")
                    if step == args.num_rollout_steps or step % args.log_rollouts_every == 0:
                        with rollouts_log_path.open("a", encoding="utf-8") as rf:
                            rf.write(
                                json.dumps({"step": step, "split": "val", "samples": val_samples}, ensure_ascii=False)
                                + "\n"
                            )
                    print(
                        f"[step {step}/{args.num_rollout_steps}] "
                        f"train_r={rec['train_reward']:.4f} val_r={val_metrics['val_reward']:.4f} "
                        f"val_fmt={val_metrics['val_format_reward']:.4f} "
                        f"ent={rec['token_entropy']:.3f} gnorm={rec['grad_norm']:.3f} "
                        f"clip={rec['clip_fraction']:.3f} val_len={val_metrics['val_avg_response_len']:.1f} "
                        f"(step={step_sec:.1f}s grade={grade_sec:.2f}s eval={val_metrics['val_elapsed_sec']}s)",
                        flush=True,
                    )
                elif step % 10 == 0:
                    print(
                        f"[step {step}/{args.num_rollout_steps}] "
                        f"train_r={rec['train_reward']:.4f} fmt={rec['train_format_reward']:.4f} "
                        f"ent={rec['token_entropy']:.3f} gnorm={rec['grad_norm']:.3f} "
                        f"clip={rec['clip_fraction']:.3f} act={rec['active_fraction']:.2f} "
                        f"(step={step_sec:.1f}s grade={grade_sec:.2f}s)",
                        flush=True,
                    )

        if args.save_final_model:
            ckpt_dir = args.output_dir / "final_model"
            policy.save_pretrained(str(ckpt_dir))
            tokenizer.save_pretrained(str(ckpt_dir))

        done_marker.write_text(f"completed in {time.perf_counter() - run_t0:.2f}s\n", encoding="utf-8")
        print(f"[done] Finished {args.output_dir} in {time.perf_counter() - run_t0:.1f}s", flush=True)
    finally:
        if owns_pool and pool is not None:
            pool.shutdown(wait=True)
        if owns_server and server is not None:
            server.stop()
        del optimizer, policy
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    args = make_parser().parse_args()
    run_experiment(args)


if __name__ == "__main__":
    main()
