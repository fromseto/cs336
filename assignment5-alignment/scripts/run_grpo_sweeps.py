"""Run scaled-down GRPO experiment sweeps for Sections 4, 5, 6, and 7 of the main assignment,
reusing a single persistent VLLMServer on GPU 1 and a shared CPU grading pool across runs.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
import sys
import time
from pathlib import Path

# Ensure `.venv/bin` is on PATH and Triton/Inductor/vLLM caches point to /tmp before importing vLLM.
_venv_bin = str(Path(sys.executable).absolute().parent)
os.environ["PATH"] = f"{_venv_bin}:{os.environ.get('PATH', '')}"
os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/inductor_cache")
os.environ.setdefault("VLLM_CACHE_ROOT", "/tmp/vllm_cache")
os.environ.setdefault("VLLM_HOST_IP", "127.0.0.1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from cs336_alignment.vllm_utils import VLLMServer
from scripts.grpo import make_parser as make_grpo_parser
from scripts.grpo import run_experiment


def build_jobs(args: argparse.Namespace) -> list[tuple[str, int, list[str], int, int, int]]:
    std_seeds = [int(s) for s in args.seeds_standard.split(",") if s.strip()]
    abl_seeds = [int(s) for s in args.seeds_ablation.split(",") if s.strip()]
    lr_str = str(args.lr)
    jobs: list[tuple[str, int, list[str], int, int, int]] = []

    if args.suite in ("standard", "all"):
        for s in std_seeds:
            jobs.append(
                ("standard_on_policy", s, ["--learning-rate", "1e-5"], args.standard_steps, args.eval_every, args.log_every)
            )

    if args.suite in ("lr", "all"):
        for lr_val in ["3e-6", "3e-5", "1e-4"]:
            for s in abl_seeds:
                jobs.append(
                    (f"lr_sweep/lr_{lr_val}", s, ["--learning-rate", lr_val], args.ablation_steps, args.eval_every, args.log_every)
                )

    if args.suite in ("prompt", "all"):
        for pname in ["question_only", "r1_zero_three_shot"]:
            extra_p = ["--gradient-accumulation-steps", "64"] if pname == "r1_zero_three_shot" else []
            for s in abl_seeds:
                jobs.append(
                    (
                        f"prompt_ablation/{pname}",
                        s,
                        ["--prompt-name", pname, "--learning-rate", lr_str, *extra_p],
                        args.ablation_steps,
                        args.eval_every,
                        args.log_every,
                    )
                )

    if args.suite in ("variants", "all"):
        variants = {
            "grpo_constant": ["--baseline", "mean", "--advantage-normalizer", "std", "--loss-normalization", "constant"],
            "dr_grpo": ["--baseline", "mean", "--advantage-normalizer", "none", "--loss-normalization", "constant"],
            "rft": ["--baseline", "none", "--advantage-normalizer", "none", "--loss-normalization", "constant"],
            "maxrl": ["--baseline", "mean", "--advantage-normalizer", "mean", "--loss-normalization", "constant"],
        }
        for vname, vargs in variants.items():
            for s in abl_seeds:
                jobs.append(
                    (
                        f"variants_on_policy/{vname}",
                        s,
                        ["--learning-rate", lr_str, *vargs],
                        args.ablation_steps,
                        args.eval_every,
                        args.log_every,
                    )
                )

    if args.suite in ("offpolicy", "all"):
        off_base = [
            "--learning-rate",
            lr_str,
            "--rollout-batch-size",
            "256",
            "--train-batch-size",
            "8",
            "--gradient-accumulation-steps",
            "1",
        ]
        methods = {
            "offpolicy_naive": ["--importance-reweighting-method", "none"],
            "offpolicy_noclip": ["--importance-reweighting-method", "noclip"],
            "offpolicy_clip": ["--importance-reweighting-method", "grpo", "--cliprange", "0.2"],
            "offpolicy_gspo": ["--importance-reweighting-method", "gspo", "--cliprange", "3e-4"],
        }
        for mname, margs in methods.items():
            for s in abl_seeds:
                jobs.append(
                    (
                        f"off_policy/{mname}",
                        s,
                        [*off_base, *margs],
                        args.ablation_steps,
                        args.eval_every,
                        args.log_every,
                    )
                )

    if args.suite in ("custom", "all"):
        off_base = [
            "--learning-rate",
            lr_str,
            "--rollout-batch-size",
            "256",
            "--train-batch-size",
            "8",
            "--gradient-accumulation-steps",
            "1",
        ]
        for s in abl_seeds:
            jobs.append(
                (
                    "custom/offpolicy_cispo",
                    s,
                    [*off_base, "--importance-reweighting-method", "cispo", "--cliprange", "0.2"],
                    args.ablation_steps,
                    args.eval_every,
                    args.log_every,
                )
            )

    return jobs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--suite",
        type=str,
        choices=["standard", "lr", "prompt", "variants", "offpolicy", "custom", "all"],
        required=True,
    )
    parser.add_argument("--model-id", type=str, default="/tmp/a5_hf_cache/models/OLMo-2-0425-1B")
    parser.add_argument("--standard-steps", type=int, default=140)
    parser.add_argument("--ablation-steps", type=int, default=60)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--log-every", type=int, default=40)
    parser.add_argument("--base-dir", type=Path, default=Path("results/main"))
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seeds-standard", type=str, default="0,1,2")
    parser.add_argument("--seeds-ablation", type=str, default="0,1")
    parser.add_argument("--reward-workers", type=int, default=12)
    parser.add_argument("--vllm-port", type=int, default=8000)
    args = parser.parse_args()

    jobs = build_jobs(args)
    pending = [
        job for job in jobs if not (args.base_dir / job[0] / f"seed_{job[1]}" / "DONE").exists()
    ]
    if not pending:
        print(f"[skip] All {len(jobs)} jobs in suite={args.suite} already completed!", flush=True)
        return

    print(
        f"[sweep] Starting suite={args.suite}: {len(pending)} pending / {len(jobs)} total jobs "
        f"(persistent VLLMServer on GPU 1, {args.reward_workers} reward workers)",
        flush=True,
    )

    server = VLLMServer(
        model_id=args.model_id,
        port=args.vllm_port,
        gpu=1,
        seed=0,
        gpu_memory_utilization=0.85,
    )
    server.start()
    server.init_weight_sync("cuda:0")
    pool = ProcessPoolExecutor(max_workers=args.reward_workers)
    grpo_parser = make_grpo_parser()
    suite_t0 = time.perf_counter()

    try:
        for idx, (name, seed, extra_args, steps, eval_every, log_every) in enumerate(pending, 1):
            out_dir = args.base_dir / name / f"seed_{seed}"
            argv = [
                "--model-id",
                args.model_id,
                "--num-rollout-steps",
                str(steps),
                "--eval-every",
                str(eval_every),
                "--log-rollouts-every",
                str(log_every),
                "--n-val-examples",
                "1024",
                "--seed",
                str(seed),
                "--output-dir",
                str(out_dir),
                *extra_args,
            ]
            run_args = grpo_parser.parse_args(argv)
            print(
                f"\n==================== [{idx}/{len(pending)}] {name} (seed={seed}, steps={steps}) ====================",
                flush=True,
            )
            t0 = time.perf_counter()
            run_experiment(run_args, shared_server=server, shared_pool=pool)
            print(
                f"[finished {idx}/{len(pending)}] {name} seed={seed} in {time.perf_counter() - t0:.1f}s "
                f"(elapsed suite={time.perf_counter() - suite_t0:.1f}s)",
                flush=True,
            )
    finally:
        pool.shutdown(wait=True)
        server.stop()


if __name__ == "__main__":
    main()
