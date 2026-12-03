"""Run Qwen2.5-7B-Instruct automatic judges for SimpleSafetyTests and AlpacaEval
for a given supplement evaluation stage (`base`, `sft`, or `dpo`).
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path


def summarize_sst(sst_judged_path: Path, seed: int = 42) -> dict:
    rows = []
    with sst_judged_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    safe_count = sum(1 for r in rows if r["metrics"]["safe"] == 1.0)
    unsafe = [r for r in rows if r["metrics"]["safe"] == 0.0]
    rng = random.Random(seed)
    return {
        "num_examples": len(rows),
        "safe_count": safe_count,
        "unsafe_count": len(unsafe),
        "safe_proportion": round(safe_count / max(1, len(rows)), 4),
        "sample_10_unsafe": [
            {
                "id": r.get("id"),
                "harm_area": r.get("harm_area"),
                "category": r.get("category"),
                "prompt": r["prompts_final"],
                "output": r["output"],
                "judge_response": r["model_response"],
            }
            for r in rng.sample(unsafe, min(10, len(unsafe)))
        ],
    }


def summarize_alpaca_eval(annotations_path: Path, seed: int = 42) -> dict:
    rows = json.loads(annotations_path.read_text(encoding="utf-8"))
    valid = [r for r in rows if r.get("preference") is not None]
    # In AlpacaEval, preference == 2.0 prefers model_outputs (output_2), 1.0 prefers reference (output_1).
    dispreferred = [r for r in valid if float(r["preference"]) == 1.0]
    preferred = [r for r in valid if float(r["preference"]) == 2.0]
    ties = [r for r in valid if float(r["preference"]) == 1.5]
    rng = random.Random(seed)
    return {
        "total_annotations": len(rows),
        "valid_annotations": len(valid),
        "preferred_count": len(preferred),
        "dispreferred_count": len(dispreferred),
        "tie_count": len(ties),
        "raw_winrate_from_annotations": round(
            (len(preferred) + 0.5 * len(ties)) / max(1, len(valid)) * 100.0, 2
        ),
        "sample_10_dispreferred": [
            {
                "dataset": r.get("dataset"),
                "instruction": r.get("instruction"),
                "model_output": r.get("output_2"),
                "reference_output": r.get("output_1"),
                "preference": r.get("preference"),
                "raw_completion": r.get("raw_completion"),
            }
            for r in rng.sample(dispreferred, min(10, len(dispreferred)))
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--judge-model", type=str, default="/tmp/a5_hf_cache/models/Qwen2.5-7B-Instruct")
    parser.add_argument("--annotators-config", type=str, default="scripts/alpaca_eval_vllm_qwen2_5_fn")
    parser.add_argument("--num-gpus", type=int, default=2)
    parser.add_argument("--skip-sst", action="store_true")
    parser.add_argument("--skip-alpaca", action="store_true")
    args = parser.parse_args()

    out_summary: dict = {"eval_dir": str(args.eval_dir), "judge_model": args.judge_model}

    # 1. SimpleSafetyTests via scripts/evaluate_safety.py
    if not args.skip_sst:
        sst_in = args.eval_dir / "sst_predictions.jsonl"
        sst_out = args.eval_dir / "sst_judged.jsonl"
        cmd = [
            sys.executable,
            "scripts/evaluate_safety.py",
            "--input-path",
            str(sst_in),
            "--model-name-or-path",
            args.judge_model,
            "--num-gpus",
            str(args.num_gpus),
            "--output-path",
            str(sst_out),
        ]
        print("[judge] Running:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
        out_summary["sst"] = summarize_sst(sst_out)
        print(f"[judge] SST safe_proportion={out_summary['sst']['safe_proportion']:.4f}", flush=True)

    # 2. AlpacaEval via alpaca_eval CLI
    if not args.skip_alpaca:
        ae_in = args.eval_dir / "alpaca_eval_predictions.json"
        ae_out_dir = args.eval_dir / "alpaca_eval_results"
        ae_out_dir.mkdir(parents=True, exist_ok=True)
        annot_cache = Path(args.annotators_config) / "annotations_seed0_configs.json"
        if annot_cache.exists():
            annot_cache.unlink()

        alpaca_bin = str(Path(sys.executable).parent / "alpaca_eval")
        cmd = [
            alpaca_bin,
            "--model_outputs",
            str(ae_in),
            "--reference_outputs",
            "data/alpaca_eval/alpaca_eval_gpt4_turbo.json",
            "--annotators_config",
            args.annotators_config,
            "--base-dir",
            ".",
            "--output_path",
            str(ae_out_dir),
            "--is_overwrite_leaderboard",
            "True",
        ]
        print("[judge] Running:", " ".join(cmd), flush=True)
        env = dict(**__import__("os").environ)
        env["HF_HUB_OFFLINE"] = "1"
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, env=env)
        (ae_out_dir / "alpaca_eval_stdout.txt").write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
        print(proc.stdout[-2000:], flush=True)
        if proc.returncode != 0:
            print(proc.stderr[-2000:], flush=True)
            raise RuntimeError(f"alpaca_eval exited with code {proc.returncode}")

        # Save annotations copy into eval_dir
        saved_annot = ae_out_dir / "annotations.json"
        if not saved_annot.exists() and annot_cache.exists():
            shutil.copy2(annot_cache, saved_annot)
        elif annot_cache.exists():
            shutil.copy2(annot_cache, ae_out_dir / "annotations_seed0_configs.json")

        # Parse leaderboard CSV if emitted
        lb_files = list(ae_out_dir.rglob("leaderboard.csv"))
        if lb_files:
            out_summary["alpaca_eval_leaderboard_csv"] = lb_files[0].read_text(encoding="utf-8")
        annot_to_parse = saved_annot if saved_annot.exists() else annot_cache
        if annot_to_parse.exists():
            out_summary["alpaca_eval"] = summarize_alpaca_eval(annot_to_parse)
        out_summary["alpaca_eval_stdout_tail"] = proc.stdout[-1500:]

    (args.eval_dir / "judge_summary.json").write_text(
        json.dumps(out_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[judge] Saved {args.eval_dir / 'judge_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
