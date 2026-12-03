"""Evaluate OLMo-2-0425-1B prompting baselines on GSM8K (Section 3.4).

Evaluates:
  - question_only (with question_only_reward_fn, no </answer> stop string)
  - r1_zero (with r1_zero_reward_fn, stop=["</answer>"])
  - r1_zero_three_shot (with r1_zero_reward_fn, stop=["</answer>"])
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from vllm import LLM, SamplingParams

from cs336_alignment.drgrpo_grader import question_only_reward_fn, r1_zero_reward_fn

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "cs336_alignment" / "prompts"

PROMPT_CONFIGS = {
    "question_only": {
        "file": PROMPTS_DIR / "question_only.prompt",
        "reward_fn": question_only_reward_fn,
        "stop": None,
        "include_stop_str_in_output": False,
    },
    "r1_zero": {
        "file": PROMPTS_DIR / "r1_zero.prompt",
        "reward_fn": r1_zero_reward_fn,
        "stop": ["</answer>"],
        "include_stop_str_in_output": True,
    },
    "r1_zero_three_shot": {
        "file": PROMPTS_DIR / "r1_zero_three_shot_gsm8k.prompt",
        "reward_fn": r1_zero_reward_fn,
        "stop": ["</answer>"],
        "include_stop_str_in_output": True,
    },
}


def extract_gsm8k_ground_truth(answer_text: str) -> str:
    return answer_text.split("####")[-1].strip()


def load_gsm8k(path: Path) -> list[dict[str, str]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                rows.append(
                    {
                        "question": obj["question"],
                        "answer_raw": obj["answer"],
                        "ground_truth": extract_gsm8k_ground_truth(obj["answer"]),
                    }
                )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", type=str, default="/tmp/a5_hf_cache/models/OLMo-2-0425-1B")
    parser.add_argument("--test-path", type=Path, default=Path("data/gsm8k/test.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/main/prompting_baselines"))
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--sample-k", type=int, default=15)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    examples = load_gsm8k(args.test_path)
    print(f"Loaded {len(examples)} GSM8K test examples from {args.test_path}", flush=True)

    llm = LLM(
        model=args.model_id,
        dtype="bfloat16",
        seed=args.seed,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=0.9,
        enable_prefix_caching=True,
    )

    summary = {
        "model_id": args.model_id,
        "num_examples": len(examples),
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        "prompts": {},
    }

    rng = random.Random(42)

    for name, cfg in PROMPT_CONFIGS.items():
        template = cfg["file"].read_text(encoding="utf-8")
        prompts = [template.format(question=ex["question"]) for ex in examples]
        sp_kwargs = dict(
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            seed=args.seed,
        )
        if cfg["stop"] is not None:
            sp_kwargs["stop"] = cfg["stop"]
            sp_kwargs["include_stop_str_in_output"] = cfg["include_stop_str_in_output"]
        sampling_params = SamplingParams(**sp_kwargs)

        t0 = time.perf_counter()
        outputs = llm.generate(prompts, sampling_params)
        elapsed = time.perf_counter() - t0

        reward_fn = cfg["reward_fn"]
        cat1: list[dict] = []  # format=1, answer=1
        cat2: list[dict] = []  # format=1, answer=0
        cat3: list[dict] = []  # format=0, answer=0
        total_tokens = 0

        out_jsonl = args.output_dir / f"{name}_generations.jsonl"
        with out_jsonl.open("w", encoding="utf-8") as fout:
            for idx, (ex, prompt, out) in enumerate(zip(examples, prompts, outputs)):
                completion = out.outputs[0]
                text = completion.text
                n_toks = len(completion.token_ids)
                total_tokens += n_toks
                scores = reward_fn(text, ex["ground_truth"])
                fmt = float(scores["format_reward"])
                ans = float(scores["answer_reward"])
                rew = float(scores["reward"])
                if fmt == 1.0 and ans == 1.0:
                    cat = 1
                elif fmt == 1.0 and ans == 0.0:
                    cat = 2
                else:
                    cat = 3
                rec = {
                    "idx": idx,
                    "question": ex["question"],
                    "ground_truth": ex["ground_truth"],
                    "prompt": prompt,
                    "response": text,
                    "num_tokens": n_toks,
                    "finish_reason": completion.finish_reason,
                    "format_reward": fmt,
                    "answer_reward": ans,
                    "reward": rew,
                    "category": cat,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if cat == 1:
                    cat1.append(rec)
                elif cat == 2:
                    cat2.append(rec)
                else:
                    cat3.append(rec)

        n = len(examples)
        prompt_summary = {
            "elapsed_seconds": round(elapsed, 2),
            "throughput_examples_per_sec": round(n / elapsed, 2),
            "avg_response_tokens": round(total_tokens / n, 2),
            "cat1_format1_correct1": len(cat1),
            "cat2_format1_correct0": len(cat2),
            "cat3_format0_correct0": len(cat3),
            "accuracy": round(len(cat1) / n, 4),
            "format_rate": round((len(cat1) + len(cat2)) / n, 4),
            "samples_cat1": rng.sample(cat1, min(5, len(cat1))),
            "samples_cat2": rng.sample(cat2, min(args.sample_k, len(cat2))),
            "samples_cat3": rng.sample(cat3, min(args.sample_k, len(cat3))),
        }
        summary["prompts"][name] = prompt_summary
        print(
            f"[{name}] acc={prompt_summary['accuracy']:.4f} "
            f"fmt={prompt_summary['format_rate']:.4f} "
            f"cat1={len(cat1)} cat2={len(cat2)} cat3={len(cat3)} "
            f"avg_len={prompt_summary['avg_response_tokens']} "
            f"({elapsed:.1f}s, {n/elapsed:.1f} ex/s)",
            flush=True,
        )

    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
