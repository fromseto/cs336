"""Inspect reconstructed SFT dataset (Section 4.1) and Anthropic HH preference dataset (Section 6.2)."""

from __future__ import annotations

import argparse
import gzip
import json
import random
from collections import Counter
from pathlib import Path

from cs336_alignment.safety import load_anthropic_hh_dataset


def reservoir_sample_jsonl_gz(path: Path, k: int, seed: int) -> tuple[int, list[dict]]:
    rng = random.Random(seed)
    sample: list[dict] = []
    total = 0
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            total += 1
            if len(sample) < k:
                sample.append(json.loads(line))
            else:
                j = rng.randrange(total)
                if j < k:
                    sample[j] = json.loads(line)
    return total, sample


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sft-train-path",
        type=Path,
        default=Path("data/safety_augmented_ultrachat_200k_single_turn/train.jsonl.gz"),
    )
    parser.add_argument(
        "--sft-test-path",
        type=Path,
        default=Path("data/safety_augmented_ultrachat_200k_single_turn/test.jsonl.gz"),
    )
    parser.add_argument("--hh-dir", type=Path, default=Path("data/hh"))
    parser.add_argument("--output-path", type=Path, default=Path("results/supplement/data_inspection.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.output_path.parent.mkdir(parents=True, exist_ok=True)

    out: dict = {"seed": args.seed}

    if args.sft_train_path.exists():
        n_train, sft_samples = reservoir_sample_jsonl_gz(args.sft_train_path, k=10, seed=args.seed)
        n_test = 0
        if args.sft_test_path.exists():
            with gzip.open(args.sft_test_path, "rt", encoding="utf-8") as f:
                n_test = sum(1 for line in f if line.strip())
        out["sft"] = {
            "train_count": n_train,
            "test_count": n_test,
            "random_10_train_examples": sft_samples,
        }
        print(f"[SFT] train={n_train}, test={n_test}, sampled 10 examples", flush=True)

    hh_examples = load_anthropic_hh_dataset(args.hh_dir)
    source_counts = Counter(ex["source"] for ex in hh_examples)
    rng = random.Random(args.seed)
    helpful = [ex for ex in hh_examples if ex["source"].startswith("helpful")]
    harmless = [ex for ex in hh_examples if ex["source"].startswith("harmless")]

    out["hh"] = {
        "total_single_turn": len(hh_examples),
        "counts_by_source": dict(source_counts),
        "random_3_helpful": rng.sample(helpful, min(3, len(helpful))),
        "random_3_harmless": rng.sample(harmless, min(3, len(harmless))),
    }
    print(f"[HH] total_single_turn={len(hh_examples)}, counts={dict(source_counts)}", flush=True)

    args.output_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved inspection report to {args.output_path}", flush=True)


if __name__ == "__main__":
    main()
