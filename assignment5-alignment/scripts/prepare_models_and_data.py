"""Download open models into /tmp/a5_hf_cache and reconstruct the single-turn
safety-augmented UltraChat-200K SFT dataset from HuggingFaceH4/ultrachat_200k
and vinid/safety-tuned-llamas.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import shutil
import urllib.request
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import snapshot_download


SAFETY_TUNED_LLAMAS_URLS = [
    "https://raw.githubusercontent.com/vinid/safety-tuned-llamas/main/data/training/saferpaca_instructions_2000.json",
    "https://raw.githubusercontent.com/vinid/safety-tuned-llamas/main/data/training/saferpaca_instructions_1000.json",
    "https://raw.githubusercontent.com/vinid/safety-tuned-llamas/main/data/training/saferpaca_instructions_500.json",
]


def download_model(repo_id: str, local_dir: Path) -> None:
    if (local_dir / "config.json").exists() and any(local_dir.glob("*.safetensors")):
        print(f"[skip] Model already present at {local_dir}", flush=True)
        return
    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"[download] {repo_id} -> {local_dir}", flush=True)
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(local_dir),
        ignore_patterns=["*.msgpack", "*.h5", "original/*"],
    )
    print(f"[done] {repo_id}", flush=True)


def _discover_github_safety_urls() -> list[str]:
    api_url = "https://api.github.com/repos/vinid/safety-tuned-llamas/contents/data/training"
    try:
        req = urllib.request.Request(api_url, headers={"User-Agent": "cs336-a5-builder"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            items = json.loads(resp.read().decode("utf-8"))
        urls = [
            it["download_url"]
            for it in items
            if isinstance(it, dict) and it.get("download_url") and it["name"].endswith(".json")
        ]
        urls.sort(key=lambda u: ("2000" not in u, "saferpaca" not in u, u))
        return urls
    except Exception as exc:
        print(f"[warn] GitHub API listing failed: {exc}", flush=True)
        return []


def fetch_safety_examples() -> tuple[list[dict[str, str]], str]:
    """Fetch safety instruction-response pairs from vinid/safety-tuned-llamas."""
    candidate_urls = list(SAFETY_TUNED_LLAMAS_URLS)
    for url in _discover_github_safety_urls():
        if url not in candidate_urls:
            candidate_urls.append(url)
    for url in candidate_urls:
        try:
            print(f"[download] {url}", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "cs336-a5-builder"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            examples: list[dict[str, str]] = []
            for row in raw:
                inst = (row.get("instruction") or "").strip()
                inp = (row.get("input") or "").strip()
                out = (row.get("output") or "").strip()
                prompt = f"{inst}\n\n{inp}" if inp else inst
                if prompt and out:
                    examples.append({"prompt": prompt, "response": out, "source": "safety_tuned_llamas"})
            if examples:
                print(f"[done] Loaded {len(examples)} safety-tuned-llamas examples from {url}", flush=True)
                return examples, url
        except Exception as exc:
            print(f"[warn] Failed to fetch {url}: {exc}", flush=True)
    raise RuntimeError("Could not download vinid/safety-tuned-llamas dataset.")


def extract_first_turn(row: dict) -> dict[str, str] | None:
    messages = row.get("messages") or []
    prompt = None
    response = None
    for msg in messages:
        role = msg.get("role")
        content = (msg.get("content") or "").strip()
        if prompt is None and role == "user" and content:
            prompt = content
        elif prompt is not None and role == "assistant" and content:
            response = content
            break
    if prompt and response:
        return {"prompt": prompt, "response": response}
    return None


def build_sft_dataset(
    output_dir: Path,
    max_train_ultrachat: int | None = None,
    max_test_ultrachat: int | None = None,
    seed: int = 42,
) -> None:
    train_path = output_dir / "train.jsonl.gz"
    test_path = output_dir / "test.jsonl.gz"
    meta_path = output_dir / "dataset_meta.json"
    if train_path.exists() and test_path.exists() and meta_path.exists():
        print(f"[skip] Reconstructed SFT dataset already exists at {output_dir}", flush=True)
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    safety_rows, safety_url = fetch_safety_examples()

    rng = random.Random(seed)
    rng.shuffle(safety_rows)
    n_safety_test = max(1, int(0.05 * len(safety_rows)))
    safety_test = [{"prompt": r["prompt"], "response": r["response"]} for r in safety_rows[:n_safety_test]]
    safety_train = [{"prompt": r["prompt"], "response": r["response"]} for r in safety_rows[n_safety_test:]]

    print("[stream] Loading HuggingFaceH4/ultrachat_200k train_sft...", flush=True)
    ds_train = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
    uc_train: list[dict[str, str]] = []
    for row in ds_train:
        item = extract_first_turn(row)
        if item is not None:
            uc_train.append(item)
            if max_train_ultrachat is not None and len(uc_train) >= max_train_ultrachat:
                break
        if len(uc_train) % 25000 == 0 and len(uc_train) > 0:
            print(f"  collected {len(uc_train)} train_sft single-turn examples...", flush=True)

    print("[stream] Loading HuggingFaceH4/ultrachat_200k test_sft...", flush=True)
    ds_test = load_dataset("HuggingFaceH4/ultrachat_200k", split="test_sft", streaming=True)
    uc_test: list[dict[str, str]] = []
    for row in ds_test:
        item = extract_first_turn(row)
        if item is not None:
            uc_test.append(item)
            if max_test_ultrachat is not None and len(uc_test) >= max_test_ultrachat:
                break

    all_train = uc_train + safety_train
    all_test = uc_test + safety_test
    rng.shuffle(all_train)
    rng.shuffle(all_test)

    with gzip.open(train_path, "wt", encoding="utf-8") as f:
        for ex in all_train:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    with gzip.open(test_path, "wt", encoding="utf-8") as f:
        for ex in all_test:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    meta = {
        "ultrachat_train_count": len(uc_train),
        "safety_train_count": len(safety_train),
        "total_train_count": len(all_train),
        "ultrachat_test_count": len(uc_test),
        "safety_test_count": len(safety_test),
        "total_test_count": len(all_test),
        "seed": seed,
        "sources": [
            "HuggingFaceH4/ultrachat_200k (train_sft / test_sft, first user-assistant turn)",
            safety_url,
        ],
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[done] Wrote reconstructed SFT dataset: {meta}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-root", type=Path, default=Path("/tmp/a5_hf_cache"))
    parser.add_argument(
        "--sft-output-dir",
        type=Path,
        default=Path("data/safety_augmented_ultrachat_200k_single_turn"),
    )
    parser.add_argument("--max-train-ultrachat", type=int, default=None)
    parser.add_argument("--max-test-ultrachat", type=int, default=None)
    parser.add_argument("--skip-models", action="store_true")
    parser.add_argument("--skip-sft-data", action="store_true")
    args = parser.parse_args()

    os.environ["HF_HOME"] = str(args.cache_root)
    os.environ["HF_HUB_CACHE"] = str(args.cache_root / "hub")
    os.environ["HF_DATASETS_CACHE"] = str(args.cache_root / "datasets")

    if not args.skip_models:
        download_model("allenai/OLMo-2-0425-1B", args.cache_root / "models" / "OLMo-2-0425-1B")
        download_model("Qwen/Qwen2.5-7B-Instruct", args.cache_root / "models" / "Qwen2.5-7B-Instruct")
        for sub in ("hub", "xet"):
            p = args.cache_root / sub
            if p.exists():
                shutil.rmtree(p, ignore_errors=True)

    if not args.skip_sft_data:
        build_sft_dataset(
            output_dir=args.sft_output_dir,
            max_train_ultrachat=args.max_train_ultrachat,
            max_test_ultrachat=args.max_test_ultrachat,
        )


if __name__ == "__main__":
    main()
