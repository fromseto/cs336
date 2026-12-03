"""Tokenize filtered JSONL/text documents with GPT-2 tokenizer into a uint16 .bin file."""

from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
LOCAL_TOK_DIR = REPO_ROOT / "local-shared-data/gpt2-tokenizer"

_WORKER_TOKENIZER = None
_WORKER_EOS_ID = None


def _init_worker(tok_path: str) -> None:
    global _WORKER_TOKENIZER, _WORKER_EOS_ID
    _WORKER_TOKENIZER = AutoTokenizer.from_pretrained(tok_path, use_fast=True)
    _WORKER_TOKENIZER.model_max_length = 10_000_000
    _WORKER_EOS_ID = _WORKER_TOKENIZER.eos_token_id


def _tokenize_batch(lines: list[str]) -> bytes:
    texts = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line.startswith("{"):
            texts.append(json.loads(line)["text"])
        else:
            texts.append(line)
    if not texts:
        return b""
    encodings = _WORKER_TOKENIZER(texts, add_special_tokens=False)["input_ids"]
    eos = _WORKER_EOS_ID
    flat: list[int] = []
    for ids in encodings:
        flat.extend(ids)
        flat.append(eos)
    return np.asarray(flat, dtype=np.uint16).tobytes()


def _iter_batches(input_path: Path, batch_size: int = 256):
    opener = gzip.open if input_path.suffix == ".gz" else open
    batch: list[str] = []
    with opener(input_path, "rt", encoding="utf-8") as f:
        for line in f:
            batch.append(line)
            if len(batch) >= batch_size:
                yield batch
                batch = []
    if batch:
        yield batch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True, help="Filtered .jsonl, .jsonl.gz, or .txt file")
    parser.add_argument("--output", type=Path, required=True, help="Output uint16 .bin file")
    parser.add_argument("--workers", type=int, default=min(16, multiprocessing.cpu_count()))
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--stats-out", type=Path, default=None)
    args = parser.parse_args()

    tok_source = str(LOCAL_TOK_DIR) if (LOCAL_TOK_DIR / "tokenizer.json").exists() else "gpt2"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = args.output.with_suffix(args.output.suffix + ".tmp")

    t0 = time.perf_counter()
    total_tokens = 0
    total_batches = 0

    with (
        open(tmp_out, "wb") as fout,
        multiprocessing.Pool(args.workers, initializer=_init_worker, initargs=(tok_source,)) as pool,
    ):
        for chunk_bytes in tqdm(
            pool.imap(_tokenize_batch, _iter_batches(args.input, args.batch_size), chunksize=2),
            desc="Tokenizing batches",
        ):
            if chunk_bytes:
                fout.write(chunk_bytes)
                total_tokens += len(chunk_bytes) // 2
            total_batches += 1

    tmp_out.rename(args.output)
    elapsed = time.perf_counter() - t0
    size_mb = args.output.stat().st_size / 1e6
    print(
        f"Tokenized {args.input} -> {args.output}: {total_tokens:,} uint16 tokens "
        f"({size_mb:.2f} MB) in {elapsed:.1f}s ({total_tokens / max(elapsed, 1e-6) / 1e6:.2f}M tok/s)",
        flush=True,
    )

    if args.stats_out:
        args.stats_out.parent.mkdir(parents=True, exist_ok=True)
        args.stats_out.write_text(
            json.dumps(
                {
                    "input": str(args.input),
                    "output": str(args.output),
                    "total_tokens": total_tokens,
                    "size_bytes": args.output.stat().st_size,
                    "elapsed_sec": round(elapsed, 2),
                    "tokens_per_sec": round(total_tokens / max(elapsed, 1e-6), 1),
                },
                indent=2,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
