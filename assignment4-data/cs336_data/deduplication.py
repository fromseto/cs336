from __future__ import annotations

import hashlib
import os
import random
import re
import shutil
import unicodedata
from collections import defaultdict
from pathlib import Path

import mmh3
import numpy as np

_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)


def _hash_line(line: str) -> bytes:
    """Return a fixed-size 128-bit digest of a line (ignoring trailing newline differences)."""
    normalized = line.rstrip("\r\n").encode("utf-8", errors="surrogateescape")
    return hashlib.blake2b(normalized, digest_size=16).digest()


def exact_line_deduplication(
    input_files: list[os.PathLike],
    output_directory: os.PathLike,
) -> None:
    """Perform two-pass exact line deduplication across input_files into output_directory."""
    out_dir = Path(output_directory)
    out_dir.mkdir(parents=True, exist_ok=True)

    counts: dict[bytes, int] = defaultdict(int)
    for file_path in input_files:
        with open(file_path, encoding="utf-8", errors="replace") as f:
            for line in f:
                counts[_hash_line(line)] += 1

    for file_path in input_files:
        src = Path(file_path)
        dst = out_dir / src.name
        with (
            open(src, encoding="utf-8", errors="replace") as fin,
            open(dst, "w", encoding="utf-8") as fout,
        ):
            for line in fin:
                if counts[_hash_line(line)] == 1:
                    fout.write(line)


def normalize_text(text: str) -> str:
    """Normalize text for fuzzy deduplication (NFD, strip accents, lowercase, drop punctuation, collapse spaces)."""
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = text.lower()
    text = _PUNCT_RE.sub("", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def extract_word_ngrams(text: str, n: int) -> set[str]:
    """Extract normalized word n-grams from text."""
    words = normalize_text(text).split()
    if not words:
        return set()
    if len(words) < n:
        return {" ".join(words)}
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def _make_hash_params(num_hashes: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Generate Dietzfelbinger multiply-shift uint64 hash parameters (odd multipliers a, offsets b)."""
    rng = np.random.default_rng(seed)
    a = rng.integers(1, np.iinfo(np.uint64).max, size=num_hashes, dtype=np.uint64) | np.uint64(1)
    b = rng.integers(0, np.iinfo(np.uint64).max, size=num_hashes, dtype=np.uint64)
    return a, b


def compute_minhash_signature(
    ngram_set: set[str],
    a: np.ndarray,
    b: np.ndarray,
) -> np.ndarray:
    """Compute a uint32 MinHash signature of length len(a) for an n-gram set."""
    if not ngram_set:
        return np.full(len(a), np.iinfo(np.uint32).max, dtype=np.uint32)
    base_hashes = np.fromiter(
        (mmh3.hash64(ng, seed=0, signed=False)[0] for ng in ngram_set),
        dtype=np.uint64,
        count=len(ngram_set),
    )
    # Vectorized multiply-shift universal hashing mod 2^64 -> top 32 bits
    with np.errstate(over="ignore"):
        hashed = ((base_hashes[:, None] * a[None, :] + b[None, :]) >> np.uint64(32)).astype(np.uint32)
    return hashed.min(axis=0)


class _UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, x: int, y: int) -> None:
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return
        if self.rank[rx] < self.rank[ry]:
            rx, ry = ry, rx
        self.parent[ry] = rx
        if self.rank[rx] == self.rank[ry]:
            self.rank[rx] += 1


def minhash_deduplication(
    input_files: list[os.PathLike],
    num_hashes: int,
    num_bands: int,
    ngrams: int,
    jaccard_threshold: float,
    output_directory: os.PathLike,
) -> None:
    """Perform fuzzy document deduplication with MinHash + LSH and exact Jaccard verification."""
    if num_bands <= 0 or num_hashes <= 0 or num_hashes % num_bands != 0:
        raise ValueError(f"num_hashes ({num_hashes}) must be a positive multiple of num_bands ({num_bands}).")

    out_dir = Path(output_directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not input_files:
        return

    rows_per_band = num_hashes // num_bands
    a, b = _make_hash_params(num_hashes)

    ngram_sets: list[set[str]] = []
    buckets: dict[tuple[int, bytes], list[int]] = defaultdict(list)

    for idx, file_path in enumerate(input_files):
        with open(file_path, encoding="utf-8", errors="replace") as f:
            text = f.read()
        ng_set = extract_word_ngrams(text, ngrams)
        ngram_sets.append(ng_set)
        sig = compute_minhash_signature(ng_set, a, b)
        for band_idx in range(num_bands):
            start = band_idx * rows_per_band
            band_key = sig[start : start + rows_per_band].tobytes()
            buckets[(band_idx, band_key)].append(idx)

    uf = _UnionFind(len(input_files))
    checked_pairs: set[tuple[int, int]] = set()

    for doc_indices in buckets.values():
        if len(doc_indices) < 2:
            continue
        for pos_i in range(len(doc_indices)):
            i = doc_indices[pos_i]
            set_i = ngram_sets[i]
            for pos_j in range(pos_i + 1, len(doc_indices)):
                j = doc_indices[pos_j]
                if uf.find(i) == uf.find(j):
                    continue
                pair = (i, j) if i < j else (j, i)
                if pair in checked_pairs:
                    continue
                checked_pairs.add(pair)
                set_j = ngram_sets[j]
                if not set_i and not set_j:
                    jaccard = 1.0
                else:
                    union_size = len(set_i | set_j)
                    jaccard = len(set_i & set_j) / union_size if union_size > 0 else 0.0
                if jaccard >= jaccard_threshold:
                    uf.union(i, j)

    clusters: dict[int, list[int]] = defaultdict(list)
    for idx in range(len(input_files)):
        clusters[uf.find(idx)].append(idx)

    kept_indices = {random.choice(members) for members in clusters.values()}
    for idx in sorted(kept_indices):
        src = Path(input_files[idx])
        dst = out_dir / src.name
        shutil.copyfile(src, dst)
