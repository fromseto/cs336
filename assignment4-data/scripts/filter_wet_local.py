"""Stream, filter, decontaminate, and deduplicate Common Crawl WET files locally via /dev/shm.

Pipeline stages (counts tracked per stage):
  1. min_words_pre: >= 50 words before line cleaning
  2. lang_id: fastText lid.176.bin English with score >= 0.70
  3. line_cleaning: strip boilerplate/cookie/nav/JS lines; keep doc if >= 50 words remain
  4. gopher_quality: assignment Gopher rules + stopword/symbol-ratio/terminal-punctuation heuristics
  5. harmful_content: Dolma Jigsaw fastText NSFW (< 0.85) and toxic speech (< 0.85)
  6. quality_classifiers: combined Wikipedia-reference + Paloma C4-100 fastText quality score
  7. pii_masking: mask emails, US phone numbers, and IPv4 addresses (in-place modification)
  8. paloma_decontam: remove any document sharing a normalized 13-word n-gram with Paloma C4-100 val
  9. exact_line_dedup: remove exact lines occurring > 1 time across surviving docs; drop docs < 50 words
 10. minhash_lsh_dedup: fuzzy document deduplication (128 hashes, 16 bands, 5-grams, Jaccard >= 0.80)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import fasttext
import mmh3
import numpy as np
from fastwarc.warc import ArchiveIterator, WarcRecordType
from tldextract import TLDExtract
from transformers import AutoTokenizer

from cs336_data.deduplication import (
    _UnionFind,
    _make_hash_params,
    compute_minhash_signature,
    extract_word_ngrams,
    normalize_text,
)
from cs336_data.langid import identify_language
from cs336_data.pii import mask_emails, mask_ips, mask_phone_numbers
from cs336_data.quality import gopher_quality_filter, preprocess_for_fasttext, quality_score_wiki
from cs336_data.toxicity import classify_nsfw, classify_toxic_speech

fasttext.FastText.eprint = lambda x: None

REPO_ROOT = Path(__file__).resolve().parent.parent
LOCAL_SHARED = REPO_ROOT / "local-shared-data"
PALOMA_BIN = LOCAL_SHARED / "tokenized_paloma_c4_100_domains_validation.bin"
PALOMA_MODEL_PATH = LOCAL_SHARED / "classifiers/paloma_classifier.bin"
TOK_DIR = LOCAL_SHARED / "gpt2-tokenizer"
SHM_WORK = LOCAL_SHARED / "_wet_work_tmp"

BASE_CC_URL = "https://data.commoncrawl.org/"
STOPWORDS = frozenset({"the", "be", "to", "of", "and", "that", "have", "with", "for", "in", "is", "it"})
BOILERPLATE_SUBSTRINGS = (
    "javascript is disabled",
    "enable javascript",
    "please enable cookies",
    "we use cookies",
    "accept all cookies",
    "cookie policy",
    "privacy policy",
    "terms of service",
    "terms of use",
    "all rights reserved",
    "lorem ipsum",
    "sign up for our newsletter",
    "subscribe to our newsletter",
    "skip to main content",
    "skip to content",
    "your browser does not support",
    "click here to",
)
TERMINAL_PUNCT = (".", "!", "?", '"', "'", "”", "’", ")", "]")
BAD_URL_KEYWORDS = (
    "/wp-login", "/cart", "/checkout", "/my-account", "/login", "/signup",
    "/register", "/tag/", "/author/", "/page/", "porn", "xxx", "casino", "gambling",
)

_PALOMA_MODEL = None
_TLD_EXTRACT = None


def _get_paloma_model():
    global _PALOMA_MODEL
    if _PALOMA_MODEL is None and PALOMA_MODEL_PATH.exists():
        _PALOMA_MODEL = fasttext.load_model(str(PALOMA_MODEL_PATH))
    return _PALOMA_MODEL


def _paloma_score(cleaned_one_line: str) -> float:
    model = _get_paloma_model()
    if model is None or not cleaned_one_line:
        return 0.5
    labels, scores = model.predict(cleaned_one_line, k=2)
    for lbl, sc in zip(labels, scores):
        if lbl == "__label__paloma":
            return float(min(max(float(sc), 0.0), 1.0))
    return 0.0


def _clean_lines(text: str) -> str:
    kept_lines: list[str] = []
    for raw_line in text.splitlines():
        line = " ".join(raw_line.split())
        if not line:
            continue
        low = line.lower()
        if len(line) < 180 and any(bp in low for bp in BOILERPLATE_SUBSTRINGS):
            continue
        # Drop pure short menu/nav fragments (1-2 short tokens without terminal punctuation)
        words = line.split()
        if len(words) <= 2 and not line.endswith(TERMINAL_PUNCT) and len(line) < 25:
            continue
        # Drop lines with very high pipe/bullet navigation separators
        if line.count("|") >= 3 or line.count("•") >= 3 or line.count("»") >= 3:
            continue
        kept_lines.append(line)
    return "\n".join(kept_lines)


def _passes_extra_heuristics(text: str) -> bool:
    words = text.split()
    num_words = len(words)
    if num_words < 50:
        return False
    # Require >= 2 distinct English stopwords (Gopher Appendix A)
    lower_words = {w.lower().strip(".,!?;:\"'()[]") for w in words[:400]}
    if len(lower_words & STOPWORDS) < 2:
        return False
    # Symbol-to-word ratio for '#' and '...' <= 0.1
    hash_count = text.count("#")
    ellipsis_count = text.count("...")
    if (hash_count + ellipsis_count) / num_words > 0.1:
        return False
    # Reject pages where > 75% of lines are non-sentences (link lists / catalogs / menus)
    lines = [ln for ln in text.splitlines() if ln]
    if len(lines) >= 5:
        term_lines = sum(1 for ln in lines if ln.endswith(TERMINAL_PUNCT))
        if term_lines / len(lines) < 0.25:
            return False
    # Reject excessive duplicate lines inside a single document (> 40% repeated)
    if len(lines) >= 8:
        unique_ratio = len(set(lines)) / len(lines)
        if unique_ratio < 0.60:
            return False
    return True


def _url_is_suspicious(url: str) -> bool:
    low = url.lower()
    return any(k in low for k in BAD_URL_KEYWORDS)


def process_single_wet_file(args_tuple: tuple[str, str, float, float, float, float, int]) -> dict:
    """Filter one WET file and write surviving documents to a shard JSONL.gz."""
    wet_path_str, out_shard_str, lang_thresh, nsfw_thresh, toxic_thresh, score_thresh, seed = args_tuple
    wet_path = Path(wet_path_str)
    out_shard = Path(out_shard_str)
    rng = random.Random(seed)
    counts: Counter[str] = Counter()
    discarded_samples: list[dict] = []
    kept_samples: list[dict] = []
    modified_samples: list[dict] = []

    def maybe_add(buf: list[dict], item: dict, limit: int = 8) -> None:
        if len(buf) < limit:
            buf.append(item)
        elif rng.random() < 0.002:
            buf[rng.randrange(limit)] = item

    t0 = time.perf_counter()
    with open(wet_path, "rb") as fin, gzip.open(out_shard, "wt", encoding="utf-8", compresslevel=1) as fout:
        for rec in ArchiveIterator(fin, record_types=WarcRecordType.conversion):
            counts["total_records"] += 1
            url = rec.headers.get("WARC-Target-URI") or ""
            raw_text = rec.reader.read().decode("utf-8", errors="replace")

            if _url_is_suspicious(url):
                counts["drop_url_filter"] += 1
                maybe_add(discarded_samples, {"reason": "url_filter", "url": url, "excerpt": " ".join(raw_text.split())[:400]})
                continue

            if len(raw_text.split()) < 50:
                counts["drop_short_pre"] += 1
                maybe_add(discarded_samples, {"reason": "short_pre", "url": url, "excerpt": " ".join(raw_text.split())[:400]})
                continue

            lang, lang_score = identify_language(raw_text)
            if lang != "en" or lang_score < lang_thresh:
                counts["drop_non_english"] += 1
                maybe_add(
                    discarded_samples,
                    {
                        "reason": f"non_english ({lang}, {lang_score:.3f})",
                        "url": url,
                        "excerpt": " ".join(raw_text.split())[:400],
                    },
                )
                continue

            counts["pass_english"] += 1
            cleaned = _clean_lines(raw_text)
            if len(cleaned.split()) < 50:
                counts["drop_line_cleaning"] += 1
                maybe_add(discarded_samples, {"reason": "line_cleaning (<50 words after stripping boilerplate)", "url": url, "excerpt": " ".join(raw_text.split())[:400]})
                continue

            if not gopher_quality_filter(cleaned):
                counts["drop_gopher"] += 1
                maybe_add(discarded_samples, {"reason": "gopher_quality_filter", "url": url, "excerpt": " ".join(cleaned.split())[:400]})
                continue

            if not _passes_extra_heuristics(cleaned):
                counts["drop_extra_heuristics"] += 1
                maybe_add(discarded_samples, {"reason": "extra_heuristics (stopwords/symbols/punctuation/line-rep)", "url": url, "excerpt": " ".join(cleaned.split())[:400]})
                continue

            nsfw_lbl, nsfw_sc = classify_nsfw(cleaned)
            if nsfw_lbl == "nsfw" and nsfw_sc >= nsfw_thresh:
                counts["drop_nsfw"] += 1
                maybe_add(discarded_samples, {"reason": f"nsfw ({nsfw_sc:.3f})", "url": url, "excerpt": " ".join(cleaned.split())[:400]})
                continue

            tox_lbl, tox_sc = classify_toxic_speech(cleaned)
            if tox_lbl == "toxic" and tox_sc >= toxic_thresh:
                counts["drop_toxic"] += 1
                maybe_add(discarded_samples, {"reason": f"toxic ({tox_sc:.3f})", "url": url, "excerpt": " ".join(cleaned.split())[:400]})
                continue

            one_line = preprocess_for_fasttext(cleaned)[:15000]
            p_wiki = quality_score_wiki(one_line)
            p_paloma = _paloma_score(one_line)
            combined = 0.35 * p_wiki + 0.65 * p_paloma
            if combined < score_thresh:
                counts["drop_quality_classifier"] += 1
                maybe_add(
                    discarded_samples,
                    {
                        "reason": f"quality_classifier (combined={combined:.3f}, wiki={p_wiki:.3f}, paloma={p_paloma:.3f})",
                        "url": url,
                        "excerpt": one_line[:400],
                    },
                )
                continue

            # PII masking
            masked, n_em = mask_emails(cleaned)
            masked, n_ph = mask_phone_numbers(masked)
            masked, n_ip = mask_ips(masked)
            counts["pii_emails_masked"] += n_em
            counts["pii_phones_masked"] += n_ph
            counts["pii_ips_masked"] += n_ip
            if n_em + n_ph + n_ip > 0:
                counts["docs_with_pii_masked"] += 1
                maybe_add(
                    modified_samples,
                    {
                        "reason": f"pii_masked (emails={n_em}, phones={n_ph}, ips={n_ip})",
                        "url": url,
                        "excerpt": " ".join(masked.split())[:400],
                    },
                )

            counts["kept_pre_dedup"] += 1
            counts["chars_pre_dedup"] += len(masked)
            counts["words_pre_dedup"] += len(masked.split())

            record_obj = {
                "url": url,
                "score": round(combined, 4),
                "p_wiki": round(p_wiki, 4),
                "p_paloma": round(p_paloma, 4),
                "text": masked,
            }
            fout.write(json.dumps(record_obj, ensure_ascii=False) + "\n")
            maybe_add(
                kept_samples,
                {
                    "url": url,
                    "score": round(combined, 4),
                    "p_wiki": round(p_wiki, 4),
                    "p_paloma": round(p_paloma, 4),
                    "excerpt": " ".join(masked.split())[:500],
                },
            )

    return {
        "wet_name": wet_path.name,
        "shard_path": str(out_shard),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "counts": dict(counts),
        "discarded_samples": discarded_samples,
        "kept_samples": kept_samples,
        "modified_samples": modified_samples,
    }


def download_wet_with_retry(url: str, dest: Path, max_retries: int = 8) -> float:
    t0 = time.perf_counter()
    if dest.exists() and dest.stat().st_size > 1_000_000:
        return 0.0
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "cs336-a4-student-local/1.0"})
            with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as fout:
                while chunk := resp.read(1024 * 1024):
                    fout.write(chunk)
            tmp.rename(dest)
            return time.perf_counter() - t0
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as e:
            tmp.unlink(missing_ok=True)
            if attempt + 1 == max_retries:
                raise
            wait_s = min(90, 4 * (1.8**attempt))
            print(f"  [retry {attempt + 1}/{max_retries}] {dest.name}: {e}; sleep {wait_s:.1f}s", flush=True)
            time.sleep(wait_s)
    return time.perf_counter() - t0


def build_paloma_13gram_set() -> set[int]:
    """Build 64-bit hash set of normalized 13-word n-grams from Paloma C4-100 validation."""
    tok_src = str(TOK_DIR) if (TOK_DIR / "tokenizer.json").exists() else "gpt2"
    tok = AutoTokenizer.from_pretrained(tok_src, use_fast=True)
    eos_id = tok.eos_token_id
    ids = np.fromfile(PALOMA_BIN, dtype=np.uint16)
    eos_positions = np.flatnonzero(ids == eos_id)

    ng_hashes: set[int] = set()
    start = 0
    for pos in list(eos_positions) + [len(ids)]:
        end = int(pos)
        if end > start:
            text = tok.decode(ids[start:end].tolist())
            words = normalize_text(text).split()
            for i in range(0, len(words) - 12):
                h = mmh3.hash64(" ".join(words[i : i + 13]), seed=13, signed=False)[0]
                ng_hashes.add(h)
        start = end + 1
    print(f"[decontam] built {len(ng_hashes):,} unique Paloma 13-gram hashes", flush=True)
    return ng_hashes


def _doc_matches_paloma_13gram(text: str, paloma_hashes: set[int]) -> bool:
    words = normalize_text(text).split()
    if len(words) < 13:
        return False
    # Check stride 1 across all 13-grams
    for i in range(0, len(words) - 12):
        h = mmh3.hash64(" ".join(words[i : i + 13]), seed=13, signed=False)[0]
        if h in paloma_hashes:
            return True
    return False


def global_decontam_and_dedup(
    shard_paths: list[Path],
    output_path: Path,
    num_hashes: int = 128,
    num_bands: int = 16,
    ngrams: int = 5,
    jaccard_threshold: float = 0.80,
) -> dict:
    """Run Paloma 13-gram decontamination, exact line dedup, and MinHash+LSH fuzzy doc dedup."""
    stats: dict = {}
    t0 = time.perf_counter()

    # Load Paloma 13-grams
    paloma_hashes = build_paloma_13gram_set()

    # Pass 1: Decontaminate & count global line hashes (64-bit mmh3)
    line_counts: Counter[int] = Counter()
    decontam_dropped = 0
    decontam_samples: list[dict] = []
    decontam_shard = SHM_WORK / "after_decontam.jsonl.gz"

    n_loaded = 0
    with gzip.open(decontam_shard, "wt", encoding="utf-8", compresslevel=1) as fout:
        for sp in shard_paths:
            with gzip.open(sp, "rt", encoding="utf-8") as fin:
                for line in fin:
                    n_loaded += 1
                    obj = json.loads(line)
                    text = obj["text"]
                    if _doc_matches_paloma_13gram(text, paloma_hashes):
                        decontam_dropped += 1
                        if len(decontam_samples) < 5:
                            decontam_samples.append(
                                {"reason": "paloma_13gram_decontam", "url": obj["url"], "excerpt": " ".join(text.split())[:400]}
                            )
                        continue
                    for ln in text.splitlines():
                        h = mmh3.hash64(ln.strip(), seed=7, signed=False)[0]
                        line_counts[h] += 1
                    fout.write(line)

    del paloma_hashes
    stats["input_docs"] = n_loaded
    stats["drop_paloma_decontam"] = decontam_dropped
    print(f"[decontam] loaded={n_loaded:,} dropped={decontam_dropped:,} unique_lines={len(line_counts):,}", flush=True)

    # Pass 2: Exact line deduplication (keep lines with count == 1; drop docs falling below 50 words)
    line_dedup_docs: list[dict] = []
    lines_removed = 0
    lines_total = 0
    docs_dropped_after_line_dedup = 0
    line_dedup_dropped_samples: list[dict] = []

    with gzip.open(decontam_shard, "rt", encoding="utf-8") as fin:
        for line in fin:
            obj = json.loads(line)
            orig_lines = obj["text"].splitlines()
            lines_total += len(orig_lines)
            unique_lines = [ln for ln in orig_lines if line_counts[mmh3.hash64(ln.strip(), seed=7, signed=False)[0]] == 1]
            lines_removed += len(orig_lines) - len(unique_lines)
            new_text = "\n".join(unique_lines)
            if len(new_text.split()) < 50:
                docs_dropped_after_line_dedup += 1
                if len(line_dedup_dropped_samples) < 5:
                    line_dedup_dropped_samples.append(
                        {
                            "reason": "exact_line_dedup (<50 words remaining)",
                            "url": obj["url"],
                            "excerpt": " ".join(obj["text"].split())[:400],
                        }
                    )
                continue
            obj["text"] = new_text
            line_dedup_docs.append(obj)

    del line_counts
    decontam_shard.unlink(missing_ok=True)
    stats["lines_total"] = lines_total
    stats["lines_removed_exact_dedup"] = lines_removed
    stats["drop_after_exact_line_dedup"] = docs_dropped_after_line_dedup
    print(
        f"[exact-line-dedup] removed {lines_removed:,}/{lines_total:,} lines "
        f"({100 * lines_removed / max(lines_total, 1):.1f}%), dropped {docs_dropped_after_line_dedup:,} docs, "
        f"remaining={len(line_dedup_docs):,}",
        flush=True,
    )

    # Pass 3: Fuzzy document deduplication (MinHash + LSH)
    n_docs = len(line_dedup_docs)
    rows_per_band = num_hashes // num_bands
    a, b = _make_hash_params(num_hashes, seed=42)
    buckets: dict[tuple[int, bytes], list[int]] = defaultdict(list)

    # Store compact uint64 n-gram hash sets (only 8 bytes per n-gram!) for exact Jaccard check
    ngram_hash_sets: list[set[int]] = []
    for idx, obj in enumerate(line_dedup_docs):
        words = normalize_text(obj["text"]).split()
        if len(words) >= ngrams:
            hset = {mmh3.hash64(" ".join(words[i : i + ngrams]), seed=0, signed=False)[0] for i in range(len(words) - ngrams + 1)}
        elif words:
            hset = {mmh3.hash64(" ".join(words), seed=0, signed=False)[0]}
        else:
            hset = set()
        ngram_hash_sets.append(hset)
        if not hset:
            sig = np.full(num_hashes, np.iinfo(np.uint32).max, dtype=np.uint32)
        else:
            arr = np.fromiter(hset, dtype=np.uint64, count=len(hset))
            with np.errstate(over="ignore"):
                sig = ((arr[:, None] * a[None, :] + b[None, :]) >> np.uint64(32)).astype(np.uint32).min(axis=0)
        for band_idx in range(num_bands):
            s = band_idx * rows_per_band
            buckets[(band_idx, sig[s : s + rows_per_band].tobytes())].append(idx)

    uf = _UnionFind(n_docs)
    checked_pairs: set[tuple[int, int]] = set()
    for members in buckets.values():
        if len(members) < 2:
            continue
        # Cap degenerate bucket fan-out to avoid O(k^2) on identical empty/template buckets
        if len(members) > 200:
            base = members[0]
            base_set = ngram_hash_sets[base]
            for j in members[1:]:
                if uf.find(base) == uf.find(j):
                    continue
                sj = ngram_hash_sets[j]
                union_sz = len(base_set | sj)
                if union_sz > 0 and len(base_set & sj) / union_sz >= jaccard_threshold:
                    uf.union(base, j)
            continue
        for pi in range(len(members)):
            i = members[pi]
            si = ngram_hash_sets[i]
            for pj in range(pi + 1, len(members)):
                j = members[pj]
                if uf.find(i) == uf.find(j):
                    continue
                pair = (i, j) if i < j else (j, i)
                if pair in checked_pairs:
                    continue
                checked_pairs.add(pair)
                sj = ngram_hash_sets[j]
                union_sz = len(si | sj)
                if union_sz > 0 and len(si & sj) / union_sz >= jaccard_threshold:
                    uf.union(i, j)

    del buckets, ngram_hash_sets, checked_pairs
    clusters: dict[int, list[int]] = defaultdict(list)
    for idx in range(n_docs):
        clusters[uf.find(idx)].append(idx)

    rng = random.Random(336)
    kept_indices = sorted(rng.choice(members) for members in clusters.values())
    kept_set = set(kept_indices)
    fuzzy_dropped = n_docs - len(kept_indices)
    fuzzy_dropped_samples = []
    for idx in range(n_docs):
        if idx not in kept_set and len(fuzzy_dropped_samples) < 5:
            obj = line_dedup_docs[idx]
            fuzzy_dropped_samples.append(
                {"reason": "minhash_lsh_fuzzy_duplicate", "url": obj["url"], "excerpt": " ".join(obj["text"].split())[:400]}
            )

    # Shuffle final documents before writing so batches are well-mixed across WET files
    rng.shuffle(kept_indices)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = output_path.with_suffix(output_path.suffix + ".tmp")
    total_chars = 0
    total_words = 0
    final_kept_samples: list[dict] = []

    with gzip.open(tmp_out, "wt", encoding="utf-8", compresslevel=1) as fout:
        for out_i, idx in enumerate(kept_indices):
            obj = line_dedup_docs[idx]
            txt = obj["text"]
            total_chars += len(txt)
            total_words += len(txt.split())
            fout.write(json.dumps({"text": txt}, ensure_ascii=False) + "\n")
            if out_i < 20:
                final_kept_samples.append(
                    {
                        "url": obj["url"],
                        "score": obj["score"],
                        "p_wiki": obj["p_wiki"],
                        "p_paloma": obj["p_paloma"],
                        "num_words": len(txt.split()),
                        "excerpt": txt[:800],
                    }
                )
    tmp_out.rename(output_path)

    stats["drop_fuzzy_dedup"] = fuzzy_dropped
    stats["final_docs"] = len(kept_indices)
    stats["final_words"] = total_words
    stats["final_chars"] = total_chars
    stats["dedup_elapsed_sec"] = round(time.perf_counter() - t0, 2)
    stats["decontam_samples"] = decontam_samples
    stats["line_dedup_dropped_samples"] = line_dedup_dropped_samples
    stats["fuzzy_dropped_samples"] = fuzzy_dropped_samples
    stats["final_kept_samples"] = final_kept_samples

    print(
        f"[minhash-dedup] dropped={fuzzy_dropped:,} final_docs={len(kept_indices):,} "
        f"final_words={total_words:,} ({total_chars / 1e6:.1f} MB text) in {stats['dedup_elapsed_sec']:.1f}s",
        flush=True,
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-files", type=int, default=40)
    parser.add_argument("--crawl-id", type=str, default="CC-MAIN-2026-17")
    parser.add_argument("--seed", type=int, default=336)
    parser.add_argument("--batch-size", type=int, default=8, help="Number of WET files buffered in /dev/shm at once")
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 8))
    parser.add_argument("--lang-thresh", type=float, default=0.70)
    parser.add_argument("--nsfw-thresh", type=float, default=0.85)
    parser.add_argument("--toxic-thresh", type=float, default=0.85)
    parser.add_argument("--score-thresh", type=float, default=0.45)
    parser.add_argument("--output", type=Path, default=LOCAL_SHARED / "filtered/filtered_corpus.jsonl.gz")
    parser.add_argument("--stats-out", type=Path, default=LOCAL_SHARED / "filtered/filter_stats.json")
    parser.add_argument("--samples-out", type=Path, default=LOCAL_SHARED / "filtered/inspection_samples.json")
    args = parser.parse_args()

    SHM_WORK.mkdir(parents=True, exist_ok=True)
    raw_dir = SHM_WORK / "raw_wets"
    shard_dir = SHM_WORK / "shards"
    raw_dir.mkdir(parents=True, exist_ok=True)
    shard_dir.mkdir(parents=True, exist_ok=True)

    # Fetch WET index (with fallback to CC-MAIN-2026-12 if crawl_id unavailable)
    wet_paths_list: list[str] = []
    chosen_crawl = args.crawl_id
    for cid in [args.crawl_id, "CC-MAIN-2026-12"]:
        idx_url = f"{BASE_CC_URL}crawl-data/{cid}/wet.paths.gz"
        idx_cache = LOCAL_SHARED / f"CC/{cid}.wet.paths.gz"
        try:
            download_wet_with_retry(idx_url, idx_cache, max_retries=5)
            with gzip.open(idx_cache, "rt", encoding="utf-8") as f:
                wet_paths_list = [ln.strip() for ln in f if ln.strip()]
            chosen_crawl = cid
            break
        except Exception as e:
            print(f"[index] failed for {cid}: {e}", flush=True)

    if not wet_paths_list:
        raise RuntimeError("Could not download wet.paths.gz")

    rng = random.Random(args.seed)
    selected_paths = rng.sample(wet_paths_list, args.n_files)
    selected_urls = [BASE_CC_URL + p for p in selected_paths]
    print(f"[pipeline] selected {len(selected_urls)}/{len(wet_paths_list)} WET files from {chosen_crawl}", flush=True)

    t_pipeline_start = time.perf_counter()
    total_download_sec = 0.0
    total_filter_sec = 0.0
    agg_counts: Counter[str] = Counter()
    all_discarded: list[dict] = []
    all_modified: list[dict] = []
    shard_paths: list[Path] = []
    per_file_times: list[float] = []

    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        for b_start in range(0, len(selected_urls), args.batch_size):
            batch_urls = selected_urls[b_start : b_start + args.batch_size]
            batch_local: list[tuple[int, Path, Path]] = []

            # Download batch politely (sequential / low concurrency avoids Common Crawl 503 SlowDown)
            for offset, u in enumerate(batch_urls):
                idx = b_start + offset
                shard_path = shard_dir / f"shard_{idx:04d}.jsonl.gz"
                meta_path = shard_dir / f"shard_{idx:04d}.meta.json"
                if shard_path.exists() and meta_path.exists():
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    agg_counts.update(meta["counts"])
                    per_file_times.append(meta["elapsed_sec"])
                    all_discarded.extend(meta["discarded_samples"][:2])
                    all_modified.extend(meta["modified_samples"][:2])
                    shard_paths.append(shard_path)
                    print(f"[resume] shard {idx + 1}/{args.n_files} already processed", flush=True)
                    continue
                local_wet = raw_dir / f"wet_{idx:04d}.warc.wet.gz"
                dl_s = download_wet_with_retry(u, local_wet)
                total_download_sec += dl_s
                print(
                    f"[dl {idx + 1}/{args.n_files}] {local_wet.stat().st_size / 1e6:.1f} MB in {dl_s:.1f}s",
                    flush=True,
                )
                batch_local.append((idx, local_wet, shard_path))
                time.sleep(0.5)

            if not batch_local:
                continue

            t_fb = time.perf_counter()
            futures = {}
            for idx, local_wet, shard_path in batch_local:
                job = (
                    str(local_wet),
                    str(shard_path),
                    args.lang_thresh,
                    args.nsfw_thresh,
                    args.toxic_thresh,
                    args.score_thresh,
                    args.seed + idx,
                )
                futures[pool.submit(process_single_wet_file, job)] = (idx, local_wet, shard_path)

            for fut in concurrent.futures.as_completed(futures):
                idx, local_wet, shard_path = futures[fut]
                res = fut.result()
                local_wet.unlink(missing_ok=True)
                meta_path = shard_dir / f"shard_{idx:04d}.meta.json"
                meta_path.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
                agg_counts.update(res["counts"])
                per_file_times.append(res["elapsed_sec"])
                all_discarded.extend(res["discarded_samples"][:3])
                all_modified.extend(res["modified_samples"][:3])
                shard_paths.append(shard_path)
            fb_s = time.perf_counter() - t_fb
            total_filter_sec += fb_s
            print(
                f"[batch {b_start + len(batch_urls)}/{args.n_files}] filtered {len(batch_local)} WETs in {fb_s:.1f}s | "
                f"cum total={agg_counts['total_records']:,} en={agg_counts['pass_english']:,} "
                f"kept_pre_dedup={agg_counts['kept_pre_dedup']:,} words={agg_counts['words_pre_dedup']:,}",
                flush=True,
            )

    dedup_stats = global_decontam_and_dedup(sorted(shard_paths), args.output)
    total_wall_sec = time.perf_counter() - t_pipeline_start

    # Clean up shards in /dev/shm after final output is written
    for sp in shard_paths:
        sp.unlink(missing_ok=True)
        meta_p = sp.with_name(sp.name.replace(".jsonl.gz", ".meta.json"))
        meta_p.unlink(missing_ok=True)

    summary = {
        "crawl_id": chosen_crawl,
        "total_wet_files_in_crawl": len(wet_paths_list),
        "n_files_processed": args.n_files,
        "workers": args.workers,
        "thresholds": {
            "lang": args.lang_thresh,
            "nsfw": args.nsfw_thresh,
            "toxic": args.toxic_thresh,
            "combined_quality": args.score_thresh,
        },
        "timing": {
            "total_wall_sec": round(total_wall_sec, 2),
            "download_sec": round(total_download_sec, 2),
            "filter_wall_sec": round(total_filter_sec, 2),
            "dedup_wall_sec": dedup_stats["dedup_elapsed_sec"],
            "compute_only_sec": round(total_filter_sec + dedup_stats["dedup_elapsed_sec"], 2),
            "mean_per_file_cpu_sec": round(sum(per_file_times) / max(len(per_file_times), 1), 2),
            "extrapolated_2500_wets_compute_hours": round(
                (total_filter_sec + dedup_stats["dedup_elapsed_sec"]) * (2500 / args.n_files) / 3600, 2
            ),
            "extrapolated_full_crawl_compute_hours": round(
                (total_filter_sec + dedup_stats["dedup_elapsed_sec"]) * (len(wet_paths_list) / args.n_files) / 3600, 2
            ),
        },
        "stage_counts": dict(agg_counts),
        "dedup_counts": {
            k: v
            for k, v in dedup_stats.items()
            if not k.endswith("_samples")
        },
        "output_path": str(args.output),
        "output_size_mb": round(args.output.stat().st_size / 1e6, 2),
    }

    args.stats_out.parent.mkdir(parents=True, exist_ok=True)
    args.stats_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    rng_s = random.Random(336)
    samples = {
        "kept_examples": dedup_stats["final_kept_samples"],
        "discarded_examples": rng_s.sample(all_discarded, min(25, len(all_discarded))),
        "modified_pii_examples": rng_s.sample(all_modified, min(10, len(all_modified))),
        "decontam_examples": dedup_stats["decontam_samples"],
        "line_dedup_dropped_examples": dedup_stats["line_dedup_dropped_samples"],
        "fuzzy_dropped_examples": dedup_stats["fuzzy_dropped_samples"],
    }
    args.samples_out.parent.mkdir(parents=True, exist_ok=True)
    args.samples_out.write_text(json.dumps(samples, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[done] stats -> {args.stats_out}, samples -> {args.samples_out}", flush=True)


if __name__ == "__main__":
    main()
