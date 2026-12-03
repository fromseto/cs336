"""Train the Section 2.7 fastText quality classifier (Wikipedia reference pages vs random CC)."""

from __future__ import annotations

import bz2
import concurrent.futures
import gzip
import json
import random
import re
import ssl
import urllib.request
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import fasttext
from fastwarc.warc import ArchiveIterator, WarcRecordType

from cs336_data.extract import extract_text_from_html_bytes
from cs336_data.langid import identify_language
from cs336_data.quality import gopher_quality_filter, preprocess_for_fasttext
from cs336_data.toxicity import classify_nsfw, classify_toxic_speech

fasttext.FastText.eprint = lambda x: None

REPO_ROOT = Path(__file__).resolve().parent.parent
LOCAL_SHARED = REPO_ROOT / "local-shared-data"
WARC_PATH = LOCAL_SHARED / "CC/example.warc.gz"
SHM_DIR = LOCAL_SHARED / "_tmp_quality"

URL_RE = re.compile(
    r"\bhttps?://[\w/#~:.?+=&%@!\-.:?\\-]+?(?=[.:?\-]*(?:[^\w/#~:.?+=&%@!\-.:?\-]|$))"
)
BAD_EXTENSIONS = (
    ".pdf", ".jpg", ".jpeg", ".png", ".gif", ".svg", ".webp", ".ico",
    ".mp3", ".mp4", ".avi", ".mov", ".zip", ".tar", ".gz", ".bz2",
    ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx", ".xml", ".json", ".css", ".js",
)
BAD_DOMAINS = (
    "web.archive.org", "archive.org", "archive.is", "archive.today", "archive.ph",
    "books.google.com", "youtube.com", "youtu.be", "twitter.com", "x.com",
    "facebook.com", "instagram.com", "tiktok.com", "doi.org", "dx.doi.org",
    "worldcat.org", "jstor.org", "ncbi.nlm.nih.gov", "pubmed.ncbi.nlm.nih.gov",
)
SOFT_ERROR_PHRASES = (
    "404 not found", "page not found", "access denied", "403 forbidden",
    "enable javascript", "verify you are human", "just a moment...",
    "robot or human", "service unavailable", "bad gateway",
)


def fetch_wiki_ref_urls(target_urls: int = 8000, max_per_domain: int = 6) -> list[str]:
    """Download one English Wikipedia multistream XML shard to /dev/shm and extract <ref> URLs."""
    SHM_DIR.mkdir(parents=True, exist_ok=True)
    cached_urls = LOCAL_SHARED / "wiki/subsampled_positive_urls.txt"
    if cached_urls.exists() and cached_urls.stat().st_size > 10_000:
        urls = [line.strip() for line in cached_urls.read_text(encoding="utf-8").splitlines() if line.strip()]
        print(f"[wiki] loaded {len(urls)} cached URLs from {cached_urls}", flush=True)
        return urls

    shard_url = None
    for base in [
        "https://dumps.wikimedia.org/enwiki/20260501/",
        "https://dumps.wikimedia.org/enwiki/latest/",
    ]:
        try:
            req = urllib.request.Request(base, headers={"User-Agent": "cs336-a4/1.0"})
            html = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", errors="ignore")
            matches = sorted(
                set(re.findall(r"enwiki-[^\"']+pages-articles-multistream1\.xml[^\"']*\.bz2", html))
            )
            if matches:
                shard_url = base + matches[0]
                break
        except Exception as e:
            print(f"[wiki] index {base} failed: {e}", flush=True)

    if not shard_url:
        raise RuntimeError("Could not find an enwiki multistream1 shard on dumps.wikimedia.org")

    # Clean up any leftover /dev/shm temp shard if present
    leftover = Path("/dev/shm/cs336_quality/enwiki_shard1.xml.bz2")
    leftover.unlink(missing_ok=True)

    print(f"[wiki] streaming & decompressing {shard_url} (multistream bz2)...", flush=True)
    req = urllib.request.Request(shard_url, headers={"User-Agent": "cs336-a4/1.0"})
    raw_urls: list[str] = []
    with urllib.request.urlopen(req, timeout=180) as resp, bz2.open(
        resp, "rt", encoding="utf-8", errors="ignore"
    ) as bz_stream:
        for line_idx, line in enumerate(bz_stream):
            if "&lt;ref" in line and "http" in line:
                raw_urls.extend(URL_RE.findall(line))
            if len(raw_urls) >= target_urls * 20:
                break
            if line_idx > 0 and line_idx % 500_000 == 0:
                print(f"  lines={line_idx:,} raw_urls={len(raw_urls):,}", flush=True)
    print(f"[wiki] extracted {len(raw_urls)} raw ref URLs", flush=True)

    rng = random.Random(42)
    rng.shuffle(raw_urls)
    seen: set[str] = set()
    domain_counts: Counter[str] = Counter()
    selected: list[str] = []

    for u in raw_urls:
        if u in seen or len(u) > 250:
            continue
        parsed = urlparse(u)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            continue
        path_lower = parsed.path.lower()
        if any(path_lower.endswith(ext) for ext in BAD_EXTENSIONS):
            continue
        host = parsed.netloc.lower().removeprefix("www.")
        if any(host == bd or host.endswith("." + bd) for bd in BAD_DOMAINS):
            continue
        if domain_counts[host] >= max_per_domain:
            continue
        seen.add(u)
        domain_counts[host] += 1
        selected.append(u)
        if len(selected) >= target_urls:
            break

    cached_urls.parent.mkdir(parents=True, exist_ok=True)
    cached_urls.write_text("\n".join(selected) + "\n", encoding="utf-8")
    print(f"[wiki] saved {len(selected)} diverse URLs ({len(domain_counts)} domains) to {cached_urls}", flush=True)
    return selected


def _scrape_one(url: str) -> str | None:
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (compatible; CS336ResearchBot/1.0)",
            "Accept": "text/html,application/xhtml+xml",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=5, context=ctx) as resp:
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "html" not in ctype and "text" not in ctype and ctype != "":
                return None
            raw = resp.read(512 * 1024)
    except Exception:
        return None
    if len(raw) < 500:
        return None
    try:
        text = extract_text_from_html_bytes(raw)
    except Exception:
        return None
    if not text:
        return None
    return text


def scrape_positive_docs(urls: list[str], target_docs: int = 2500) -> list[str]:
    cache_path = LOCAL_SHARED / "wiki/positive_docs.jsonl.gz"
    if cache_path.exists() and cache_path.stat().st_size > 100_000:
        docs = []
        with gzip.open(cache_path, "rt", encoding="utf-8") as f:
            for line in f:
                docs.append(json.loads(line)["text"])
        print(f"[wiki] loaded {len(docs)} cached positive docs from {cache_path}", flush=True)
        return docs

    print(f"[wiki] scraping up to {len(urls)} URLs to collect {target_docs} filtered positive docs...", flush=True)
    positives: list[str] = []
    attempted = 0
    fetched = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=64) as ex:
        for batch_start in range(0, len(urls), 500):
            if len(positives) >= target_docs:
                break
            batch = urls[batch_start : batch_start + 500]
            futures = [ex.submit(_scrape_one, u) for u in batch]
            for fut in concurrent.futures.as_completed(futures):
                attempted += 1
                text = fut.result()
                if not text:
                    continue
                fetched += 1
                cleaned_lower = text[:2000].lower()
                if len(text.split()) < 100 and any(p in cleaned_lower for p in SOFT_ERROR_PHRASES):
                    continue
                lang, lscore = identify_language(text)
                if lang != "en" or lscore < 0.7:
                    continue
                if not gopher_quality_filter(text):
                    continue
                nsfw_lbl, nsfw_sc = classify_nsfw(text)
                if nsfw_lbl == "nsfw" and nsfw_sc >= 0.8:
                    continue
                tox_lbl, tox_sc = classify_toxic_speech(text)
                if tox_lbl == "toxic" and tox_sc >= 0.8:
                    continue
                one_line = preprocess_for_fasttext(text)
                if len(one_line) < 300:
                    continue
                positives.append(one_line[:20000])
                if len(positives) >= target_docs:
                    break
            print(
                f"  attempted={attempted}/{len(urls)} fetched={fetched} kept_positives={len(positives)}",
                flush=True,
            )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(cache_path, "wt", encoding="utf-8") as f:
        for doc in positives:
            f.write(json.dumps({"text": doc}) + "\n")
    print(f"[wiki] saved {len(positives)} positive docs to {cache_path}", flush=True)
    return positives


def collect_negative_cc_docs(target_docs: int) -> list[str]:
    """Sample negative documents from example.warc.gz (mix of English & random CC pages)."""
    print(f"[cc] extracting {target_docs} negative docs from {WARC_PATH}...", flush=True)
    en_negatives: list[str] = []
    any_negatives: list[str] = []
    target_en = int(target_docs * 0.75)
    target_any = target_docs - target_en

    with open(WARC_PATH, "rb") as f:
        for record in ArchiveIterator(f, record_types=WarcRecordType.response):
            ctype = (record.http_headers.get("Content-Type") or "").lower() if record.http_headers else ""
            if ctype and "html" not in ctype and "text" not in ctype:
                continue
            raw = record.reader.read()
            if not raw:
                continue
            text = extract_text_from_html_bytes(raw)
            if not text:
                continue
            one_line = preprocess_for_fasttext(text)
            if len(one_line.split()) < 10:
                continue
            one_line = one_line[:20000]
            lang, lscore = identify_language(one_line)
            if lang == "en" and lscore >= 0.5 and len(en_negatives) < target_en:
                en_negatives.append(one_line)
            elif len(any_negatives) < target_any:
                any_negatives.append(one_line)
            if len(en_negatives) >= target_en and len(any_negatives) >= target_any:
                break

    negatives = en_negatives + any_negatives
    print(f"[cc] collected {len(negatives)} negative docs (en={len(en_negatives)}, other={len(any_negatives)})", flush=True)
    return negatives


def evaluate_model(model, val_lines: list[str], tag: str) -> dict[str, float]:
    tp = fp = tn = fn = 0
    for line in val_lines:
        gold, text = line.split(" ", 1)
        pred = model.predict(text, k=1)[0][0]
        if gold == "__label__wiki" and pred == "__label__wiki":
            tp += 1
        elif gold == "__label__cc" and pred == "__label__wiki":
            fp += 1
        elif gold == "__label__cc" and pred == "__label__cc":
            tn += 1
        else:
            fn += 1
    total = tp + fp + tn + fn
    acc = (tp + tn) / total if total else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    print(f"[{tag}] val n={total} acc={acc:.4f} prec={prec:.4f} rec={rec:.4f} f1={f1:.4f} (tp={tp} fp={fp} tn={tn} fn={fn})", flush=True)
    return {"n": total, "acc": acc, "prec": prec, "rec": rec, "f1": f1}


def main() -> None:
    SHM_DIR.mkdir(parents=True, exist_ok=True)
    urls = fetch_wiki_ref_urls(target_urls=8000, max_per_domain=6)
    positives = scrape_positive_docs(urls, target_docs=2500)
    if len(positives) < 500:
        raise RuntimeError(f"Too few positive docs scraped: {len(positives)}")
    negatives = collect_negative_cc_docs(target_docs=len(positives))

    labeled = [f"__label__wiki {d}" for d in positives] + [f"__label__cc {d}" for d in negatives]
    rng = random.Random(42)
    rng.shuffle(labeled)

    split_idx = int(len(labeled) * 0.9)
    train_lines = labeled[:split_idx]
    val_lines = labeled[split_idx:]

    train_path = SHM_DIR / "quality_train.txt"
    val_path = SHM_DIR / "quality_val.txt"
    train_path.write_text("\n".join(train_lines) + "\n", encoding="utf-8")
    val_path.write_text("\n".join(val_lines) + "\n", encoding="utf-8")

    print(f"[train] training fastText on {len(train_lines)} docs (val={len(val_lines)})...", flush=True)
    model = fasttext.train_supervised(
        input=str(train_path),
        lr=0.5,
        epoch=15,
        wordNgrams=2,
        dim=64,
        bucket=200_000,
        minCount=2,
        loss="softmax",
    )

    full_metrics = evaluate_model(model, val_lines, "full .bin")

    bin_out = LOCAL_SHARED / "classifiers/quality_classifier.bin"
    bin_out.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(bin_out))
    print(f"[save] full model -> {bin_out} ({bin_out.stat().st_size / 1e6:.2f} MB)", flush=True)

    # Save compact quantized .ftz model inside cs336_data/models/
    model.quantize(input=str(train_path), retrain=True, qnorm=True, cutoff=100_000)
    ftz_metrics = evaluate_model(model, val_lines, "quantized .ftz")
    ftz_out = REPO_ROOT / "cs336_data/models/quality_classifier.ftz"
    ftz_out.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(ftz_out))
    print(f"[save] quantized model -> {ftz_out} ({ftz_out.stat().st_size / 1e6:.2f} MB)", flush=True)

    # Sanity check against unit test fixtures
    low_cc = preprocess_for_fasttext((REPO_ROOT / "tests/fixtures/low_quality_cc.txt").read_text(encoding="utf-8"))
    high_wiki = preprocess_for_fasttext((REPO_ROOT / "tests/fixtures/high_quality_wiki_reference.txt").read_text(encoding="utf-8"))
    low_pred = model.predict(low_cc, k=1)
    high_pred = model.predict(high_wiki, k=1)
    print(f"[fixture] low_quality_cc.txt -> {low_pred[0][0]} ({float(low_pred[1][0]):.4f})", flush=True)
    print(f"[fixture] high_quality_wiki_reference.txt -> {high_pred[0][0]} ({float(high_pred[1][0]):.4f})", flush=True)

    summary = {
        "num_positives": len(positives),
        "num_negatives": len(negatives),
        "train_size": len(train_lines),
        "val_size": len(val_lines),
        "full_metrics": full_metrics,
        "ftz_metrics": ftz_metrics,
        "low_cc_fixture": {"label": low_pred[0][0], "score": float(low_pred[1][0])},
        "high_wiki_fixture": {"label": high_pred[0][0], "score": float(high_pred[1][0])},
    }
    (LOCAL_SHARED / "classifiers/quality_classifier_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    train_path.unlink(missing_ok=True)
    val_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
