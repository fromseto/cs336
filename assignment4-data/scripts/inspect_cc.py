"""Collect reproducible inspection samples from example.warc.gz and example.warc.wet.gz for writeup.md."""

from __future__ import annotations

import json
import random
from pathlib import Path

from fastwarc.warc import ArchiveIterator, WarcRecordType

from cs336_data.extract import extract_text_from_html_bytes
from cs336_data.langid import identify_language
from cs336_data.pii import mask_emails, mask_ips, mask_phone_numbers
from cs336_data.quality import gopher_quality_filter
from cs336_data.toxicity import classify_nsfw, classify_toxic_speech

REPO_ROOT = Path(__file__).resolve().parent.parent
LOCAL_SHARED = REPO_ROOT / "local-shared-data"
WARC_PATH = LOCAL_SHARED / "CC/example.warc.gz"
WET_PATH = LOCAL_SHARED / "CC/example.warc.wet.gz"
OUT_PATH = LOCAL_SHARED / "cc_inspection_results.json"


def main() -> None:
    results: dict = {}

    # 1. First WARC response record (Problem 2.1a) & first 26 WET conversion records (Problem 2.1b, 2.1d)
    with open(WARC_PATH, "rb") as f:
        for rec in ArchiveIterator(f, record_types=WarcRecordType.response):
            url = rec.headers.get("WARC-Target-URI")
            raw = rec.reader.read()
            html_preview = raw[:4000].decode("utf-8", errors="replace")
            extracted = extract_text_from_html_bytes(raw) or ""
            results["first_warc"] = {
                "url": url,
                "warc_date": rec.headers.get("WARC-Date"),
                "content_type": rec.http_headers.get("Content-Type") if rec.http_headers else None,
                "raw_bytes": len(raw),
                "html_preview": html_preview,
                "resiliparse_extracted": extracted[:4000],
                "resiliparse_len": len(extracted),
            }
            break

    wet_records = []
    with open(WET_PATH, "rb") as f:
        for rec in ArchiveIterator(f, record_types=WarcRecordType.conversion):
            url = rec.headers.get("WARC-Target-URI")
            text = rec.reader.read().decode("utf-8", errors="replace")
            wet_records.append(
                {
                    "idx": len(wet_records),
                    "url": url,
                    "length": len(text),
                    "preview": text[:1500] if len(wet_records) == 0 else text[:500],
                    "full_first": text[:4000] if len(wet_records) == 0 else None,
                }
            )
            if len(wet_records) >= 26:
                break
    results["wet_first_26"] = wet_records

    # 2. Match first 5 WARC responses with corresponding WET conversion records by URL (Problem 2.2b)
    wet_by_url: dict[str, str] = {}
    with open(WET_PATH, "rb") as f:
        for idx, rec in enumerate(ArchiveIterator(f, record_types=WarcRecordType.conversion)):
            u = rec.headers.get("WARC-Target-URI")
            if u:
                wet_by_url[u] = rec.reader.read().decode("utf-8", errors="replace")
            if idx >= 500:
                break

    warc_docs: list[dict] = []
    extract_comparisons: list[dict] = []
    with open(WARC_PATH, "rb") as f:
        for rec in ArchiveIterator(f, record_types=WarcRecordType.response):
            url = rec.headers.get("WARC-Target-URI") or ""
            ctype = (rec.http_headers.get("Content-Type") or "").lower() if rec.http_headers else ""
            if ctype and "html" not in ctype and "text" not in ctype:
                continue
            raw = rec.reader.read()
            text = extract_text_from_html_bytes(raw) or ""
            if not text.strip():
                continue
            warc_docs.append({"url": url, "text": text})
            if url in wet_by_url and len(extract_comparisons) < 5:
                wet_t = wet_by_url[url]
                extract_comparisons.append(
                    {
                        "url": url,
                        "resiliparse_len": len(text),
                        "wet_len": len(wet_t),
                        "resiliparse_preview": text[:1000],
                        "wet_preview": wet_t[:1000],
                    }
                )
            if len(warc_docs) >= 2000:
                break

    results["extract_comparisons"] = extract_comparisons
    results["num_warc_docs_scanned"] = len(warc_docs)

    # 3. Language ID stats across 2000 docs + 20 random examples (Problem 2.3c)
    rng = random.Random(336)
    en_count = 0
    en_70_count = 0
    for d in warc_docs:
        lbl, sc = identify_language(d["text"])
        if lbl == "en":
            en_count += 1
            if sc >= 0.7:
                en_70_count += 1
    results["langid_overall"] = {
        "total": len(warc_docs),
        "en_any": en_count,
        "en_ge_07": en_70_count,
    }
    lang_samples = []
    for d in rng.sample(warc_docs, 20):
        lbl, sc = identify_language(d["text"])
        lang_samples.append(
            {
                "url": d["url"],
                "pred_lang": lbl,
                "score": round(sc, 4),
                "excerpt": " ".join(d["text"].split())[:350],
            }
        )
    results["langid_20"] = lang_samples

    # 4. PII masking: 20 random docs where at least one replacement occurred (Problem 2.4e)
    pii_hits = []
    for d in warc_docs:
        t0 = d["text"]
        t1, n_email = mask_emails(t0)
        t2, n_phone = mask_phone_numbers(t1)
        t3, n_ip = mask_ips(t2)
        if n_email + n_phone + n_ip > 0:
            # Find snippets around placeholders in t3 and corresponding original snippets
            snippets = []
            for ph in ("|||EMAIL_ADDRESS|||", "|||PHONE_NUMBER|||", "|||IP_ADDRESS|||"):
                pos = t3.find(ph)
                if pos != -1:
                    snippets.append(t3[max(0, pos - 60) : pos + len(ph) + 60].replace("\n", " "))
            # Also find original matched substrings
            from cs336_data.pii import _EMAIL_RE, _IPV4_RE, _PHONE_RE
            orig_matches = {
                "emails": _EMAIL_RE.findall(t0)[:5],
                "phones": _PHONE_RE.findall(t0)[:5],
                "ips": _IPV4_RE.findall(t0)[:5],
            }
            pii_hits.append(
                {
                    "url": d["url"],
                    "n_email": n_email,
                    "n_phone": n_phone,
                    "n_ip": n_ip,
                    "orig_matches": orig_matches,
                    "masked_snippets": snippets[:3],
                    "text_excerpt": t0[:600].replace("\n", " "),
                }
            )
    results["pii_total_docs_with_hits"] = len(pii_hits)
    results["pii_20"] = rng.sample(pii_hits, min(20, len(pii_hits)))

    # 5. Harmful content: stats across 2000 docs + 20 random examples (Problem 2.5d)
    nsfw_count = 0
    toxic_count = 0
    both_or_either = 0
    for d in warc_docs:
        nl, ns = classify_nsfw(d["text"])
        tl, ts = classify_toxic_speech(d["text"])
        if nl == "nsfw":
            nsfw_count += 1
        if tl == "toxic":
            toxic_count += 1
        if nl == "nsfw" or tl == "toxic":
            both_or_either += 1
    results["harmful_overall"] = {
        "total": len(warc_docs),
        "nsfw_any": nsfw_count,
        "toxic_any": toxic_count,
        "either": both_or_either,
    }
    harm_samples = []
    for d in rng.sample(warc_docs, 20):
        nl, ns = classify_nsfw(d["text"])
        tl, ts = classify_toxic_speech(d["text"])
        harm_samples.append(
            {
                "url": d["url"],
                "nsfw_label": nl,
                "nsfw_score": round(ns, 4),
                "toxic_label": tl,
                "toxic_score": round(ts, 4),
                "excerpt": " ".join(d["text"].split())[:350],
            }
        )
    results["harmful_20"] = harm_samples

    # 6. Gopher quality filter: stats + 20 random examples (Problem 2.6b)
    gopher_pass = sum(1 for d in warc_docs if gopher_quality_filter(d["text"]))
    results["gopher_overall"] = {"total": len(warc_docs), "passed": gopher_pass}
    gopher_samples = []
    for d in rng.sample(warc_docs, 20):
        words = d["text"].split()
        lines = d["text"].splitlines() or [""]
        mean_wl = sum(len(w) for w in words) / len(words) if words else 0.0
        alpha_r = sum(1 for w in words if any(c.isalpha() for c in w)) / len(words) if words else 0.0
        ell_r = sum(1 for ln in lines if ln.rstrip().endswith("...")) / len(lines)
        gopher_samples.append(
            {
                "url": d["url"],
                "passes": gopher_quality_filter(d["text"]),
                "num_words": len(words),
                "mean_word_len": round(mean_wl, 2),
                "alpha_ratio": round(alpha_r, 3),
                "ellipsis_ratio": round(ell_r, 3),
                "excerpt": " ".join(words[:60]),
            }
        )
    results["gopher_20"] = gopher_samples

    OUT_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote inspection results to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
