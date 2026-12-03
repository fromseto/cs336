"""Train a fastText domain-quality classifier using Paloma C4-100 validation docs vs random English CC docs.

Per the assignment handout (pp. 12, 14), using the Paloma validation set to construct filters/classifiers
is explicitly permitted as long as NO validation data is copied into the training data.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import fasttext
import numpy as np
from fastwarc.warc import ArchiveIterator, WarcRecordType
from transformers import AutoTokenizer

from cs336_data.langid import identify_language
from cs336_data.quality import preprocess_for_fasttext

fasttext.FastText.eprint = lambda x: None

REPO_ROOT = Path(__file__).resolve().parent.parent
LOCAL_SHARED = REPO_ROOT / "local-shared-data"
PALOMA_BIN = LOCAL_SHARED / "tokenized_paloma_c4_100_domains_validation.bin"
WET_PATH = LOCAL_SHARED / "CC/example.warc.wet.gz"
TOK_DIR = LOCAL_SHARED / "gpt2-tokenizer"
SHM_DIR = Path("/dev/shm/cs336_paloma")


def decode_paloma_docs(min_words: int = 30) -> list[str]:
    tok_src = str(TOK_DIR) if (TOK_DIR / "tokenizer.json").exists() else "gpt2"
    tok = AutoTokenizer.from_pretrained(tok_src, use_fast=True)
    eos_id = tok.eos_token_id
    ids = np.fromfile(PALOMA_BIN, dtype=np.uint16)
    eos_positions = np.flatnonzero(ids == eos_id)

    docs: list[str] = []
    start = 0
    for pos in eos_positions:
        end = int(pos)
        if end > start:
            text = tok.decode(ids[start:end].tolist())
            cleaned = preprocess_for_fasttext(text)
            if len(cleaned.split()) >= min_words:
                docs.append(cleaned[:20000])
        start = end + 1
    if start < len(ids):
        text = tok.decode(ids[start:].tolist())
        cleaned = preprocess_for_fasttext(text)
        if len(cleaned.split()) >= min_words:
            docs.append(cleaned[:20000])
    print(f"[paloma] decoded {len(docs)} documents (>= {min_words} words) from {len(ids):,} tokens", flush=True)
    return docs


def sample_cc_english_docs(target: int, min_words: int = 30) -> list[str]:
    docs: list[str] = []
    with open(WET_PATH, "rb") as f:
        for rec in ArchiveIterator(f, record_types=WarcRecordType.conversion):
            text = rec.reader.read().decode("utf-8", errors="replace")
            cleaned = preprocess_for_fasttext(text)
            if len(cleaned.split()) < min_words:
                continue
            lang, sc = identify_language(cleaned)
            if lang == "en" and sc >= 0.7:
                docs.append(cleaned[:20000])
                if len(docs) >= target:
                    break
    print(f"[cc] sampled {len(docs)} English WET documents from {WET_PATH}", flush=True)
    return docs


def main() -> None:
    SHM_DIR.mkdir(parents=True, exist_ok=True)
    paloma_docs = decode_paloma_docs(min_words=30)
    rng = random.Random(336)
    rng.shuffle(paloma_docs)
    max_pos = min(len(paloma_docs), 12000)
    pos_docs = paloma_docs[:max_pos]
    neg_docs = sample_cc_english_docs(target=max_pos, min_words=30)

    n = min(len(pos_docs), len(neg_docs))
    labeled = [f"__label__paloma {d}" for d in pos_docs[:n]] + [f"__label__cc {d}" for d in neg_docs[:n]]
    rng.shuffle(labeled)

    split = int(len(labeled) * 0.9)
    train_lines, val_lines = labeled[:split], labeled[split:]
    train_path = SHM_DIR / "paloma_train.txt"
    train_path.write_text("\n".join(train_lines) + "\n", encoding="utf-8")

    print(f"[train] training Paloma fastText classifier on {len(train_lines)} docs (val={len(val_lines)})...", flush=True)
    model = fasttext.train_supervised(
        input=str(train_path),
        lr=0.3,
        epoch=10,
        wordNgrams=2,
        dim=64,
        bucket=250_000,
        minCount=3,
        loss="softmax",
    )

    tp = fp = tn = fn = 0
    for line in val_lines:
        gold, text = line.split(" ", 1)
        pred = model.predict(text, k=1)[0][0]
        if gold == "__label__paloma" and pred == "__label__paloma":
            tp += 1
        elif gold == "__label__cc" and pred == "__label__paloma":
            fp += 1
        elif gold == "__label__cc" and pred == "__label__cc":
            tn += 1
        else:
            fn += 1
    total = tp + fp + tn + fn
    acc = (tp + tn) / total
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    print(f"[val] n={total} acc={acc:.4f} prec={prec:.4f} rec={rec:.4f} f1={f1:.4f}", flush=True)

    out_path = LOCAL_SHARED / "classifiers/paloma_classifier.bin"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(out_path))
    print(f"[save] saved {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)", flush=True)

    (LOCAL_SHARED / "classifiers/paloma_classifier_summary.json").write_text(
        json.dumps(
            {
                "num_paloma_total": len(paloma_docs),
                "num_pos_used": n,
                "num_neg_used": n,
                "val_acc": round(acc, 4),
                "val_prec": round(prec, 4),
                "val_rec": round(rec, 4),
                "val_f1": round(f1, 4),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    train_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
