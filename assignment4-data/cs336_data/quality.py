from __future__ import annotations

import functools
import os
from pathlib import Path

import fasttext

fasttext.FastText.eprint = lambda x: None

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_QUALITY_MODEL_PATHS = (
    _REPO_ROOT / "cs336_data/models/quality_classifier.ftz",
    _REPO_ROOT / "cs336_data/models/quality_classifier.bin",
    _REPO_ROOT / "local-shared-data/classifiers/quality_classifier.ftz",
    _REPO_ROOT / "local-shared-data/classifiers/quality_classifier.bin",
    Path("/shared-data/classifiers/quality_classifier.ftz"),
    Path("/shared-data/classifiers/quality_classifier.bin"),
)


def gopher_quality_filter(text: str) -> bool:
    """Apply the assignment's subset of Gopher (Rae et al., 2021) heuristic quality filters.

    Rejects documents that:
      - Contain fewer than 50 or more than 100,000 words.
      - Have a mean word length outside [3, 10] characters.
      - Have more than 30% of lines ending with an ellipsis ("...").
      - Have fewer than 80% of words containing at least one alphabetic character.
    """
    if not text:
        return False

    lines = text.splitlines()
    if not lines:
        return False
    ellipsis_lines = sum(1 for line in lines if line.rstrip().endswith("..."))
    if ellipsis_lines / len(lines) > 0.3:
        return False

    words = text.split()
    num_words = len(words)
    if num_words < 50 or num_words > 100_000:
        return False

    total_chars = 0
    alpha_words = 0
    for word in words:
        total_chars += len(word)
        if any(ch.isalpha() for ch in word):
            alpha_words += 1

    mean_word_len = total_chars / num_words
    if mean_word_len < 3.0 or mean_word_len > 10.0:
        return False

    if alpha_words / num_words < 0.8:
        return False

    return True


def _resolve_quality_model_path(model_path: str | None = None) -> Path:
    if model_path:
        p = Path(model_path)
        if p.exists():
            return p
        raise FileNotFoundError(f"Quality classifier not found at {p}")
    env_path = os.environ.get("CS336_QUALITY_MODEL")
    if env_path and Path(env_path).exists():
        return Path(env_path)
    for candidate in _DEFAULT_QUALITY_MODEL_PATHS:
        if candidate.exists():
            return candidate
    searched = ", ".join(str(p) for p in _DEFAULT_QUALITY_MODEL_PATHS)
    raise FileNotFoundError(f"Trained quality classifier not found. Searched: {searched}")


@functools.lru_cache(maxsize=4)
def _load_quality_model(model_path: str | None = None):
    return fasttext.load_model(str(_resolve_quality_model_path(model_path)))


def preprocess_for_fasttext(text: str) -> str:
    """Normalize whitespace/newlines into a single line suitable for fastText."""
    return " ".join(text.split())


def classify_quality(text: str, model_path: str | None = None) -> tuple[str, float]:
    """Classify a document as high-quality ('wiki') or low-quality ('cc') with confidence score."""
    cleaned = preprocess_for_fasttext(text)
    if not cleaned:
        return ("cc", 1.0)
    model = _load_quality_model(model_path)
    labels, scores = model.predict(cleaned, k=1)
    label = labels[0].removeprefix("__label__").lower()
    score = float(min(max(float(scores[0]), 0.0), 1.0))
    return (label, score)


def quality_score_wiki(text: str, model_path: str | None = None) -> float:
    """Return P(wiki | text) in [0, 1] from the trained quality classifier."""
    cleaned = preprocess_for_fasttext(text)
    if not cleaned:
        return 0.0
    model = _load_quality_model(model_path)
    labels, scores = model.predict(cleaned, k=2)
    for lbl, sc in zip(labels, scores):
        if lbl.removeprefix("__label__").lower() == "wiki":
            return float(min(max(float(sc), 0.0), 1.0))
    return 0.0
