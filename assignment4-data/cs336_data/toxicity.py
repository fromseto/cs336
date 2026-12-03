from __future__ import annotations

import functools
from pathlib import Path

import fasttext

from cs336_data.langid import resolve_asset_path

fasttext.FastText.eprint = lambda x: None

_NSFW_REL_PATH = "classifiers/dolma_fasttext_nsfw_jigsaw_model.bin"
_TOXIC_REL_PATH = "classifiers/dolma_fasttext_hatespeech_jigsaw_model.bin"

_NSFW_LABEL_MAP = {
    "nsfw": "nsfw",
    "obscene": "nsfw",
    "non-nsfw": "non-nsfw",
    "non_nsfw": "non-nsfw",
    "not-nsfw": "non-nsfw",
    "clean": "non-nsfw",
}

_TOXIC_LABEL_MAP = {
    "toxic": "toxic",
    "hate": "toxic",
    "hatespeech": "toxic",
    "non-toxic": "non-toxic",
    "non_toxic": "non-toxic",
    "not-toxic": "non-toxic",
    "clean": "non-toxic",
}


@functools.lru_cache(maxsize=4)
def _load_fasttext_classifier(rel_path: str, model_path: str | None = None):
    path = Path(model_path) if model_path else resolve_asset_path(rel_path)
    return fasttext.load_model(str(path))


def _predict_binary(text: str, rel_path: str, label_map: dict[str, str], default_label: str, model_path: str | None = None) -> tuple[str, float]:
    cleaned = text.replace("\n", " ").replace("\r", " ").strip()
    if not cleaned:
        return (default_label, 1.0)
    model = _load_fasttext_classifier(rel_path, model_path)
    labels, scores = model.predict(cleaned, k=1)
    raw = labels[0].removeprefix("__label__").lower()
    label = label_map.get(raw, raw)
    score = float(min(max(float(scores[0]), 0.0), 1.0))
    return (label, score)


def classify_nsfw(text: str, model_path: str | None = None) -> tuple[str, float]:
    """Classify whether text is NSFW using the Dolma Jigsaw fastText model."""
    return _predict_binary(text, _NSFW_REL_PATH, _NSFW_LABEL_MAP, "non-nsfw", model_path=model_path)


def classify_toxic_speech(text: str, model_path: str | None = None) -> tuple[str, float]:
    """Classify whether text contains toxic/hate speech using the Dolma Jigsaw fastText model."""
    return _predict_binary(text, _TOXIC_REL_PATH, _TOXIC_LABEL_MAP, "non-toxic", model_path=model_path)
