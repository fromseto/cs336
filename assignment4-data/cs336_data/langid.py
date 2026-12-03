from __future__ import annotations

import functools
import os
from pathlib import Path

import fasttext

fasttext.FastText.eprint = lambda x: None

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_MODEL_CANDIDATES = (
    Path("/shared-data/classifiers/lid.176.bin"),
    _REPO_ROOT / "local-shared-data/classifiers/lid.176.bin",
    Path("local-shared-data/classifiers/lid.176.bin"),
)

_LANG_REMAP = {
    "zh-cn": "zh",
    "zh-tw": "zh",
    "cmn": "zh",
}


def resolve_asset_path(rel_path: str, fallback_candidates: tuple[Path, ...] = ()) -> Path:
    """Locate a shared data asset across CS336_DATA_DIR, /shared-data, and local-shared-data."""
    env_root = os.environ.get("CS336_DATA_DIR")
    candidates: list[Path] = []
    if env_root:
        candidates.append(Path(env_root) / rel_path)
    candidates.append(Path("/shared-data") / rel_path)
    candidates.append(_REPO_ROOT / "local-shared-data" / rel_path)
    candidates.append(Path("local-shared-data") / rel_path)
    candidates.extend(fallback_candidates)
    for path in candidates:
        if path.exists():
            return path
    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"Could not find asset '{rel_path}'. Searched: {searched}")


@functools.lru_cache(maxsize=4)
def _load_lid_model(model_path: str | None = None):
    path = Path(model_path) if model_path else resolve_asset_path("classifiers/lid.176.bin", _DEFAULT_MODEL_CANDIDATES)
    return fasttext.load_model(str(path))


def identify_language(text: str, model_path: str | None = None) -> tuple[str, float]:
    """Identify the primary language of a Unicode string using fastText lid.176.bin."""
    cleaned = text.replace("\n", " ").replace("\r", " ").strip()
    if not cleaned:
        return ("unknown", 0.0)
    model = _load_lid_model(model_path)
    labels, scores = model.predict(cleaned, k=1)
    raw_label = labels[0].removeprefix("__label__").lower()
    label = _LANG_REMAP.get(raw_label, raw_label)
    score = float(min(max(float(scores[0]), 0.0), 1.0))
    return (label, score)
