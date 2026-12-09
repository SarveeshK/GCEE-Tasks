import os
from pathlib import Path
from threading import Lock
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
EMBEDDING_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"

_MODEL_LOCK = Lock()
_EMBEDDER: Any = None
_EMBEDDER_FAILED = False


def _resolve_cache_dir() -> Path:
    raw = os.getenv("HF_HOME", "").strip()
    if raw:
        candidate = Path(raw)
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            return candidate
        except OSError:
            pass
    fallback = PROJECT_ROOT / ".hf_cache"
    fallback.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(fallback)
    return fallback


def get_embedder() -> Any | None:
    """Lazy-load and cache SentenceTransformer on CPU/GPU; returns None if unavailable."""
    global _EMBEDDER, _EMBEDDER_FAILED
    if _EMBEDDER is not None:
        return _EMBEDDER
    if _EMBEDDER_FAILED:
        return None

    with _MODEL_LOCK:
        if _EMBEDDER is not None:
            return _EMBEDDER
        if _EMBEDDER_FAILED:
            return None
        try:
            from sentence_transformers import SentenceTransformer

            cache_dir = _resolve_cache_dir()
            try:
                _EMBEDDER = SentenceTransformer(
                    EMBEDDING_MODEL_ID,
                    cache_folder=str(cache_dir),
                    local_files_only=True,
                )
            except Exception:
                _EMBEDDER = SentenceTransformer(
                    EMBEDDING_MODEL_ID,
                    cache_folder=str(cache_dir),
                )
            return _EMBEDDER
        except Exception:
            _EMBEDDER_FAILED = True
            return None


def score_semantic_pairs(
    refs: list[str], preds: list[str]
) -> list[tuple[float, float]] | None:
    """Compute (cosine_similarity, relevance_1_to_5) for paired ground-truth and predicted answers."""
    if not refs or len(refs) != len(preds):
        return [] if not refs else None
    embedder = get_embedder()
    if embedder is None:
        return None

    clean_refs = [r.strip() or " " for r in refs]
    clean_preds = [p.strip() or " " for p in preds]
    ref_vecs = embedder.encode(clean_refs, normalize_embeddings=True, show_progress_bar=False)
    pred_vecs = embedder.encode(clean_preds, normalize_embeddings=True, show_progress_bar=False)

    results: list[tuple[float, float]] = []
    for rv, pv in zip(ref_vecs, pred_vecs):
        sim = max(0.0, min(1.0, float((rv * pv).sum())))
        rel = 1.0 + 4.0 * sim
        results.append((round(sim, 4), round(rel, 2)))
    return results


def score_single_semantic(ref: str, pred: str) -> tuple[float, float] | None:
    """Return (cosine_similarity, relevance_1_to_5) for a single (ground_truth, prediction) pair."""
    scored = score_semantic_pairs([ref], [pred])
    return scored[0] if scored else None
