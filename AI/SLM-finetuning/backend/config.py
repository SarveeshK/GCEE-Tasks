"""Configuration paths, stage file locations, and file-loading utilities for the backend."""

import json
import os
from pathlib import Path
from typing import Any

from src.prompts import PERSONAS

os.environ.setdefault("HF_HOME", r"S:\hf_cache")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
BASE_MODEL_ID = "Qwen/Qwen3-0.6B"
DEFAULT_FINETUNED_REL = "models/qwen3-0.6b-finetuned"
DEFAULT_ADAPTER_REL = "models/qwen3-0.6b-lora"

STAGE_FILES: dict[str, Path] = {
    "chunks": DATA_DIR / "chunks" / "ogmp_chunks.jsonl",
    "raw_qa": DATA_DIR / "raw_qa" / "ogmp_raw_qa.jsonl",
    "curated_qa": DATA_DIR / "curated_qa" / "ogmp_curated_qa.jsonl",
    "train": DATA_DIR / "final" / "train.jsonl",
    "val": DATA_DIR / "final" / "val.jsonl",
    "test": DATA_DIR / "final" / "test.jsonl",
}

EVAL_SEARCH_DIRS = [
    DATA_DIR / "eval",
    PROJECT_ROOT,
    DATA_DIR / "final",
    PROJECT_ROOT / "colab",
]


def resolve_project_path(env_var: str, default_rel: str) -> Path:
    """Resolve an env-configured path relative to PROJECT_ROOT."""
    raw = os.getenv(env_var, default_rel).strip() or default_rel
    path = Path(raw)
    return path if path.is_absolute() else (PROJECT_ROOT / path)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file into a list of dicts, returning [] if missing."""
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_json_or_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read either a JSON array file or a JSONL file into a list of dicts."""
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        data = json.loads(text)
        return data if isinstance(data, list) else []
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def find_eval_file(filename: str) -> Path | None:
    """Locate an evaluation artifact across known search directories."""
    for directory in EVAL_SEARCH_DIRS:
        candidate = directory / filename
        if candidate.exists():
            return candidate
    return None


def active_system_prompt() -> str:
    """Return the system prompt embedded in training data, or the default persona."""
    for row in load_jsonl(STAGE_FILES["train"])[:1]:
        msgs = row.get("messages", [])
        sys_msg = next((m.get("content", "") for m in msgs if m.get("role") == "system"), "")
        if sys_msg.strip():
            return sys_msg.strip()
    return PERSONAS.slm_assistant
