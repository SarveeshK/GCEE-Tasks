import os
from pathlib import Path

from src.core.io_utils import read_jsonl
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

EVAL_SEARCH_DIRS = [DATA_DIR / "eval", DATA_DIR / "final", PROJECT_ROOT]


def resolve_project_path(env_var: str, default_rel: str) -> Path:
    raw = os.getenv(env_var, default_rel).strip() or default_rel
    p = Path(raw)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def find_eval_file(filename: str) -> Path | None:
    return next((d / filename for d in EVAL_SEARCH_DIRS if (d / filename).exists()), None)


def active_system_prompt() -> str:
    for row in read_jsonl(STAGE_FILES["train"])[:1]:
        sys_msg = next((m.get("content", "") for m in row.get("messages", []) if m.get("role") == "system"), "")
        if sys_msg.strip():
            return sys_msg.strip()
    return PERSONAS.slm_assistant
