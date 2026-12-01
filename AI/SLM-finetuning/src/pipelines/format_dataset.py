import argparse
from pathlib import Path
import random

from src.core.io_utils import normalize_question, read_jsonl, write_jsonl
from src.prompts import PERSONAS, format_qwen_chat

RAW_DIR = Path("data/raw_qa")
CURATED_DIR = Path("data/curated_qa")
OUT_DIR = Path("data/final")
SEED = 42
SYSTEM_PROMPT = PERSONAS.slm_assistant


def deduplicate_records(records: list[dict]) -> list[dict]:
    """Deterministically remove duplicate questions using normalized alphanumeric keys."""
    seen: set[str] = set()
    unique: list[dict] = []
    for rec in records:
        q = str(rec.get("question") or rec.get("instruction") or rec.get("prompt") or "").strip()
        a = str(rec.get("answer") or rec.get("output") or rec.get("response") or "").strip()
        norm_q = normalize_question(q)
        if not q or not a or not norm_q or norm_q in seen:
            continue
        seen.add(norm_q)
        unique.append(rec)
    return unique


def to_messages(row: dict) -> dict:
    q = str(row.get("question") or row.get("instruction") or row.get("prompt") or "").strip()
    a = str(row.get("answer") or row.get("output") or row.get("response") or "").strip()
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": q},
            {"role": "assistant", "content": a},
        ],
        "text": format_qwen_chat(q, a, system_prompt=SYSTEM_PROMPT, enable_thinking=False),
    }


def main(group: str = "ogmp") -> None:
    raw_path = RAW_DIR / f"{group}_raw_qa.jsonl"
    curated_path = CURATED_DIR / f"{group}_curated_qa.jsonl"

    raw_records = read_jsonl(raw_path)
    if not raw_records:
        raise FileNotFoundError(f"No raw QA records found at {raw_path}")

    unique_records = deduplicate_records(raw_records)
    write_jsonl(curated_path, unique_records)
    print(f"[{group}] Deduplicated: {len(raw_records)} -> {len(unique_records)} -> {curated_path}")

    rows = [to_messages(rec) for rec in unique_records]
    random.Random(SEED).shuffle(rows)

    n = len(rows)
    n_train = int(n * 0.8)
    n_val = int(n * 0.1)

    splits = {
        "train": rows[:n_train],
        "val": rows[n_train : n_train + n_val],
        "test": rows[n_train + n_val :],
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, items in splits.items():
        out_path = OUT_DIR / f"{name}.jsonl"
        write_jsonl(out_path, items)
        print(f"Wrote {len(items)} rows -> {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Deduplicate OGMP QA pairs and format 80/10/10 splits.")
    parser.add_argument("--group", type=str, default="ogmp")
    args = parser.parse_args()
    main(group=args.group)
