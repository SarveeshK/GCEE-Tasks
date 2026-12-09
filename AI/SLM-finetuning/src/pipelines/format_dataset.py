import argparse
from pathlib import Path
import random

from src.core.io_utils import normalize_question, read_jsonl, write_jsonl
from src.prompts import PERSONAS, format_qwen_chat

RAW_DIR = Path("data/raw_qa")
CURATED_DIR = Path("data/curated_qa")
OUT_DIR = Path("data/final")
SEED = 42


def deduplicate_records(records: list[dict]) -> list[dict]:
    seen, unique = set(), []
    for rec in records:
        q = str(rec.get("question") or rec.get("instruction") or rec.get("prompt") or "").strip()
        a = str(rec.get("answer") or rec.get("output") or rec.get("response") or "").strip()
        norm = normalize_question(q)
        if q and a and norm and norm not in seen:
            seen.add(norm)
            unique.append(rec)
    return unique


def to_messages(row: dict) -> dict:
    q = str(row.get("question") or row.get("instruction") or row.get("prompt") or "").strip()
    a = str(row.get("answer") or row.get("output") or row.get("response") or "").strip()
    sys_prompt = PERSONAS.slm_assistant
    return {
        "messages": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": q}, {"role": "assistant", "content": a}],
        "text": format_qwen_chat(q, a, system_prompt=sys_prompt, enable_thinking=False),
    }


def main(group: str = "ogmp") -> None:
    raw_path, curated_path = RAW_DIR / f"{group}_raw_qa.jsonl", CURATED_DIR / f"{group}_curated_qa.jsonl"
    raw = read_jsonl(raw_path)
    if not raw:
        raise FileNotFoundError(f"No raw QA records found at {raw_path}")

    unique = deduplicate_records(raw)
    write_jsonl(curated_path, unique)
    print(f"[{group}] Deduplicated: {len(raw)} -> {len(unique)} -> {curated_path}")

    rows = [to_messages(rec) for rec in unique]
    random.Random(SEED).shuffle(rows)
    n_train, n_val = int(len(rows) * 0.8), int(len(rows) * 0.1)
    splits = {"train": rows[:n_train], "val": rows[n_train : n_train + n_val], "test": rows[n_train + n_val :]}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, items in splits.items():
        write_jsonl(OUT_DIR / f"{name}.jsonl", items)
        print(f"Wrote {len(items)} rows -> {OUT_DIR / f'{name}.jsonl'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Deduplicate QA pairs and build 80/10/10 splits.")
    parser.add_argument("--group", type=str, default="ogmp")
    main(group=parser.parse_args().group)
