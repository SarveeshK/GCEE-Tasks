import json
import random
from pathlib import Path

CURATED_DIR = Path("data/curated_qa")
OUT_DIR = Path("data/final")
SEED = 42

SYSTEM_PROMPT = (
    "You are a knowledgeable assistant specializing in sustainable energy, "
    "green computing, and carbon-aware AI systems. Answer clearly and accurately."
)


def to_messages(row: dict) -> dict:
    q = row.get("question") or row.get("instruction") or row.get("prompt", "")
    a = row.get("answer") or row.get("output") or row.get("response", "")
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": q.strip()},
            {"role": "assistant", "content": a.strip()},
        ]
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted(CURATED_DIR.glob("*_curated_qa.jsonl")):
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(to_messages(json.loads(line)))

    random.Random(SEED).shuffle(rows)
    n = len(rows)
    n_train = int(n * 0.8)
    n_val = int(n * 0.1)

    splits = {
        "train": rows[:n_train],
        "val": rows[n_train : n_train + n_val],
        "test": rows[n_train + n_val :],
    }

    for name, items in splits.items():
        out_path = OUT_DIR / f"{name}.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"Wrote {len(items)} rows -> {out_path}")


if __name__ == "__main__":
    main()
