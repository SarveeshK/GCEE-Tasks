import argparse
import asyncio
from collections import defaultdict
import json
from pathlib import Path
import random
from typing import Any
from tqdm import tqdm

from src.core.config import load_config
from src.core.io_utils import normalize_question, read_jsonl
from src.core.llm_client import AsyncEndpointPool
from src.prompts import QA_PASSES

DEFAULT_CHUNKS_PATH = Path("data/chunks/ogmp_chunks.jsonl")
DEFAULT_OUT_PATH = Path("data/eval/eval_questions_100.json")


def build_meaning_eval_prompt(angle_label: str, angle_focus: str, num_pairs: int) -> str:
    """Prompt for generating paraphrased, meaning-focused evaluation questions (anti-keyword-leak)."""
    return (
        "You are designing an unbiased engineering evaluation benchmark.\n"
        f"FOCUS AREA — {angle_label}: {angle_focus}\n\n"
        "RULES:\n"
        f"1. Generate {num_pairs} standalone evaluation Question-Answer pairs strictly grounded in the excerpt.\n"
        "2. TEST MEANING, NOT KEYWORD MATCHING: Phrase each question naturally as a real engineer would ask "
        "(paraphrase phrasing and avoid copying rare distinctive phrases verbatim from the excerpt into the question).\n"
        "3. NO PAGE/SECTION/DOCUMENT REFERENCES: Never cite page numbers, tables, figures, or document titles.\n"
        "4. COMPLETE MEANINGFUL ANSWERS: Write clear, complete, technically accurate Ground Truth answers "
        "(including exact physical units, conditions, and reasoning where applicable).\n"
        '5. Output ONLY a valid JSON array: [{"question": "...", "answer": "..."}]\n'
    )


def _load_seen_questions(include_test: bool = False) -> set[str]:
    seen: set[str] = set()
    split_paths = [Path("data/final/train.jsonl"), Path("data/final/val.jsonl")]
    if include_test:
        split_paths.append(Path("data/final/test.jsonl"))
    for path in split_paths:
        for row in read_jsonl(path):
            q = next((m.get("content", "") for m in row.get("messages", []) if m.get("role") == "user"), "")
            norm = normalize_question(q)
            if norm:
                seen.add(norm)
    return seen


def _select_diverse_chunks(chunks: list[dict[str, Any]], seed: int = 42) -> list[dict[str, Any]]:
    by_file: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for chunk in chunks:
        by_file[str(chunk.get("source_file", "unknown"))].append(chunk)

    rng = random.Random(seed)
    for items in by_file.values():
        rng.shuffle(items)

    ordered: list[dict[str, Any]] = []
    file_keys = sorted(by_file.keys())
    while any(by_file[k] for k in file_keys):
        for key in file_keys:
            if by_file[key]:
                ordered.append(by_file[key].pop())
    return ordered


def sample_from_test_split(test_path: Path, count: int, out_path: Path, seed: int = 42) -> list[dict[str, Any]]:
    rows = read_jsonl(test_path)
    if not rows:
        raise FileNotFoundError(f"No records found in {test_path}")

    rng = random.Random(seed)
    chosen = rng.sample(rows, min(count, len(rows))) if len(rows) > count else rows[:count]
    questions: list[dict[str, Any]] = []
    for idx, rec in enumerate(chosen, start=1):
        msgs = rec.get("messages", [])
        q = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "").strip()
        gt = next((m.get("content", "") for m in msgs if m.get("role") == "assistant"), "").strip()
        if q:
            questions.append({"id": idx, "source_file": "test.jsonl", "question": q, "ground_truth": gt})

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(questions, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(questions)} evaluation questions -> {out_path}")
    return questions


async def generate_eval_questions(
    count: int = 100,
    out_path: Path = DEFAULT_OUT_PATH,
    endpoints_file: Path = Path("endpoints.json"),
    seed: int = 42,
) -> list[dict[str, Any]]:
    cfg = load_config(endpoints_file=endpoints_file)
    chunks = read_jsonl(DEFAULT_CHUNKS_PATH)
    if not chunks:
        raise FileNotFoundError(f"No chunks found at {DEFAULT_CHUNKS_PATH}")

    seen = _load_seen_questions(include_test=False)
    ordered_chunks = _select_diverse_chunks(chunks, seed=seed)
    pool = AsyncEndpointPool(cfg.endpoints)

    collected: list[dict[str, Any]] = []
    pbar = tqdm(total=count, desc="Generating unseen eval questions")
    try:
        for idx, chunk in enumerate(ordered_chunks):
            if len(collected) >= count:
                break
            _, angle_label, angle_focus = QA_PASSES[(idx * 3) % len(QA_PASSES)]
            needed = min(10, count - len(collected))
            sys_prompt = build_meaning_eval_prompt(
                angle_label=angle_label,
                angle_focus=angle_focus,
                num_pairs=max(needed, 5),
            )
            user_prompt = f"TECHNICAL EXCERPT:\n{chunk['text']}"
            try:
                items = await pool.generate_json(
                    system_prompt=sys_prompt,
                    user_prompt=user_prompt,
                    temperature=0.4,
                )
            except Exception as exc:
                print(f"\n[WARN] Skipped chunk {chunk['chunk_id']}: {exc}")
                continue

            if not isinstance(items, list):
                continue

            for qa in items:
                if len(collected) >= count:
                    break
                if not isinstance(qa, dict):
                    continue
                q = str(qa.get("question", "")).strip()
                gt = str(qa.get("answer", "")).strip()
                norm_q = normalize_question(q)
                if not q or not gt or not norm_q or norm_q in seen:
                    continue
                seen.add(norm_q)
                collected.append(
                    {
                        "id": len(collected) + 1,
                        "chunk_id": chunk["chunk_id"],
                        "source_file": chunk["source_file"],
                        "page": chunk["page"],
                        "question": q,
                        "ground_truth": gt,
                    }
                )
                pbar.update(1)
    finally:
        pbar.close()
        await pool.close()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(collected, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(collected)} generated evaluation questions -> {out_path}")
    return collected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create 100 unseen evaluation questions as JSON.")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--mode", choices=["generate", "test_split"], default="generate")
    parser.add_argument("--out-file", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--endpoints-file", type=Path, default=Path("endpoints.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.mode == "test_split":
        sample_from_test_split(Path("data/final/test.jsonl"), args.count, args.out_file, args.seed)
    else:
        asyncio.run(
            generate_eval_questions(
                count=args.count,
                out_path=args.out_file,
                endpoints_file=args.endpoints_file,
                seed=args.seed,
            )
        )
