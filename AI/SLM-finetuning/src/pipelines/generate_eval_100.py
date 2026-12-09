import argparse
import asyncio
from collections import defaultdict
import json
from pathlib import Path
import random
from typing import Any
from tqdm import tqdm

from src.core.config import load_endpoints
from src.core.io_utils import normalize_question, read_jsonl
from src.core.llm_client import AsyncEndpointPool
from src.prompts import QA_PASSES

DEFAULT_CHUNKS_PATH = Path("data/chunks/ogmp_chunks.jsonl")
DEFAULT_OUT_PATH = Path("data/eval/eval_questions_100.json")


def build_eval_prompt(label: str, focus: str, num_pairs: int) -> str:
    return (
        f"Design {num_pairs} unbiased engineering evaluation QA pairs grounded in the excerpt.\n"
        f"FOCUS - {label}: {focus}\n\n"
        "RULES:\n"
        "1. Paraphrase questions naturally (avoid copying verbatim excerpt phrases).\n"
        "2. Never mention page numbers, sections, figures, tables, or document names.\n"
        "3. Include complete Ground Truth answers with exact units and conditions.\n"
        '4. Output ONLY a valid JSON array: [{"question": "...", "answer": "..."}]\n'
    )


def _diverse_chunks(chunks: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    by_file: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in chunks:
        by_file[str(c.get("source_file", "unknown"))].append(c)
    rng = random.Random(seed)
    for items in by_file.values():
        rng.shuffle(items)
    ordered, keys = [], sorted(by_file)
    while any(by_file[k] for k in keys):
        for k in keys:
            if by_file[k]:
                ordered.append(by_file[k].pop())
    return ordered


def sample_from_test_split(test_path: Path, count: int, out_path: Path, seed: int = 42) -> list[dict[str, Any]]:
    rows = read_jsonl(test_path)
    if not rows:
        raise FileNotFoundError(f"No records found in {test_path}")
    chosen = random.Random(seed).sample(rows, min(count, len(rows))) if len(rows) > count else rows[:count]
    questions = []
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


async def generate_eval_questions(count: int = 100, out_path: Path = DEFAULT_OUT_PATH, endpoints_file: Path = Path("endpoints.json"), seed: int = 42) -> list[dict[str, Any]]:
    endpoints = load_endpoints(endpoints_file)
    chunks = read_jsonl(DEFAULT_CHUNKS_PATH)
    if not chunks:
        raise FileNotFoundError(f"No chunks found at {DEFAULT_CHUNKS_PATH}")

    seen = {
        norm
        for path in (Path("data/final/train.jsonl"), Path("data/final/val.jsonl"))
        for row in read_jsonl(path)
        if (norm := normalize_question(next((m.get("content", "") for m in row.get("messages", []) if m.get("role") == "user"), "")))
    }
    pool = AsyncEndpointPool(endpoints)
    collected: list[dict[str, Any]] = []
    pbar = tqdm(total=count, desc="Generating unseen eval questions")

    try:
        for idx, chunk in enumerate(_diverse_chunks(chunks, seed)):
            if len(collected) >= count:
                break
            _, label, focus = QA_PASSES[(idx * 3) % len(QA_PASSES)]
            try:
                items = await pool.generate_json(build_eval_prompt(label, focus, max(min(10, count - len(collected)), 5)), f"TECHNICAL EXCERPT:\n{chunk['text']}", temperature=0.4)
            except Exception as exc:
                print(f"\n[WARN] Skipped chunk {chunk['chunk_id']}: {exc}")
                continue
            if not isinstance(items, list):
                continue
            for qa in items:
                if len(collected) >= count or not isinstance(qa, dict):
                    continue
                q, gt = str(qa.get("question", "")).strip(), str(qa.get("answer", "")).strip()
                norm = normalize_question(q)
                if q and gt and norm and norm not in seen:
                    seen.add(norm)
                    collected.append({"id": len(collected) + 1, "chunk_id": chunk["chunk_id"], "source_file": chunk["source_file"], "page": chunk["page"], "question": q, "ground_truth": gt})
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
        asyncio.run(generate_eval_questions(args.count, args.out_file, args.endpoints_file, args.seed))
