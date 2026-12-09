import argparse
import asyncio
from pathlib import Path
from typing import Any
from tqdm import tqdm

from src.core.config import load_endpoints
from src.core.io_utils import normalize_question, read_jsonl, write_jsonl
from src.core.llm_client import AsyncEndpointPool, print_pool_models
from src.prompts import QA_PASSES, build_generator_prompt


async def process_chunk(
    pool: AsyncEndpointPool,
    chunk: dict[str, Any],
    passes: int,
    pairs_per_pass: int,
    done_passes: set[tuple[str, int]],
    seen: set[str],
    lock: asyncio.Lock,
    out_path: Path,
    target_qa: int | None,
    pbar: tqdm,
) -> int:
    cid, added = chunk["chunk_id"], 0
    for pid, (key, label, focus) in enumerate(QA_PASSES[:passes], start=1):
        if (cid, pid) in done_passes or (target_qa is not None and len(seen) >= target_qa):
            continue
        try:
            items = await pool.generate_json(build_generator_prompt(label, focus, pairs_per_pass), f"TECHNICAL EXCERPT:\n{chunk['text']}", temperature=0.35)
        except Exception as exc:
            print(f"\n[WARN] Failed {cid} pass {pid} ({key}): {exc}")
            pbar.update(1)
            continue

        if isinstance(items, list):
            rows: list[dict[str, Any]] = []
            async with lock:
                for q_idx, qa in enumerate(items, start=1):
                    if not isinstance(qa, dict) or (target_qa is not None and len(seen) >= target_qa):
                        continue
                    q, a = str(qa.get("question", "")).strip(), str(qa.get("answer", "")).strip()
                    norm = normalize_question(q)
                    if q and a and norm and norm not in seen:
                        seen.add(norm)
                        rows.append({
                            "qa_id": f"{cid}_p{pid}_q{q_idx:02d}",
                            "chunk_id": cid,
                            "pass_id": pid,
                            "angle": key,
                            "source_group": chunk["source_group"],
                            "source_file": chunk["source_file"],
                            "page": chunk["page"],
                            "category": str(qa.get("category", key)).strip(),
                            "question": q,
                            "answer": a,
                        })
                if rows:
                    write_jsonl(out_path, rows, append=True)
                    added += len(rows)
                done_passes.add((cid, pid))
        pbar.update(1)
    return added


async def run(group: str, passes: int, pairs_per_pass: int, target_qa: int | None, limit: int | None, workers: int | None, endpoints_file: Path, list_models: bool = False) -> None:
    endpoints = load_endpoints(endpoints_file)
    if list_models:
        await print_pool_models(endpoints)
        return

    chunks = read_jsonl(Path(f"data/chunks/{group}_chunks.jsonl"))
    if not chunks:
        raise FileNotFoundError(f"No chunks found for group '{group}'.")
    out_path = Path(f"data/raw_qa/{group}_raw_qa.jsonl")

    done_passes: set[tuple[str, int]] = set()
    seen: set[str] = set()
    for rec in read_jsonl(out_path):
        if rec.get("chunk_id"):
            done_passes.add((rec["chunk_id"], int(rec.get("pass_id", 1))))
        norm = normalize_question(str(rec.get("question", "")))
        if norm:
            seen.add(norm)

    todo = [c for c in chunks if any((c["chunk_id"], p) not in done_passes for p in range(1, passes + 1))][:limit]
    pending = sum(1 for c in todo for p in range(1, passes + 1) if (c["chunk_id"], p) not in done_passes)
    print(f"Group [{group}] | Endpoints: {len(endpoints)} | Chunks: {len(chunks)} | Existing QA: {len(seen)} | Pending: {pending}")
    if pending == 0 or (target_qa is not None and len(seen) >= target_qa):
        return

    pool = AsyncEndpointPool(endpoints)
    sem, lock = asyncio.Semaphore(workers or max(1, pool.total_capacity)), asyncio.Lock()
    pbar = tqdm(total=pending, desc=f"Generating {group} QA")

    async def _worker(c: dict[str, Any]) -> int:
        async with sem:
            return await process_chunk(pool, c, passes, pairs_per_pass, done_passes, seen, lock, out_path, target_qa, pbar)

    try:
        counts = await asyncio.gather(*(_worker(c) for c in todo))
        print(f"Done! Added {sum(counts)} QA pairs | Total unique: {len(seen)} | {pool.summary()}")
    finally:
        pbar.close()
        await pool.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate multi-pass domain QA pairs.")
    parser.add_argument("--group", type=str, default="ogmp")
    parser.add_argument("--passes", type=int, default=15)
    parser.add_argument("--pairs-per-pass", type=int, default=10)
    parser.add_argument("--target-qa", type=int, default=20000)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--endpoints-file", type=Path, default=Path("endpoints.json"))
    parser.add_argument("--list-models", action="store_true")
    args = parser.parse_args()
    asyncio.run(run(args.group, max(1, min(args.passes, len(QA_PASSES))), args.pairs_per_pass, args.target_qa if args.target_qa > 0 else None, args.limit, args.workers, args.endpoints_file, args.list_models))
