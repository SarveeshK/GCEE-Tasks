import argparse
import asyncio
from pathlib import Path
from typing import Any
from tqdm import tqdm

from src.core.config import load_config
from src.core.io_utils import append_jsonl, normalize_question, read_jsonl
from src.core.llm_client import AsyncEndpointPool, print_pool_models
from src.prompts import QA_PASSES, build_generator_prompt


async def process_chunk_passes(
    pool: AsyncEndpointPool,
    chunk: dict[str, Any],
    passes: int,
    pairs_per_pass: int,
    done_passes: set[tuple[str, int]],
    seen_norm_questions: set[str],
    write_lock: asyncio.Lock,
    out_path: Path,
    target_qa: int | None,
    pbar: tqdm,
) -> int:
    chunk_id = chunk["chunk_id"]
    added_total = 0

    for pass_idx, (angle_key, angle_label, angle_focus) in enumerate(QA_PASSES[:passes], start=1):
        if (chunk_id, pass_idx) in done_passes:
            continue
        if target_qa is not None and len(seen_norm_questions) >= target_qa:
            break

        sys_prompt = build_generator_prompt(
            angle_label=angle_label,
            angle_focus=angle_focus,
            num_pairs=pairs_per_pass,
        )
        user_prompt = f"TECHNICAL EXCERPT:\n{chunk['text']}"

        try:
            items = await pool.generate_json(
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                temperature=0.35,
            )
        except Exception as exc:
            print(f"\n[WARN] Failed {chunk_id} pass {pass_idx} ({angle_key}): {exc}")
            pbar.update(1)
            continue

        if not isinstance(items, list):
            pbar.update(1)
            continue

        new_records: list[dict[str, Any]] = []
        async with write_lock:
            for item_idx, qa in enumerate(items, start=1):
                if not isinstance(qa, dict):
                    continue
                q = str(qa.get("question", "")).strip()
                a = str(qa.get("answer", "")).strip()
                norm_q = normalize_question(q)
                if not q or not a or not norm_q or norm_q in seen_norm_questions:
                    continue

                seen_norm_questions.add(norm_q)
                new_records.append(
                    {
                        "qa_id": f"{chunk_id}_p{pass_idx}_q{item_idx:02d}",
                        "chunk_id": chunk_id,
                        "pass_id": pass_idx,
                        "angle": angle_key,
                        "source_group": chunk["source_group"],
                        "source_file": chunk["source_file"],
                        "page": chunk["page"],
                        "category": str(qa.get("category", angle_key)).strip(),
                        "question": q,
                        "answer": a,
                    }
                )
                if target_qa is not None and len(seen_norm_questions) >= target_qa:
                    break

            if new_records:
                append_jsonl(out_path, new_records)
                added_total += len(new_records)
            done_passes.add((chunk_id, pass_idx))

        pbar.update(1)

    return added_total


async def run(
    group: str,
    passes: int,
    pairs_per_pass: int,
    target_qa: int | None,
    limit: int | None,
    workers: int | None,
    endpoints_file: Path,
    list_models: bool = False,
) -> None:
    cfg = load_config(endpoints_file=endpoints_file)
    if list_models:
        await print_pool_models(cfg.endpoints)
        return

    chunks_path = cfg.data_dir / "chunks" / f"{group}_chunks.jsonl"
    out_path = cfg.data_dir / "raw_qa" / f"{group}_raw_qa.jsonl"

    all_chunks = read_jsonl(chunks_path)
    if not all_chunks:
        raise FileNotFoundError(f"No chunks found at {chunks_path}")

    existing_records = read_jsonl(out_path)
    done_passes: set[tuple[str, int]] = set()
    seen_norm_questions: set[str] = set()

    for rec in existing_records:
        cid = rec.get("chunk_id", "")
        pid = int(rec.get("pass_id", 1))
        if cid:
            done_passes.add((cid, pid))
        q = str(rec.get("question", "")).strip()
        if q:
            norm_q = normalize_question(q)
            if norm_q:
                seen_norm_questions.add(norm_q)

    chunks_to_run = [
        c
        for c in all_chunks
        if any((c["chunk_id"], p) not in done_passes for p in range(1, passes + 1))
    ]
    if limit is not None:
        chunks_to_run = chunks_to_run[:limit]

    pending_calls = sum(
        1
        for c in chunks_to_run
        for p in range(1, passes + 1)
        if (c["chunk_id"], p) not in done_passes
    )

    print(
        f"Group [{group}] | Endpoints: {len(cfg.endpoints)} | Chunks: {len(all_chunks)} | "
        f"Existing unique QA: {len(seen_norm_questions)} | Pending chunk-passes: {pending_calls}"
    )
    if pending_calls == 0 or (target_qa is not None and len(seen_norm_questions) >= target_qa):
        print("Target already reached or nothing left to generate.")
        return

    pool = AsyncEndpointPool(cfg.endpoints)
    concurrency = workers if workers is not None else max(1, pool.total_capacity)
    worker_sem = asyncio.Semaphore(concurrency)
    write_lock = asyncio.Lock()
    pbar = tqdm(total=pending_calls, desc=f"Generating {group} QA ({len(cfg.endpoints)} endpoints)")

    async def _bounded_chunk(chunk: dict[str, Any]) -> int:
        async with worker_sem:
            return await process_chunk_passes(
                pool=pool,
                chunk=chunk,
                passes=passes,
                pairs_per_pass=pairs_per_pass,
                done_passes=done_passes,
                seen_norm_questions=seen_norm_questions,
                write_lock=write_lock,
                out_path=out_path,
                target_qa=target_qa,
                pbar=pbar,
            )

    try:
        counts = await asyncio.gather(*(_bounded_chunk(c) for c in chunks_to_run))
        print(
            f"Done! Added {sum(counts)} unique QA pairs | "
            f"Total unique in {out_path}: {len(seen_norm_questions)}"
        )
        print(f"Pool stats: {pool.summary()}")
    finally:
        pbar.close()
        await pool.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate multi-pass OGMP QA pairs across an API pool.")
    parser.add_argument("--group", type=str, default="ogmp")
    parser.add_argument("--passes", type=int, default=15, help="Number of distinct angle passes per chunk (1-15).")
    parser.add_argument("--pairs-per-pass", type=int, default=10, help="Target QA pairs requested per pass.")
    parser.add_argument("--target-qa", type=int, default=20000, help="Stop after collecting this many unique QAs.")
    parser.add_argument("--limit", type=int, default=None, help="Max chunks to process (for smoke tests).")
    parser.add_argument("--workers", type=int, default=None, help="Override concurrent chunk workers.")
    parser.add_argument("--endpoints-file", type=Path, default=Path("endpoints.json"))
    parser.add_argument("--list-models", action="store_true", help="Query /models for all configured endpoints.")
    args = parser.parse_args()

    passes_clamped = max(1, min(args.passes, len(QA_PASSES)))
    asyncio.run(
        run(
            group=args.group,
            passes=passes_clamped,
            pairs_per_pass=args.pairs_per_pass,
            target_qa=args.target_qa if args.target_qa > 0 else None,
            limit=args.limit,
            workers=args.workers,
            endpoints_file=args.endpoints_file,
            list_models=args.list_models,
        )
    )
