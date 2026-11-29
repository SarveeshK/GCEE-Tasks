import argparse
import asyncio
from pathlib import Path
from typing import Any
from tqdm import tqdm

from src.core.config import load_config
from src.core.io_utils import append_jsonl, read_jsonl
from src.core.llm_client import (
    AsyncLLMClient,
    ModelRotator,
    classify_llm_error,
    print_active_models,
)
from src.prompts import PERSONAS


async def process_chunk(
    client: AsyncLLMClient, chunk: dict[str, Any], out_path: Path
) -> tuple[str, int]:
    user_prompt = (
        f"SOURCE FILE: {chunk['source_file']} (Page {chunk['page']})\n\n"
        f"TECHNICAL EXCERPT:\n{chunk['text']}"
    )
    try:
        items = await client.generate_json(
            system_prompt=PERSONAS.generator,
            user_prompt=user_prompt,
            temperature=0.3,
        )
        if not isinstance(items, list):
            return "ok", 0

        records = []
        for idx, qa in enumerate(items, start=1):
            q = str(qa.get("question", "")).strip()
            a = str(qa.get("answer", "")).strip()
            if q and a:
                records.append({
                    "qa_id": f"{chunk['chunk_id']}_q{idx:02d}",
                    "chunk_id": chunk["chunk_id"],
                    "source_group": chunk["source_group"],
                    "source_file": chunk["source_file"],
                    "page": chunk["page"],
                    "category": str(qa.get("category", "general")).strip(),
                    "question": q,
                    "answer": a,
                })

        if records:
            append_jsonl(out_path, records)
        return "ok", len(records)
    except Exception as exc:
        err_kind = classify_llm_error(exc)
        print(f"[WARN] Skipped/failed {chunk['chunk_id']} ({client.model}, {err_kind}): {exc}")
        return err_kind, 0


async def run(group: str, limit: int | None, list_models: bool = False) -> None:
    cfg = load_config()
    if list_models:
        await print_active_models("generator", cfg.generator)
        return

    chunks_path = cfg.data_dir / "chunks" / f"{group}_chunks.jsonl"
    out_path = cfg.data_dir / "raw_qa" / f"{group}_raw_qa.jsonl"

    all_chunks = read_jsonl(chunks_path)
    if not all_chunks:
        raise FileNotFoundError(f"No chunks found at {chunks_path}")

    done_ids = {rec["chunk_id"] for rec in read_jsonl(out_path)}
    pending = [c for c in all_chunks if c["chunk_id"] not in done_ids]
    if limit is not None:
        pending = pending[:limit]

    print(f"Group [{group}] | Total chunks: {len(all_chunks)} | Already done: {len(done_ids)} | Running: {len(pending)}")
    if not pending:
        print("Nothing left to generate.")
        return

    client = AsyncLLMClient(cfg.generator, max_concurrency=cfg.max_concurrency, min_delay=0.0)
    rotator = ModelRotator(cfg.generator, max_consecutive_rate_limits=5)
    total_generated = 0
    stopped_early = False

    try:
        pbar = tqdm(total=len(pending), desc=f"Generating QA ({client.model})")
        idx = 0
        try:
            while idx < len(pending):
                chunk = pending[idx]
                status, count = await process_chunk(client, chunk, out_path)
                if status != "ok":
                    action = rotator.handle_error(client, status)
                    if action == "fail_fast":
                        print(
                            f"\n[FATAL] {status} on '{client.model}' with no usable fallback. "
                            "Check GENERATOR_API_KEY / GENERATOR_MODEL in .env or run with --list-models."
                        )
                        raise SystemExit(1)
                    if action == "stop_rate_limited":
                        print(
                            f"\n[STOP] 5 consecutive RateLimitErrors on '{client.model}' "
                            "and no fallback models remaining — stopping cleanly. Progress is saved."
                        )
                        stopped_early = True
                        break
                    if action in ("rotated", "retry_same"):
                        pbar.set_description(f"Generating QA ({client.model})")
                        if cfg.request_delay_sec > 0:
                            await asyncio.sleep(cfg.request_delay_sec)
                        continue
                    # action == "skip" for non-fatal single-chunk errors
                    idx += 1
                    pbar.update(1)
                    if idx < len(pending) and cfg.request_delay_sec > 0:
                        await asyncio.sleep(cfg.request_delay_sec)
                    continue

                rotator.record_success()
                total_generated += count
                idx += 1
                pbar.update(1)
                if idx < len(pending) and cfg.request_delay_sec > 0:
                    await asyncio.sleep(cfg.request_delay_sec)
        finally:
            pbar.close()

        if stopped_early:
            print(f"[{group}] Generated {total_generated} QA pairs before stopping -> {out_path}")
            print(f"[{group}] Resume later with: python -m src.pipelines.generate_qa --group {group}")
        else:
            print(f"Done! Generated {total_generated} QA pairs -> {out_path}")
    finally:
        await client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic QA pairs using LLM #1.")
    parser.add_argument("--group", type=str, default="general")
    parser.add_argument("--limit", type=int, default=None, help="Max chunks to process (use 5 for smoke test)")
    parser.add_argument("--list-models", action="store_true", help="Query {base_url}/models and print active model IDs.")
    args = parser.parse_args()
    asyncio.run(run(args.group, args.limit, list_models=args.list_models))
