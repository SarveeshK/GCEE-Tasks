from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from tqdm import tqdm

from src.core.config import load_config
from src.core.io_utils import read_jsonl, write_jsonl
from src.core.llm_client import (
    AsyncLLMClient,
    ModelRotator,
    classify_llm_error,
    print_active_models,
)
from src.prompts import PERSONAS

if TYPE_CHECKING:
    from src.core.vector_store import FaissVectorStore

_DEFAULT_JUDGE_PROMPT = (
    "You are a strict technical QA reviewer. Given a SOURCE EXCERPT, a QUESTION, and an ANSWER, "
    "verify that the answer is factually accurate, concise, complete, and strictly grounded in the excerpt, "
    "and that both the QUESTION and ANSWER are self-contained with zero context-leak phrases "
    "(such as 'according to the text', 'in this passage', 'the paper/document/excerpt states'). "
    'Return ONLY valid JSON: {"pass": true/false, "score": 1-5, "reason": "short explanation"}'
)

_DEDUP_PROMPT = (
    "You are a dataset deduplication reviewer. Given Question A and Question B, determine if they "
    "ask essentially the same thing and would be redundant in a fine-tuning dataset. "
    'Return ONLY valid JSON: {"duplicate": true/false}'
)


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


async def judge_single(
    client: AsyncLLMClient,
    qa: dict[str, Any],
    chunk_text: str,
    judge_prompt: str,
) -> tuple[str, dict[str, Any] | None]:
    user_prompt = (
        f"SOURCE EXCERPT:\n{chunk_text}\n\n"
        f"QUESTION:\n{qa['question']}\n\n"
        f"ANSWER:\n{qa['answer']}"
    )
    try:
        res = await client.generate_json(
            system_prompt=judge_prompt,
            user_prompt=user_prompt,
            temperature=0.0,
        )
        if not isinstance(res, dict):
            return "rejected", None

        passed = res.get("pass", res.get("keep"))
        score = res.get("score", 5 if passed else 0)
        is_ok = bool(passed) if passed is not None else (float(score) >= 4.0)
        if not is_ok:
            return "rejected", None

        return "passed", {
            **qa,
            "judge_score": score,
            "judge_reason": str(res.get("reason", "")).strip(),
        }
    except Exception as exc:
        err_kind = classify_llm_error(exc)
        print(f"[WARN] Judge {err_kind} on {qa['qa_id']} ({client.model}): {exc}")
        return err_kind, None


async def deduplicate(
    records: list[dict[str, Any]],
    store: FaissVectorStore,
    client: AsyncLLMClient,
    auto_drop: float,
    judge_min: float,
    rotator: ModelRotator | None = None,
    request_delay_sec: float = 0.0,
) -> list[dict[str, Any]]:
    if len(records) <= 1:
        return records

    q_vecs = store.encode([r["question"] for r in records], show_progress=False)
    kept: list[dict[str, Any]] = []
    kept_vecs: list[np.ndarray] = []
    llm_dedup_halted = False

    for rec, vec in zip(records, q_vecs):
        if not kept_vecs:
            kept.append(rec)
            kept_vecs.append(vec)
            continue

        sims = np.dot(np.vstack(kept_vecs), vec)
        max_idx = int(np.argmax(sims))
        max_sim = float(sims[max_idx])

        if max_sim >= auto_drop:
            continue

        if max_sim >= judge_min and not llm_dedup_halted:
            is_dup = False
            while True:
                try:
                    res = await client.generate_json(
                        system_prompt=_DEDUP_PROMPT,
                        user_prompt=(
                            f"Question A: {kept[max_idx]['question']}\n"
                            f"Question B: {rec['question']}"
                        ),
                        temperature=0.0,
                    )
                    if rotator is not None:
                        rotator.record_success()
                    if isinstance(res, dict) and res.get("duplicate"):
                        is_dup = True
                    if request_delay_sec > 0:
                        await asyncio.sleep(request_delay_sec)
                    break
                except Exception as exc:
                    err_kind = classify_llm_error(exc)
                    print(f"[WARN] Dedup {err_kind} on {rec.get('qa_id', '?')} ({client.model}): {exc}")
                    if rotator is None:
                        break
                    action = rotator.handle_error(client, err_kind)
                    if action == "fail_fast":
                        raise SystemExit(1)
                    if action == "stop_rate_limited":
                        print("[WARN] Dedup hit consecutive rate limits; keeping remaining borderline pairs.")
                        llm_dedup_halted = True
                        break
                    if action in ("rotated", "retry_same"):
                        if request_delay_sec > 0:
                            await asyncio.sleep(request_delay_sec)
                        continue
                    break
            if is_dup:
                continue

        kept.append(rec)
        kept_vecs.append(vec)

    return kept


async def run(group: str, dedup_only: bool = False, list_models: bool = False) -> None:
    cfg = load_config()
    if list_models:
        await print_active_models("judge", cfg.judge)
        return

    from src.core.vector_store import FaissVectorStore

    raw_path = cfg.data_dir / "raw_qa" / f"{group}_raw_qa.jsonl"
    chunks_path = cfg.data_dir / "chunks" / f"{group}_chunks.jsonl"
    index_path = cfg.data_dir / "chunks" / f"{group}_faiss.index"
    out_path = cfg.data_dir / "curated_qa" / f"{group}_curated_qa.jsonl"
    ckpt_path = cfg.data_dir / "curated_qa" / f"{group}_judged_checkpoint.jsonl"

    raw_qa = read_jsonl(raw_path)
    if not raw_qa:
        raise FileNotFoundError(f"No raw QA found at {raw_path}")

    chunk_map = {c["chunk_id"]: c["text"] for c in read_jsonl(chunks_path)}

    # 1. FAISS semantic grounding check
    store = FaissVectorStore(model_name=cfg.embed_model)
    store.load(index_path)
    qa_texts = [f"{r['question']} {r['answer']}" for r in raw_qa]
    scores, _ = store.search(qa_texts, top_k=1)

    grounded = []
    for rec, sim in zip(raw_qa, scores[:, 0]):
        if float(sim) >= cfg.grounding_min_sim and rec["chunk_id"] in chunk_map:
            grounded.append({**rec, "grounding_sim": round(float(sim), 4)})

    print(f"[{group}] Raw: {len(raw_qa)} -> Grounded (>={cfg.grounding_min_sim}): {len(grounded)}")

    # Load existing checkpoint + previously curated pairs so nothing is re-judged
    seen_ids: set[str] = set()
    passed_records: dict[str, dict[str, Any]] = {}

    if out_path.exists():
        for rec in read_jsonl(out_path):
            seen_ids.add(rec["qa_id"])
            passed_records[rec["qa_id"]] = rec

    if ckpt_path.exists():
        for rec in read_jsonl(ckpt_path):
            seen_ids.add(rec["qa_id"])
            if rec.get("_status") == "passed":
                clean = {k: v for k, v in rec.items() if k != "_status"}
                passed_records[rec["qa_id"]] = clean

    pending = [r for r in grounded if r["qa_id"] not in seen_ids]
    print(f"[{group}] Already judged: {len(seen_ids)} (passed: {len(passed_records)}) | Remaining: {len(pending)}")

    judge_prompt = getattr(PERSONAS, "judge", _DEFAULT_JUDGE_PROMPT)
    client = AsyncLLMClient(cfg.judge, max_concurrency=cfg.max_concurrency, min_delay=0.0)
    rotator = ModelRotator(cfg.judge, max_consecutive_rate_limits=5)
    stopped_early = False

    try:
        if not dedup_only and pending:
            pbar = tqdm(total=len(pending), desc=f"Judging QA ({client.model})")
            idx = 0
            try:
                while idx < len(pending):
                    rec = pending[idx]
                    status, judged_rec = await judge_single(
                        client, rec, chunk_map[rec["chunk_id"]], judge_prompt
                    )
                    if status in ("auth_error", "not_found", "rate_limited", "error"):
                        action = rotator.handle_error(client, status)
                        if action == "fail_fast":
                            print(
                                f"\n[FATAL] {status} on '{client.model}' with no usable fallback. "
                                "Check JUDGE_API_KEY / JUDGE_MODEL in .env or run with --list-models."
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
                            pbar.set_description(f"Judging QA ({client.model})")
                            if cfg.request_delay_sec > 0:
                                await asyncio.sleep(cfg.request_delay_sec)
                            continue
                        # action == "skip" for non-fatal single-item errors
                        idx += 1
                        pbar.update(1)
                        if idx < len(pending) and cfg.request_delay_sec > 0:
                            await asyncio.sleep(cfg.request_delay_sec)
                        continue

                    rotator.record_success()
                    if status == "passed" and judged_rec is not None:
                        append_jsonl(ckpt_path, {**judged_rec, "_status": "passed"})
                        passed_records[rec["qa_id"]] = judged_rec
                    elif status == "rejected":
                        append_jsonl(ckpt_path, {"qa_id": rec["qa_id"], "_status": "rejected"})

                    idx += 1
                    pbar.update(1)
                    if idx < len(pending) and cfg.request_delay_sec > 0:
                        await asyncio.sleep(cfg.request_delay_sec)
            finally:
                pbar.close()

        all_passed = list(passed_records.values())
        print(f"[{group}] Total passed so far: {len(all_passed)}")

        if stopped_early and not dedup_only:
            print(f"[{group}] Resume later with the same command, or run with --dedup-only to export now.")
            return

        curated = await deduplicate(
            all_passed,
            store=store,
            client=client,
            auto_drop=cfg.dedup_auto_drop,
            judge_min=cfg.dedup_judge_min,
            rotator=rotator,
            request_delay_sec=cfg.request_delay_sec,
        )
        write_jsonl(out_path, curated)
        print(f"[{group}] Final deduplicated: {len(curated)} -> {out_path}")
    finally:
        await client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Filter, judge, and deduplicate synthetic QA pairs.")
    parser.add_argument("--group", type=str, default="general")
    parser.add_argument("--dedup-only", action="store_true", help="Skip judging and deduplicate checkpointed pairs.")
    parser.add_argument("--list-models", action="store_true", help="Query {base_url}/models and print active model IDs.")
    args = parser.parse_args()
    asyncio.run(run(args.group, dedup_only=args.dedup_only, list_models=args.list_models))