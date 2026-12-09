import argparse
import asyncio
import json
from pathlib import Path
import random
from typing import Any
from rouge_score import rouge_scorer
import sacrebleu
from tqdm import tqdm

from src.core.config import load_config
from src.core.llm_client import AsyncEndpointPool
from src.core.semantic_eval import EMBEDDING_MODEL_ID, score_semantic_pairs

DEFAULT_BASE_FILE = Path("data/eval/base_answers_100.json")
DEFAULT_FINETUNED_FILE = Path("data/eval/finetuned_answers_100.json")
DEFAULT_OUT_FILE = Path("data/eval/llm_judge_report.json")

JUDGE_SYSTEM_PROMPT = """You are an expert, impartial technical evaluator grading two AI model responses (Response A and Response B) to an oil & gas methane engineering question.

GRADING PRINCIPLE — SEMANTIC MEANING OVER KEYWORD MATCHING:
- Evaluate strictly by SEMANTIC MEANING, conceptual equivalence, and engineering correctness — NOT keyword overlap or verbatim phrasing.
- If a response conveys the exact same technical rule, physical mechanism, equation, or numerical meaning as the Ground Truth using completely different wording or synonyms, award full marks.
- Conversely, if a response merely repeats domain keywords/buzzwords while distorting the engineering logic or inventing numbers, penalize it heavily.

Score BOTH responses independently using the Ground Truth Reference Answer (when provided):
1. relevance (1 to 5): Semantic alignment — how directly and faithfully the response's meaning answers the specific question asked.
2. accuracy (1 to 5): Factual & technical correctness of rules, mechanisms, units, and numbers (penalize hallucinations).
3. completeness (1 to 5): Whether the essential concepts and distinctions from the ground truth are captured in meaning.
4. overall (1 to 10): Holistic semantic quality out of 10 (10 = semantically equivalent, accurate, complete, concise, zero hallucinations).

Then select:
- winner: "A", "B", or "tie"
- reason: 1-2 concise sentences explaining why the meaning/accuracy of one response matched or outperformed the other.

Return ONLY valid JSON matching this exact schema:
{
  "response_a": {"relevance": 1.0, "accuracy": 1.0, "completeness": 1.0, "overall": 1.0},
  "response_b": {"relevance": 1.0, "accuracy": 1.0, "completeness": 1.0, "overall": 1.0},
  "winner": "A",
  "reason": "..."
}
"""


def _clamp_score(val: Any, low: float, high: float, default: float) -> float:
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    return round(min(max(num, low), high), 2)


def _normalize_scores(raw: Any) -> dict[str, float]:
    block = raw if isinstance(raw, dict) else {}
    rel = _clamp_score(block.get("relevance"), 1.0, 5.0, 1.0)
    acc = _clamp_score(block.get("accuracy"), 1.0, 5.0, 1.0)
    comp = _clamp_score(block.get("completeness"), 1.0, 5.0, 1.0)
    overall = _clamp_score(block.get("overall"), 1.0, 10.0, round((rel + acc + comp) / 1.5, 2))
    return {
        "relevance": rel,
        "accuracy": acc,
        "completeness": comp,
        "overall": overall,
    }


def _load_json_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing evaluation file: {path}")
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        data = json.loads(text)
        if not isinstance(data, list):
            raise ValueError(f"Expected JSON array in {path}")
        return data
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def align_answer_pairs(
    base_rows: list[dict[str, Any]],
    ft_rows: list[dict[str, Any]],
    limit: int | None = None,
) -> list[dict[str, Any]]:
    ft_by_id = {row.get("id"): row for row in ft_rows if row.get("id") is not None}
    ft_by_q = {str(row.get("question", "")).strip(): row for row in ft_rows if row.get("question")}

    aligned: list[dict[str, Any]] = []
    for idx, b_row in enumerate(base_rows):
        q = str(b_row.get("question", "")).strip()
        row_id = b_row.get("id", idx + 1)
        f_row = ft_by_id.get(row_id) or ft_by_q.get(q) or (ft_rows[idx] if idx < len(ft_rows) else None)
        if not f_row or not q:
            continue
        aligned.append(
            {
                "id": row_id,
                "question": q,
                "ground_truth": str(
                    b_row.get("ground_truth") or b_row.get("reference_answer") or f_row.get("ground_truth") or ""
                ).strip(),
                "base_answer": str(b_row.get("base_answer") or b_row.get("base_prediction") or "").strip(),
                "fine_tuned_answer": str(
                    f_row.get("finetuned_answer") or f_row.get("finetuned_prediction") or ""
                ).strip(),
            }
        )
        if limit is not None and len(aligned) >= limit:
            break
    return aligned


async def _judge_one(
    pool: AsyncEndpointPool,
    sem: asyncio.Semaphore,
    item: dict[str, Any],
    idx: int,
    pbar: tqdm,
) -> dict[str, Any]:
    async with sem:
        swap = random.Random(42 + idx).random() < 0.5
        ans_a = item["fine_tuned_answer"] if swap else item["base_answer"]
        ans_b = item["base_answer"] if swap else item["fine_tuned_answer"]

        user_prompt = (
            f"QUESTION:\n{item['question']}\n\n"
            f"GROUND TRUTH REFERENCE ANSWER:\n{item['ground_truth'] or '(Not provided)'}\n\n"
            f"RESPONSE A:\n{ans_a}\n\n"
            f"RESPONSE B:\n{ans_b}\n"
        )
        verdict = await pool.generate_json(
            system_prompt=JUDGE_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.1,
        )
        pbar.update(1)

    if not isinstance(verdict, dict):
        verdict = {}
    scores_a = _normalize_scores(verdict.get("response_a"))
    scores_b = _normalize_scores(verdict.get("response_b"))
    raw_winner = str(verdict.get("winner", "tie")).strip().upper()

    base_scores = scores_b if swap else scores_a
    ft_scores = scores_a if swap else scores_b

    if raw_winner == "A":
        winner = "fine_tuned" if swap else "base"
    elif raw_winner == "B":
        winner = "base" if swap else "fine_tuned"
    elif ft_scores["overall"] > base_scores["overall"]:
        winner = "fine_tuned"
    elif base_scores["overall"] > ft_scores["overall"]:
        winner = "base"
    else:
        winner = "tie"

    return {
        "id": item["id"],
        "question": item["question"],
        "ground_truth": item["ground_truth"],
        "base_answer": item["base_answer"],
        "fine_tuned_answer": item["fine_tuned_answer"],
        "base_scores": base_scores,
        "fine_tuned_scores": ft_scores,
        "winner": winner,
        "reason": str(verdict.get("reason", "")).strip(),
    }


def build_judge_report(
    judged_rows: list[dict[str, Any]],
    judge_models: list[str],
) -> dict[str, Any]:
    n = max(len(judged_rows), 1)
    metric_keys = ("relevance", "accuracy", "completeness", "overall")
    base_avg = {
        k: round(sum(r["base_scores"][k] for r in judged_rows) / n, 2)
        for k in metric_keys
    }
    ft_avg = {
        k: round(sum(r["fine_tuned_scores"][k] for r in judged_rows) / n, 2)
        for k in metric_keys
    }
    deltas = {
        k: round(ft_avg[k] - base_avg[k], 2)
        for k in metric_keys
    }
    win_counts = {
        "fine_tuned": sum(1 for r in judged_rows if r["winner"] == "fine_tuned"),
        "base": sum(1 for r in judged_rows if r["winner"] == "base"),
        "tie": sum(1 for r in judged_rows if r["winner"] == "tie"),
    }

    refs = [str(r.get("ground_truth", "")) for r in judged_rows]
    b_preds = [str(r.get("base_answer", "")) for r in judged_rows]
    f_preds = [str(r.get("fine_tuned_answer", "")) for r in judged_rows]
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    b_rouge = [scorer.score(ref, pred)["rougeL"].fmeasure for ref, pred in zip(refs, b_preds)]
    f_rouge = [scorer.score(ref, pred)["rougeL"].fmeasure for ref, pred in zip(refs, f_preds)]
    b_bleu = sacrebleu.corpus_bleu(b_preds, [refs]).score / 100.0 if any(refs) else 0.0
    f_bleu = sacrebleu.corpus_bleu(f_preds, [refs]).score / 100.0 if any(refs) else 0.0
    b_rl = sum(b_rouge) / n
    f_rl = sum(f_rouge) / n

    b_sem = score_semantic_pairs(refs, b_preds)
    f_sem = score_semantic_pairs(refs, f_preds)
    semantic_summary: dict[str, Any] | None = None
    if b_sem is not None and f_sem is not None:
        for row, (bs, br), (fs, fr) in zip(judged_rows, b_sem, f_sem):
            row["base_semantic"] = {"cosine_similarity": bs, "relevance": br}
            row["fine_tuned_semantic"] = {"cosine_similarity": fs, "relevance": fr}
        b_sim_avg = round(sum(s for s, _ in b_sem) / n, 4)
        f_sim_avg = round(sum(s for s, _ in f_sem) / n, 4)
        b_rel_avg = round(sum(r for _, r in b_sem) / n, 2)
        f_rel_avg = round(sum(r for _, r in f_sem) / n, 2)
        semantic_summary = {
            "model": EMBEDDING_MODEL_ID,
            "base": {"cosine_similarity": b_sim_avg, "relevance": b_rel_avg},
            "fine_tuned": {"cosine_similarity": f_sim_avg, "relevance": f_rel_avg},
            "delta": {
                "cosine_similarity": round(f_sim_avg - b_sim_avg, 4),
                "relevance": round(f_rel_avg - b_rel_avg, 2),
            },
        }

    summary_block: dict[str, Any] = {
        "base": base_avg,
        "fine_tuned": ft_avg,
        "delta": deltas,
        "win_counts": win_counts,
        "fine_tuned_win_rate_pct": round(100.0 * win_counts["fine_tuned"] / n, 1),
        "lexical": {
            "base": {"bleu": round(b_bleu, 4), "rougeL": round(b_rl, 4)},
            "fine_tuned": {"bleu": round(f_bleu, 4), "rougeL": round(f_rl, 4)},
            "delta": {"bleu": round(f_bleu - b_bleu, 4), "rougeL": round(f_rl - b_rl, 4)},
        },
    }
    if semantic_summary is not None:
        summary_block["semantic"] = semantic_summary

    return {
        "total_samples": len(judged_rows),
        "judge_models": judge_models,
        "summary": summary_block,
        "results": judged_rows,
    }


def _print_report_summary(report: dict[str, Any], out_file: Path) -> None:
    s = report["summary"]
    lex = s.get("lexical", {})
    sem = s.get("semantic", {})
    print(f"\n=== Evaluation Summary ({report['total_samples']} Questions) ===")
    if lex:
        for lk, label in (("bleu", "BLEU"), ("rougeL", "ROUGE-L")):
            lb, lf, ld = lex["base"][lk], lex["fine_tuned"][lk], lex["delta"][lk]
            print(f"{label:<22} | Base: {lb:>7.4f} | Fine-Tuned: {lf:>7.4f} | Delta: {ld:>+8.4f}")
    if sem:
        sb, sf, sd = sem["base"]["cosine_similarity"], sem["fine_tuned"]["cosine_similarity"], sem["delta"]["cosine_similarity"]
        print(f"{'Embedding Sim (0-1)':<22} | Base: {sb:>7.4f} | Fine-Tuned: {sf:>7.4f} | Delta: {sd:>+8.4f}")
        rb, rf, rd = sem["base"]["relevance"], sem["fine_tuned"]["relevance"], sem["delta"]["relevance"]
        print(f"{'Embedding Rel (1-5)':<22} | Base: {rb:>5.2f}/5 | Fine-Tuned: {rf:>5.2f}/5 | Delta: {rd:>+6.2f}")
    for k, label, scale in [
        ("relevance", "Judge Relevance", "/5"),
        ("accuracy", "Judge Accuracy", "/5"),
        ("completeness", "Judge Completeness", "/5"),
        ("overall", "Judge Overall Score", "/10"),
    ]:
        b, f, d = s["base"][k], s["fine_tuned"][k], s["delta"][k]
        print(f"{label:<22} | Base: {b:>5.2f}{scale} | Fine-Tuned: {f:>5.2f}{scale} | Delta: {d:>+6.2f}")
    print(
        f"Win/Tie/Loss (Fine-Tuned): {s['win_counts']['fine_tuned']}W / "
        f"{s['win_counts']['tie']}T / {s['win_counts']['base']}L "
        f"({s['fine_tuned_win_rate_pct']:.1f}% win rate)"
    )
    print(f"Saved full report -> {out_file}")


def rescore_existing_report(report_file: Path = DEFAULT_OUT_FILE) -> dict[str, Any]:
    if not report_file.exists():
        raise FileNotFoundError(f"Report not found: {report_file}")
    existing = json.loads(report_file.read_text(encoding="utf-8"))
    report = build_judge_report(
        list(existing.get("results", [])),
        list(existing.get("judge_models", [])),
    )
    report_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    _print_report_summary(report, report_file)
    return report


async def evaluate_with_llm(
    base_file: Path = DEFAULT_BASE_FILE,
    finetuned_file: Path = DEFAULT_FINETUNED_FILE,
    out_file: Path = DEFAULT_OUT_FILE,
    endpoints_file: Path = Path("endpoints.json"),
    limit: int | None = None,
) -> dict[str, Any]:
    cfg = load_config(endpoints_file=endpoints_file)
    base_rows = _load_json_rows(base_file)
    ft_rows = _load_json_rows(finetuned_file)
    pairs = align_answer_pairs(base_rows, ft_rows, limit=limit)
    if not pairs:
        raise ValueError("No aligned base vs. fine-tuned answer pairs found.")

    pool = AsyncEndpointPool(cfg.endpoints)
    sem = asyncio.Semaphore(max(1, pool.total_capacity))
    pbar = tqdm(total=len(pairs), desc=f"LLM Judge evaluating ({len(pairs)} pairs)")
    try:
        judged_rows = await asyncio.gather(
            *(_judge_one(pool, sem, item, idx, pbar) for idx, item in enumerate(pairs))
        )
    finally:
        pbar.close()
        await pool.close()

    judge_models = sorted({ep.model for ep in cfg.endpoints})
    report = build_judge_report(list(judged_rows), judge_models)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    _print_report_summary(report, out_file)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score Base vs. Fine-Tuned JSON answers using a separate Judge LLM + embeddings.")
    parser.add_argument("--base-file", type=Path, default=DEFAULT_BASE_FILE)
    parser.add_argument("--finetuned-file", type=Path, default=DEFAULT_FINETUNED_FILE)
    parser.add_argument("--out-file", type=Path, default=DEFAULT_OUT_FILE)
    parser.add_argument("--endpoints-file", type=Path, default=Path("endpoints.json"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--rescore-semantic", action="store_true", help="Add/refresh embedding cosine similarity on an existing report without calling LLM Judge.")
    args = parser.parse_args()

    if args.rescore_semantic:
        rescore_existing_report(args.out_file)
    else:
        asyncio.run(
            evaluate_with_llm(
                base_file=args.base_file,
                finetuned_file=args.finetuned_file,
                out_file=args.out_file,
                endpoints_file=args.endpoints_file,
                limit=args.limit,
            )
        )
