import argparse
import asyncio
import json
from pathlib import Path
import random
from typing import Any
from rouge_score import rouge_scorer
import sacrebleu
from tqdm import tqdm

from src.core.config import load_endpoints
from src.core.io_utils import read_json_rows
from src.core.llm_client import AsyncEndpointPool

DEFAULT_BASE_FILE = Path("data/eval/base_answers_100.json")
DEFAULT_FINETUNED_FILE = Path("data/eval/finetuned_answers_100.json")
DEFAULT_OUT_FILE = Path("data/eval/llm_judge_report.json")

JUDGE_SYSTEM_PROMPT = """You are an expert oil & gas methane engineering evaluator grading two AI responses (Response A and Response B).

EVALUATION PRINCIPLES:
- Grade strictly by SEMANTIC MEANING, conceptual equivalence, and engineering correctness — NEVER by word-for-word or n-gram overlap.
- Reward concise, valid paraphrases using synonyms or restructured phrasing if the physical mechanism, rule, or numerical value has the exact same meaning as Ground Truth.
- Do NOT reward length/verbosity; heavily penalize keyword-stuffed filler and hallucinated numbers, units, equations, or standards.

DETAILED SCORING RUBRIC (compare against Question & Ground Truth Reference):
1. relevance (1 to 5) — Meaning Alignment & Question Focus:
   - 5: Captures the exact core meaning of Ground Truth and directly answers every part of the question.
   - 4: Captures the main intended meaning accurately with slight missing nuance or extra detail.
   - 3: Partially relevant; conveys only half of Ground Truth's meaning or misses key focus.
   - 2: Weakly related to the topic; drifts from what the question specifically asks.
   - 1: Completely off-topic, generic filler, or contradicts the question intent.

2. accuracy (1 to 5) — Factual, Numeric & Technical Precision:
   - 5: 100% factually sound; all numbers, ranges, units, formulas, and engineering rules match Ground Truth with zero hallucinations.
   - 4: Technically accurate concept and rules with negligible rounding or phrasing differences.
   - 3: Core idea is mostly right, but has a noticeable numeric/unit slip, missing condition, or minor error.
   - 2: Major technical misconception, wrong threshold/equation, or mixes valid points with fabricated claims.
   - 1: Factually false or confidently hallucinates invented values, units, or procedures.

3. completeness (1 to 5) — Essential Detail Coverage:
   - 5: Covers all key concepts, operating conditions, units, and distinctions in Ground Truth.
   - 3: Covers the primary fact but omits important qualifiers, conditions, or units.
   - 1: Bare fragment or omits nearly all essential details.

4. overall (1 to 10) — Holistic Engineering Quality (Meaning + Accuracy + Completeness + Conciseness):
   - 9-10: Semantically equivalent to Ground Truth, factually exact, complete, concise, zero hallucinations.
   - 7-8: Strong, reliable engineering answer with minor omissions or slight verbosity.
   - 5-6: Partially helpful domain answer, missing critical numeric/technical precision or clarity.
   - 3-4: Mostly inaccurate, incomplete, or heavily padded with irrelevant claims.
   - 1-2: Completely incorrect, off-topic, or pure hallucination.

VERDICT RULES:
- winner: Select "A" or "B" strictly by higher semantic alignment, factual accuracy, and fewer hallucinations ("tie" only if essentially equal).
- reason: Write 1-2 specific sentences naming what meaning/facts matched Ground Truth or what hallucination/error occurred.

Return ONLY valid JSON matching this exact schema:
{"response_a": {"relevance": 1.0, "accuracy": 1.0, "completeness": 1.0, "overall": 1.0}, "response_b": {"relevance": 1.0, "accuracy": 1.0, "completeness": 1.0, "overall": 1.0}, "winner": "A", "reason": "..."}
"""


def _clamp(val: Any, low: float, high: float, default: float) -> float:
    try:
        return round(min(max(float(val), low), high), 2)
    except (TypeError, ValueError):
        return default


def _normalize_scores(raw: Any) -> dict[str, float]:
    b = raw if isinstance(raw, dict) else {}
    rel, acc, comp = _clamp(b.get("relevance"), 1.0, 5.0, 1.0), _clamp(b.get("accuracy"), 1.0, 5.0, 1.0), _clamp(b.get("completeness"), 1.0, 5.0, 1.0)
    return {"relevance": rel, "accuracy": acc, "completeness": comp, "overall": _clamp(b.get("overall"), 1.0, 10.0, round((rel + acc + comp) / 1.5, 2))}


def align_answer_pairs(base_rows: list[dict[str, Any]], ft_rows: list[dict[str, Any]], limit: int | None = None) -> list[dict[str, Any]]:
    by_id = {r.get("id"): r for r in ft_rows if r.get("id") is not None}
    by_q = {str(r.get("question", "")).strip(): r for r in ft_rows if r.get("question")}
    pairs: list[dict[str, Any]] = []

    for idx, b in enumerate(base_rows):
        q, rid = str(b.get("question", "")).strip(), b.get("id", idx + 1)
        f = by_id.get(rid) or by_q.get(q) or (ft_rows[idx] if idx < len(ft_rows) else None)
        if f and q:
            pairs.append({
                "id": rid,
                "question": q,
                "ground_truth": str(b.get("ground_truth") or b.get("reference_answer") or f.get("ground_truth") or "").strip(),
                "base_answer": str(b.get("base_answer") or b.get("base_prediction") or "").strip(),
                "fine_tuned_answer": str(f.get("finetuned_answer") or f.get("finetuned_prediction") or "").strip(),
            })
            if limit is not None and len(pairs) >= limit:
                break
    return pairs


async def _judge_one(pool: AsyncEndpointPool, sem: asyncio.Semaphore, item: dict[str, Any], idx: int, pbar: tqdm) -> dict[str, Any]:
    async with sem:
        swap = random.Random(42 + idx).random() < 0.5
        a_ans = item["fine_tuned_answer"] if swap else item["base_answer"]
        b_ans = item["base_answer"] if swap else item["fine_tuned_answer"]
        prompt = f"QUESTION:\n{item['question']}\n\nGROUND TRUTH:\n{item['ground_truth'] or '(Not provided)'}\n\nRESPONSE A:\n{a_ans}\n\nRESPONSE B:\n{b_ans}\n"
        verdict = await pool.generate_json(JUDGE_SYSTEM_PROMPT, prompt, temperature=0.1)
        pbar.update(1)

    v = verdict if isinstance(verdict, dict) else {}
    sc_a, sc_b = _normalize_scores(v.get("response_a")), _normalize_scores(v.get("response_b"))
    raw_w = str(v.get("winner", "tie")).strip().upper()
    base_sc, ft_sc = (sc_b, sc_a) if swap else (sc_a, sc_b)

    if raw_w == "A":
        winner = "fine_tuned" if swap else "base"
    elif raw_w == "B":
        winner = "base" if swap else "fine_tuned"
    else:
        winner = "fine_tuned" if ft_sc["overall"] > base_sc["overall"] else ("base" if base_sc["overall"] > ft_sc["overall"] else "tie")
    return {**item, "base_scores": base_sc, "fine_tuned_scores": ft_sc, "winner": winner, "reason": str(v.get("reason", "")).strip()}


def build_judge_report(judged_rows: list[dict[str, Any]], judge_models: list[str]) -> dict[str, Any]:
    n = max(len(judged_rows), 1)
    keys = ("relevance", "accuracy", "completeness", "overall")
    base_avg = {k: round(sum(r["base_scores"][k] for r in judged_rows) / n, 2) for k in keys}
    ft_avg = {k: round(sum(r["fine_tuned_scores"][k] for r in judged_rows) / n, 2) for k in keys}
    deltas = {k: round(ft_avg[k] - base_avg[k], 2) for k in keys}
    wins = {w: sum(1 for r in judged_rows if r["winner"] == w) for w in ("fine_tuned", "base", "tie")}

    refs = [str(r.get("ground_truth", "")) for r in judged_rows]
    b_preds = [str(r.get("base_answer", "")) for r in judged_rows]
    f_preds = [str(r.get("fine_tuned_answer", "")) for r in judged_rows]
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    b_rl = sum(scorer.score(ref, pred)["rougeL"].fmeasure for ref, pred in zip(refs, b_preds)) / n
    f_rl = sum(scorer.score(ref, pred)["rougeL"].fmeasure for ref, pred in zip(refs, f_preds)) / n
    b_bleu = sacrebleu.corpus_bleu(b_preds, [refs]).score / 100.0 if any(refs) else 0.0
    f_bleu = sacrebleu.corpus_bleu(f_preds, [refs]).score / 100.0 if any(refs) else 0.0

    return {
        "total_samples": len(judged_rows),
        "judge_models": judge_models,
        "summary": {
            "base": base_avg,
            "fine_tuned": ft_avg,
            "delta": deltas,
            "win_counts": wins,
            "fine_tuned_win_rate_pct": round(100.0 * wins["fine_tuned"] / n, 1),
            "lexical": {
                "base": {"bleu": round(b_bleu, 4), "rougeL": round(b_rl, 4)},
                "fine_tuned": {"bleu": round(f_bleu, 4), "rougeL": round(f_rl, 4)},
                "delta": {"bleu": round(f_bleu - b_bleu, 4), "rougeL": round(f_rl - b_rl, 4)},
            },
        },
        "results": judged_rows,
    }


def _print_report_summary(report: dict[str, Any], out_file: Path) -> None:
    s, lex = report["summary"], report["summary"].get("lexical", {})
    print(f"\n=== Evaluation Summary ({report['total_samples']} Questions) ===")
    for lk, label in (("bleu", "BLEU"), ("rougeL", "ROUGE-L")):
        if lex:
            print(f"{label:<22} | Base: {lex['base'][lk]:>7.4f} | Fine-Tuned: {lex['fine_tuned'][lk]:>7.4f} | Delta: {lex['delta'][lk]:>+8.4f}")
    for k, label, scale in (("relevance", "Judge Relevance", "/5"), ("accuracy", "Judge Accuracy", "/5"), ("completeness", "Judge Completeness", "/5"), ("overall", "Judge Overall Score", "/10")):
        print(f"{label:<22} | Base: {s['base'][k]:>5.2f}{scale} | Fine-Tuned: {s['fine_tuned'][k]:>5.2f}{scale} | Delta: {s['delta'][k]:>+6.2f}")
    w = s["win_counts"]
    print(f"Win/Tie/Loss (Fine-Tuned): {w['fine_tuned']}W / {w['tie']}T / {w['base']}L ({s['fine_tuned_win_rate_pct']:.1f}% win rate)\nSaved full report -> {out_file}")


def rescore_existing_report(report_file: Path = DEFAULT_OUT_FILE) -> dict[str, Any]:
    if not report_file.exists():
        raise FileNotFoundError(f"Report not found: {report_file}")
    existing = json.loads(report_file.read_text(encoding="utf-8"))
    cleaned = [{k: v for k, v in row.items() if k not in ("base_semantic", "fine_tuned_semantic")} for row in existing.get("results", [])]
    report = build_judge_report(cleaned, list(existing.get("judge_models", [])))
    report_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    _print_report_summary(report, report_file)
    return report


async def evaluate_with_llm(base_file: Path = DEFAULT_BASE_FILE, finetuned_file: Path = DEFAULT_FINETUNED_FILE, out_file: Path = DEFAULT_OUT_FILE, endpoints_file: Path = Path("endpoints.json"), limit: int | None = None) -> dict[str, Any]:
    endpoints = load_endpoints(endpoints_file)
    pairs = align_answer_pairs(read_json_rows(base_file), read_json_rows(finetuned_file), limit=limit)
    if not pairs:
        raise ValueError("No aligned base vs. fine-tuned answer pairs found.")

    pool = AsyncEndpointPool(endpoints)
    sem = asyncio.Semaphore(max(1, pool.total_capacity))
    pbar = tqdm(total=len(pairs), desc=f"LLM Judge evaluating ({len(pairs)} pairs)")
    try:
        rows = await asyncio.gather(*(_judge_one(pool, sem, item, i, pbar) for i, item in enumerate(pairs)))
    finally:
        pbar.close()
        await pool.close()

    report = build_judge_report(list(rows), sorted({ep.model for ep in endpoints}))
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    _print_report_summary(report, out_file)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score Base vs. Fine-Tuned JSON answers using a Separate Judge LLM.")
    parser.add_argument("--base-file", type=Path, default=DEFAULT_BASE_FILE)
    parser.add_argument("--finetuned-file", type=Path, default=DEFAULT_FINETUNED_FILE)
    parser.add_argument("--out-file", type=Path, default=DEFAULT_OUT_FILE)
    parser.add_argument("--endpoints-file", type=Path, default=Path("endpoints.json"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--rescore-report", action="store_true", help="Recompute summary stats cleanly from existing report.")
    args = parser.parse_args()
    if args.rescore_report:
        rescore_existing_report(args.out_file)
    else:
        asyncio.run(evaluate_with_llm(args.base_file, args.finetuned_file, args.out_file, args.endpoints_file, args.limit))
