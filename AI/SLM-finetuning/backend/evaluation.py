from collections import Counter
import json
from pathlib import Path
import re
from typing import Any

from fastapi import HTTPException
from openai import OpenAI
from rouge_score import rouge_scorer
import sacrebleu

from backend.config import PROJECT_ROOT, STAGE_FILES, find_eval_file
from backend.schemas import (
    BenchmarkResponse,
    BenchmarkSample,
    ErrorAnalysisSummary,
    ErrorCategoryRow,
    ErrorExample,
    MetricRow,
)
from src.core.config import load_endpoints
from src.core.io_utils import normalize_question, read_json_rows, read_jsonl
from src.core.llm_client import extract_json

_STOPWORDS = {
    "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
    "can", "into", "such", "when", "what", "which", "their", "they", "have",
    "has", "not", "also", "used", "using", "between", "under", "than", "more",
}
_NUM_RE = re.compile(r"\d+(?:\.\d+)?%?")
_WORD_RE = re.compile(r"[a-z0-9]{3,}")
_ROUGE = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
_REF_CACHE: dict[str, Any] = {}


def _fmt_row(label: str, b_val: float | None, f_val: float | None, fmt: str = ".2f", suffix: str = "") -> MetricRow:
    return MetricRow(
        metric=label,
        base_model=f"{b_val:{fmt}}{suffix}" if b_val is not None else "-",
        fine_tuned_model=f"{f_val:{fmt}}{suffix}" if f_val is not None else "-",
        delta=f"{f_val - b_val:+{fmt}}{suffix}" if (b_val is not None and f_val is not None) else "-",
    )


def score_sample(ref: str, pred: str) -> dict[str, Any]:
    rouge_l = _ROUGE.score(ref, pred)["rougeL"].fmeasure
    ref_nums, pred_nums = set(_NUM_RE.findall(ref)), set(_NUM_RE.findall(pred))
    num_match = (len(ref_nums & pred_nums) / len(ref_nums)) if ref_nums else 1.0
    ref_words = {w for w in _WORD_RE.findall(ref.lower()) if w not in _STOPWORDS}
    kw_recall = (len(ref_words & set(_WORD_RE.findall(pred.lower()))) / len(ref_words)) if ref_words else 1.0
    relevance = 1.0 + 4.0 * (0.5 * kw_recall + 0.3 * rouge_l + 0.2 * num_match)
    return {"rougeL": rouge_l, "relevance": relevance, "num_match": num_match, "has_nums": bool(ref_nums)}


def classify_error(ref: str, pred: str, info: dict[str, Any]) -> str:
    if info["rougeL"] >= 0.35 and info["relevance"] >= 3.0:
        return "Accurate / On-target"
    if info["has_nums"] and info["num_match"] < 1.0:
        return "Missing numeric/unit precision"
    pred_len, ref_len = len(pred.split()), max(len(ref.split()), 1)
    if pred_len < 5 or pred_len < 0.4 * ref_len:
        return "Too brief / incomplete"
    if pred_len > 2.5 * ref_len and info["rougeL"] < 0.25:
        return "Over-verbose / off-topic"
    return "Partial / low phrasing overlap"


def classify_judge_error(info: dict[str, Any], scores: dict[str, Any]) -> str:
    rel, acc, comp, ov = float(scores.get("relevance", 0)), float(scores.get("accuracy", 0)), float(scores.get("completeness", 0)), float(scores.get("overall", 0))
    if ov >= 7.5 and acc >= 4.0 and rel >= 4.0:
        return "Accurate / On-target"
    if info["has_nums"] and info["num_match"] < 1.0 and acc < 4.5:
        return "Missing numeric/unit precision"
    if acc < 3.0:
        return "Factual error / hallucination"
    return "Too brief / incomplete" if comp < 3.5 else "Partially accurate"


def _row_pair_fields(b_row: dict[str, Any], f_row: dict[str, Any]) -> tuple[str, str, str]:
    gt = str(b_row.get("ground_truth") or b_row.get("reference_answer") or b_row.get("reference") or "")
    b_ans = str(b_row.get("base_answer") or b_row.get("base_prediction") or b_row.get("prediction") or "")
    f_ans = str(f_row.get("finetuned_answer") or f_row.get("fine_tuned_answer") or f_row.get("finetuned_prediction") or f_row.get("prediction") or "")
    return gt, b_ans, f_ans


def _build_error_summary(rows: list[dict[str, Any]], use_judge: bool = False) -> ErrorAnalysisSummary:
    counts: Counter[str] = Counter()
    examples: list[ErrorExample] = []
    for idx, r in enumerate(rows):
        gt, b_ans, f_ans = _row_pair_fields(r, r)
        info = score_sample(gt, f_ans)
        f_sc = r.get("fine_tuned_scores", {}) if use_judge else {}
        cat = classify_judge_error(info, f_sc) if f_sc else classify_error(gt, f_ans, info)
        counts[cat] += 1
        examples.append(
            ErrorExample(
                index=idx,
                question=str(r.get("question", "")),
                ground_truth=gt,
                base_answer=b_ans,
                fine_tuned_answer=f_ans,
                rougeL=round(info["rougeL"], 4),
                relevance_score=round(float(f_sc.get("relevance", info["relevance"])), 2),
                overall_score=float(f_sc["overall"]) if use_judge and "overall" in f_sc else None,
                category=cat,
                judge_winner=str(r.get("winner", "")) if use_judge else None,
                judge_reason=str(r.get("reason", "")) if use_judge else None,
            )
        )
    total = max(len(rows), 1)
    categories = [ErrorCategoryRow(category=c, count=cnt, share_pct=f"{100.0 * cnt / total:.1f}%") for c, cnt in counts.most_common()]
    lowest = sorted(examples, key=lambda x: ((x.overall_score or 0.0) if use_judge else 0.0, x.relevance_score, x.rougeL))[:10]
    return ErrorAnalysisSummary(categories=categories, lowest_examples=lowest)


def compute_corpus_metrics_and_errors(base_rows: list[dict[str, Any]], ft_rows: list[dict[str, Any]]) -> tuple[list[MetricRow], ErrorAnalysisSummary]:
    paired = [{**b, **f} for b, f in zip(base_rows, ft_rows)]
    refs, base_preds, ft_preds = zip(*(_row_pair_fields(b, f) for b, f in zip(base_rows, ft_rows))) if paired else ((), (), ())
    n = max(len(refs), 1)

    b_scores = [score_sample(r, p) for r, p in zip(refs, base_preds)]
    f_scores = [score_sample(r, p) for r, p in zip(refs, ft_preds)]
    b_bleu = sacrebleu.corpus_bleu(list(base_preds), [list(refs)]).score / 100.0 if refs else 0.0
    f_bleu = sacrebleu.corpus_bleu(list(ft_preds), [list(refs)]).score / 100.0 if refs else 0.0

    metrics = [
        _fmt_row("BLEU", b_bleu, f_bleu, ".4f"),
        _fmt_row("ROUGE-L", sum(x["rougeL"] for x in b_scores) / n, sum(x["rougeL"] for x in f_scores) / n, ".4f"),
        _fmt_row("Relevance (1-5)", sum(x["relevance"] for x in b_scores) / n, sum(x["relevance"] for x in f_scores) / n, ".2f"),
    ]
    return metrics, _build_error_summary(paired, use_judge=False)


def judge_single_with_llm(question: str, ref: str | None, base_pred: str | None, ft_pred: str | None) -> tuple[dict[str, float] | None, dict[str, float] | None, str | None, str | None]:
    endpoints = load_endpoints(PROJECT_ROOT / "endpoints.json")
    is_compare = base_pred is not None and ft_pred is not None
    if not endpoints or (not ref and not is_compare):
        return None, None, None, None

    ref_text = ref or "(not provided - evaluate technical domain accuracy, clarity, and absence of hallucination directly)"
    prompt = (
        "You are an expert oil & gas methane engineering evaluator grading two AI responses "
        "(Base vs. Fine-Tuned).\n\n"
        "EVALUATION PRINCIPLES:\n"
        "- Compare SEMANTIC MEANING, conceptual equivalence, and engineering logic — NEVER grade by word-for-word or n-gram overlap.\n"
        "- Reward concise, valid paraphrases using different wording or synonyms if the technical meaning, rule, or numerical relationship is identical to Ground Truth.\n"
        "- Do NOT reward verbosity; penalize keyword-stuffed filler and fabricated numbers, units, formulas, or claims.\n\n"
        "DETAILED SCORING RUBRIC:\n"
        "1. relevance (1 to 5) — Meaning Alignment & Question Focus:\n"
        "   - 5: Captures the exact core meaning of Ground Truth and directly answers every part of the question.\n"
        "   - 4: Captures the main intended meaning accurately with slight missing nuance or extra detail.\n"
        "   - 3: Partially relevant; conveys only part of Ground Truth's meaning or misses key focus.\n"
        "   - 2: Weakly related; touches the broad topic but fails to answer the specific question.\n"
        "   - 1: Completely off-topic, generic filler, or contradicts the intent of the question.\n\n"
        "2. accuracy (1 to 5) — Factual, Numeric & Engineering Precision:\n"
        "   - 5: 100% factually sound; all numbers, ranges, units, equations, and technical rules match Ground Truth with zero hallucinations.\n"
        "   - 4: Technically accurate concept and rules with only negligible rounding or wording differences.\n"
        "   - 3: Core idea is mostly right, but has a noticeable numeric/unit slip, missing condition, or minor inaccuracy.\n"
        "   - 2: Major technical misconception, wrong threshold/formula, or mixes truth with fabricated claims.\n"
        "   - 1: Factually wrong or confidently hallucinates invented values, standards, or procedures.\n\n"
        "3. overall (1 to 10) — Holistic Answer Quality (Combining Meaning, Accuracy & Conciseness):\n"
        "   - 9-10: Semantically equivalent to Ground Truth, factually exact, concise, zero hallucinations.\n"
        "   - 7-8: Strong, trustworthy engineering answer with minor omissions or slight verbosity.\n"
        "   - 5-6: Partially helpful domain answer, missing critical precision or clarity.\n"
        "   - 3-4: Mostly inaccurate, incomplete, or heavily padded with irrelevant claims.\n"
        "   - 1-2: Completely incorrect, off-topic, or pure hallucination.\n\n"
        "VERDICT RULES:\n"
        "- winner: Pick 'fine_tuned' or 'base' based on higher meaning fidelity, accuracy, and fewer hallucinations ('tie' only if essentially equal).\n"
        "- reason: Write 1 concise, concrete sentence explaining specifically what meaning/facts matched or what error/hallucination occurred.\n\n"
        'Return ONLY valid JSON: {"base": {"relevance": 1-5, "accuracy": 1-5, "overall": 1-10}, '
        '"fine_tuned": {"relevance": 1-5, "accuracy": 1-5, "overall": 1-10}, '
        '"winner": "base|fine_tuned|tie", "reason": "<one specific sentence>"}\n\n'
        f"QUESTION:\n{question}\n\nGROUND TRUTH:\n{ref_text}\n\n"
        f"BASE RESPONSE:\n{base_pred or '(not evaluated)'}\n\nFINE-TUNED RESPONSE:\n{ft_pred or '(not evaluated)'}"
    )

    for ep in endpoints[:2]:
        try:
            client = OpenAI(api_key=ep.api_key, base_url=ep.base_url, timeout=8.0)
            kwargs: dict[str, Any] = {"model": ep.model, "temperature": 0.1, "max_tokens": 350, "messages": [{"role": "user", "content": prompt}]}
            if "qwen" in ep.model.lower():
                kwargs["reasoning_effort"] = "none"
            elif "gpt-oss" in ep.model.lower():
                kwargs["reasoning_effort"] = "low"

            parsed = extract_json(client.chat.completions.create(**kwargs).choices[0].message.content or "")
            if isinstance(parsed, dict):
                def _pick(key: str) -> dict[str, float] | None:
                    raw = parsed.get(key)
                    if not isinstance(raw, dict):
                        return None
                    return {k: min(max(float(raw.get(k, 1.0)), 1.0), 10.0 if k == "overall" else 5.0) for k in ("relevance", "accuracy", "overall")}

                w = str(parsed.get("winner", "")).strip().lower()
                winner = w if (is_compare and w in ("base", "fine_tuned", "tie")) else None
                reason = str(parsed.get("reason", "")).strip() or None if is_compare else None
                return (_pick("base") if base_pred is not None else None), (_pick("fine_tuned") if ft_pred is not None else None), winner, reason
        except Exception:
            continue
    return None, None, None, None


def evaluate_turn_outputs(question: str, ref: str | None, base_pred: str | None, ft_pred: str | None, use_llm_judge: bool = False) -> tuple[list[MetricRow] | None, str | None, str | None]:
    j_base, j_ft, winner, reason = judge_single_with_llm(question, ref, base_pred, ft_pred) if use_llm_judge else (None, None, None, None)

    def _collect(pred: str | None, judged: dict[str, float] | None) -> dict[str, tuple[float, str]]:
        if pred is None:
            return {}
        out: dict[str, tuple[float, str]] = {}
        if ref:
            info = score_sample(ref, pred)
            out.update({"BLEU": (sacrebleu.sentence_bleu(pred, [ref]).score / 100.0, ".4f"), "ROUGE-L": (info["rougeL"], ".4f"), "Relevance (1-5)": (info["relevance"], ".2f")})
        if judged:
            out.update({"Relevance (1-5)": (judged["relevance"], ".2f"), "Accuracy (1-5)": (judged["accuracy"], ".2f"), "Overall Score (1-10)": (judged["overall"], ".2f")})
        return out

    b_vals, f_vals = _collect(base_pred, j_base), _collect(ft_pred, j_ft)
    rows = [
        _fmt_row(name, b_vals[name][0] if name in b_vals else None, f_vals[name][0] if name in f_vals else None, (b_vals.get(name) or f_vals[name])[1])
        for name in ("BLEU", "ROUGE-L", "Relevance (1-5)", "Accuracy (1-5)", "Overall Score (1-10)")
        if name in b_vals or name in f_vals
    ]
    return (rows or None), winner, reason


def build_single_metrics(ref: str, base_pred: str | None, ft_pred: str | None, question: str = "", use_llm_judge: bool = False) -> list[MetricRow]:
    rows, _, _ = evaluate_turn_outputs(question, ref, base_pred, ft_pred, use_llm_judge=use_llm_judge)
    return rows or []


def _tokens(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(normalize_question(text)) if w not in _STOPWORDS}


def find_test_reference(question: str, overlap_threshold: float = 0.70) -> str | None:
    target = question.strip()
    if not target:
        return None
    if not _REF_CACHE.get("ready"):
        token_sets, refs, by_norm = [], [], {}

        def _add(q_raw: str, ref_raw: str) -> None:
            q, ref, norm = q_raw.strip(), ref_raw.strip(), normalize_question(q_raw)
            if q and ref and norm and norm not in by_norm:
                by_norm[norm] = ref
                token_sets.append(_tokens(q))
                refs.append(ref)

        if eval_q := find_eval_file("eval_questions_100.json"):
            for row in read_json_rows(eval_q):
                _add(str(row.get("question", "")), str(row.get("ground_truth") or row.get("reference_answer") or ""))
        if (test_path := STAGE_FILES.get("test")) and test_path.exists():
            for row in read_jsonl(test_path):
                msgs = row.get("messages", [])
                _add(str(next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")), str(next((m.get("content", "") for m in msgs if m.get("role") == "assistant"), "")))
        _REF_CACHE.update({"ready": True, "token_sets": token_sets, "refs": refs, "by_norm": by_norm})

    norm = normalize_question(target)
    if norm in _REF_CACHE["by_norm"]:
        return _REF_CACHE["by_norm"][norm]

    q_tok = _tokens(target)
    if not q_tok:
        return None
    best_score, best_ref = 0.0, None
    for cand_tok, cand_ref in zip(_REF_CACHE["token_sets"], _REF_CACHE["refs"]):
        if cand_tok and (score := len(q_tok & cand_tok) / len(q_tok | cand_tok)) > best_score:
            best_score, best_ref = score, cand_ref
    return best_ref if best_score >= overlap_threshold else None


def build_judge_benchmark_response(judge_path: Path, index: int, base_path: Path | None, ft_path: Path | None, training_history: list[dict[str, Any]]) -> BenchmarkResponse:
    report = json.loads(judge_path.read_text(encoding="utf-8"))
    results = report.get("results", [])
    total = len(results)
    if total == 0:
        raise HTTPException(status_code=404, detail="LLM judge report has zero samples.")
    if index >= total:
        raise HTTPException(status_code=400, detail=f"Index {index} out of range (total={total}).")

    summary = report.get("summary", {})
    b_avg, f_avg, wins = summary.get("base", {}), summary.get("fine_tuned", {}), summary.get("win_counts", {})
    lex_map = {r.metric: r for r in compute_corpus_metrics_and_errors(results, results)[0]}

    corpus_metrics = [
        lex_map["BLEU"],
        lex_map["ROUGE-L"],
        _fmt_row("Relevance (1-5)", float(b_avg.get("relevance", 0)), float(f_avg.get("relevance", 0))),
        _fmt_row("Overall Score (1-10)", float(b_avg.get("overall", 0)), float(f_avg.get("overall", 0))),
        _fmt_row("Accuracy (1-5)", float(b_avg.get("accuracy", 0)), float(f_avg.get("accuracy", 0))),
        _fmt_row("Judge Win Rate (%)", 100.0 * int(wins.get("base", 0)) / total, 100.0 * int(wins.get("fine_tuned", 0)) / total, ".1f", "%"),
    ]

    item = results[index]
    b_sc, f_sc = item.get("base_scores", {}), item.get("fine_tuned_scores", {})
    gt, b_ans, f_ans = _row_pair_fields(item, item)
    s_lex = {r.metric: r for r in build_single_metrics(gt, b_ans, f_ans)}
    sample_metrics = [
        s_lex["BLEU"],
        s_lex["ROUGE-L"],
        *[_fmt_row(lbl, float(b_sc.get(k, 0)), float(f_sc.get(k, 0))) for k, lbl in (("relevance", "Relevance (1-5)"), ("overall", "Overall Score (1-10)"), ("accuracy", "Accuracy (1-5)"), ("completeness", "Completeness (1-5)"))],
    ]
    sample = BenchmarkSample(index=index, question=str(item.get("question", "")), ground_truth=gt, base_answer=b_ans, fine_tuned_answer=f_ans, sample_metrics=sample_metrics, judge_winner=str(item.get("winner", "")), judge_reason=str(item.get("reason", "")))

    return BenchmarkResponse(
        eval_files_found=True,
        total_samples=total,
        baseline_file=str(base_path or judge_path),
        finetuned_file=str(ft_path or judge_path),
        judge_used=True,
        judge_models=list(report.get("judge_models", [])),
        win_counts={str(k): int(v) for k, v in wins.items()},
        metrics=corpus_metrics,
        sample=sample,
        training_history=training_history,
        error_analysis=_build_error_summary(results, use_judge=True),
    )


def get_benchmark_response(index: int) -> BenchmarkResponse:
    judge_path, base_path, ft_path, hist_path = find_eval_file("llm_judge_report.json"), find_eval_file("base_answers_100.json"), find_eval_file("finetuned_answers_100.json"), find_eval_file("training_history.json")
    raw_hist = json.loads(hist_path.read_text(encoding="utf-8")) if hist_path else []
    history = raw_hist if isinstance(raw_hist, list) else []

    if judge_path:
        return build_judge_benchmark_response(judge_path, index, base_path, ft_path, history)

    if not base_path or not ft_path:
        fallback = [MetricRow(metric=m, base_model="Not recorded", fine_tuned_model="Not recorded", delta="Not recorded") for m in ("BLEU", "ROUGE-L", "Relevance (1-5)", "Overall Score (1-10)")]
        return BenchmarkResponse(eval_files_found=False, total_samples=0, baseline_file=None, finetuned_file=None, metrics=fallback, sample=None, training_history=history, error_analysis=None)

    base_rows, ft_rows = read_json_rows(base_path), read_json_rows(ft_path)
    total = min(len(base_rows), len(ft_rows))
    if total == 0:
        raise HTTPException(status_code=404, detail="Evaluation output files are empty.")
    if index >= total:
        raise HTTPException(status_code=400, detail=f"Index {index} out of range (total={total}).")

    corpus_metrics, error_analysis = compute_corpus_metrics_and_errors(base_rows[:total], ft_rows[:total])
    gt, b_ans, f_ans = _row_pair_fields(base_rows[index], ft_rows[index])
    sample = BenchmarkSample(index=index, question=str(base_rows[index].get("question", "")), ground_truth=gt, base_answer=b_ans, fine_tuned_answer=f_ans, sample_metrics=build_single_metrics(gt, b_ans, f_ans))
    return BenchmarkResponse(eval_files_found=True, total_samples=total, baseline_file=str(base_path), finetuned_file=str(ft_path), metrics=corpus_metrics, sample=sample, training_history=history, error_analysis=error_analysis)
