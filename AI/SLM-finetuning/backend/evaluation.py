"""Evaluation metrics, semantic reference matching, LLM judge scoring, and benchmark builders."""

from collections import Counter
import json
from pathlib import Path
import re
from typing import Any

from fastapi import HTTPException
from openai import OpenAI
from rouge_score import rouge_scorer
import sacrebleu

from backend.config import (
    PROJECT_ROOT,
    STAGE_FILES,
    find_eval_file,
    load_json_or_jsonl,
    load_jsonl,
)
from backend.schemas import (
    BenchmarkResponse,
    BenchmarkSample,
    ErrorAnalysisSummary,
    ErrorCategoryRow,
    ErrorExample,
    MetricRow,
)
from src.core.config import load_endpoints
from src.core.io_utils import normalize_question
from src.core.llm_client import extract_json
from src.core.semantic_eval import get_embedder, score_semantic_pairs, score_single_semantic

_STOPWORDS = {
    "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
    "can", "into", "such", "when", "what", "which", "their", "they", "have",
    "has", "not", "also", "used", "using", "between", "under", "than", "more",
}
_NUM_RE = re.compile(r"\d+(?:\.\d+)?%?")
_WORD_RE = re.compile(r"[a-z0-9]{3,}")
_ROUGE_SCORER = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
_REF_INDEX_CACHE: dict[str, Any] = {}


def score_sample(
    ref: str,
    pred: str,
    semantic_pair: tuple[float, float] | None = None,
    use_embeddings: bool = True,
) -> dict[str, Any]:
    """Compute ROUGE, numeric match, and embedding semantic similarity / relevance for one answer."""
    rouge = _ROUGE_SCORER.score(ref, pred)
    rouge_l = rouge["rougeL"].fmeasure
    ref_nums = set(_NUM_RE.findall(ref))
    pred_nums = set(_NUM_RE.findall(pred))
    num_match = (len(ref_nums & pred_nums) / len(ref_nums)) if ref_nums else 1.0

    sem = semantic_pair if semantic_pair is not None else (score_single_semantic(ref, pred) if use_embeddings else None)
    if sem is not None:
        semantic_sim, relevance = sem
    else:
        ref_words = {w for w in _WORD_RE.findall(ref.lower()) if w not in _STOPWORDS}
        pred_words = set(_WORD_RE.findall(pred.lower()))
        kw_recall = (len(ref_words & pred_words) / len(ref_words)) if ref_words else 1.0
        semantic_sim = None
        relevance = 1.0 + 4.0 * (0.5 * kw_recall + 0.3 * rouge_l + 0.2 * num_match)

    return {
        "rouge1": rouge["rouge1"].fmeasure,
        "rouge2": rouge["rouge2"].fmeasure,
        "rougeL": rouge_l,
        "semantic_sim": semantic_sim,
        "relevance": relevance,
        "num_match": num_match,
        "has_nums": bool(ref_nums),
    }


def classify_error(ref: str, pred: str, info: dict[str, Any]) -> str:
    """Categorize answer quality heuristically from lexical metrics and length."""
    if info["rougeL"] >= 0.35 and info["relevance"] >= 3.0:
        return "Accurate / On-target"
    if info["has_nums"] and info["num_match"] < 1.0:
        return "Missing numeric/unit precision"
    pred_len = len(pred.split())
    ref_len = max(len(ref.split()), 1)
    if pred_len < 5 or pred_len < 0.4 * ref_len:
        return "Too brief / incomplete"
    if pred_len > 2.5 * ref_len and info["rougeL"] < 0.25:
        return "Over-verbose / off-topic"
    return "Partial / low phrasing overlap"


def classify_judge_error(info: dict[str, Any], scores: dict[str, Any]) -> str:
    """Classify answer quality purely by Judge LLM semantic scores rather than lexical overlap."""
    rel = float(scores.get("relevance", 0.0))
    acc = float(scores.get("accuracy", 0.0))
    comp = float(scores.get("completeness", 0.0))
    ov = float(scores.get("overall", 0.0))
    if ov >= 7.5 and acc >= 4.0 and rel >= 4.0:
        return "Accurate / On-target"
    if info["has_nums"] and info["num_match"] < 1.0 and acc < 4.5:
        return "Missing numeric/unit precision"
    if acc < 3.0:
        return "Factual error / hallucination"
    if comp < 3.5:
        return "Too brief / incomplete"
    return "Partially accurate"


def compute_corpus_metrics_and_errors(
    base_rows: list[dict[str, Any]],
    ft_rows: list[dict[str, Any]],
    use_embeddings: bool = True,
) -> tuple[list[MetricRow], ErrorAnalysisSummary]:
    """Aggregate corpus-level BLEU/ROUGE/relevance metrics and error analysis across eval rows."""
    refs: list[str] = []
    base_preds: list[str] = []
    ft_preds: list[str] = []
    for b_row, f_row in zip(base_rows, ft_rows):
        refs.append(
            str(
                b_row.get("reference_answer")
                or b_row.get("ground_truth")
                or b_row.get("reference")
                or ""
            )
        )
        base_preds.append(
            str(
                b_row.get("base_prediction")
                or b_row.get("base_answer")
                or b_row.get("prediction")
                or ""
            )
        )
        ft_preds.append(
            str(
                f_row.get("finetuned_prediction")
                or f_row.get("finetuned_answer")
                or f_row.get("fine_tuned_answer")
                or f_row.get("prediction")
                or ""
            )
        )

    b_sem_list = score_semantic_pairs(refs, base_preds) if use_embeddings else None
    f_sem_list = score_semantic_pairs(refs, ft_preds) if use_embeddings else None

    base_totals = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0, "relevance": 0.0}
    ft_totals = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0, "relevance": 0.0}
    category_counts: Counter[str] = Counter()
    scored_rows: list[ErrorExample] = []

    for idx, (b_row, ref, b_pred, f_pred) in enumerate(zip(base_rows, refs, base_preds, ft_preds)):
        b_pair = b_sem_list[idx] if b_sem_list else None
        f_pair = f_sem_list[idx] if f_sem_list else None
        b_info = score_sample(ref, b_pred, semantic_pair=b_pair, use_embeddings=use_embeddings)
        f_info = score_sample(ref, f_pred, semantic_pair=f_pair, use_embeddings=use_embeddings)
        for key in base_totals:
            base_totals[key] += b_info[key]
            ft_totals[key] += f_info[key]

        cat = classify_error(ref, f_pred, f_info)
        category_counts[cat] += 1
        scored_rows.append(
            ErrorExample(
                index=idx,
                question=str(b_row.get("question", "")),
                ground_truth=ref,
                base_answer=b_pred,
                fine_tuned_answer=f_pred,
                rougeL=round(f_info["rougeL"], 4),
                relevance_score=round(f_info["relevance"], 2),
                category=cat,
            )
        )

    n = max(len(refs), 1)
    base_bleu = sacrebleu.corpus_bleu(base_preds, [refs]).score / 100.0 if refs else 0.0
    ft_bleu = sacrebleu.corpus_bleu(ft_preds, [refs]).score / 100.0 if refs else 0.0

    metric_rows = [
        MetricRow(
            metric="BLEU",
            base_model=f"{base_bleu:.4f}",
            fine_tuned_model=f"{ft_bleu:.4f}",
            delta=f"{ft_bleu - base_bleu:+.4f}",
        ),
        MetricRow(
            metric="ROUGE-L",
            base_model=f"{base_totals['rougeL'] / n:.4f}",
            fine_tuned_model=f"{ft_totals['rougeL'] / n:.4f}",
            delta=f"{(ft_totals['rougeL'] - base_totals['rougeL']) / n:+.4f}",
        ),
        MetricRow(
            metric="Relevance (1-5)",
            base_model=f"{base_totals['relevance'] / n:.2f}",
            fine_tuned_model=f"{ft_totals['relevance'] / n:.2f}",
            delta=f"{(ft_totals['relevance'] - base_totals['relevance']) / n:+.2f}",
        ),
    ]

    categories = [
        ErrorCategoryRow(
            category=cat,
            count=cnt,
            share_pct=f"{(100.0 * cnt / n):.1f}%",
        )
        for cat, cnt in category_counts.most_common()
    ]
    lowest = sorted(scored_rows, key=lambda x: (x.relevance_score, x.rougeL))[:10]
    return metric_rows, ErrorAnalysisSummary(categories=categories, lowest_examples=lowest)


def judge_single_with_llm(
    question: str,
    ref: str | None,
    base_pred: str | None,
    ft_pred: str | None,
) -> tuple[dict[str, float] | None, dict[str, float] | None, str | None, str | None]:
    """Score live responses via configured Judge LLM; returns (base, ft, winner, reason)."""
    endpoints = load_endpoints(PROJECT_ROOT / "endpoints.json")
    is_compare = base_pred is not None and ft_pred is not None
    if not endpoints or (not ref and not is_compare):
        return None, None, None, None

    if ref:
        prompt = (
            "Grade by SEMANTIC MEANING and engineering correctness against GROUND TRUTH "
            "(NOT keyword overlap). Reward paraphrases with the same meaning; penalize hallucinations.\n"
            "Return ONLY valid JSON: "
            '{"base": {"relevance": 1-5, "accuracy": 1-5, "overall": 1-10}, '
            '"fine_tuned": {"relevance": 1-5, "accuracy": 1-5, "overall": 1-10}, '
            '"winner": "base|fine_tuned|tie", "reason": "<one concise sentence>"}\n\n'
            f"QUESTION:\n{question}\n\n"
            f"GROUND TRUTH:\n{ref}\n\n"
            f"BASE RESPONSE:\n{base_pred or '(not evaluated)'}\n\n"
            f"FINE-TUNED RESPONSE:\n{ft_pred or '(not evaluated)'}"
        )
    else:
        prompt = (
            "Compare the Base and Fine-Tuned domain assistant responses by domain relevance, "
            "factual coherence, clarity, and absence of hallucination (no ground truth provided).\n"
            "Return ONLY valid JSON: "
            '{"base": {"relevance": 1-5, "accuracy": 1-5, "overall": 1-10}, '
            '"fine_tuned": {"relevance": 1-5, "accuracy": 1-5, "overall": 1-10}, '
            '"winner": "base|fine_tuned|tie", "reason": "<one concise sentence>"}\n\n'
            f"QUESTION:\n{question}\n\n"
            f"BASE RESPONSE:\n{base_pred}\n\n"
            f"FINE-TUNED RESPONSE:\n{ft_pred}"
        )

    for ep in endpoints[:2]:
        try:
            client = OpenAI(api_key=ep.api_key, base_url=ep.base_url, timeout=8.0)
            kwargs: dict[str, Any] = {
                "model": ep.model,
                "temperature": 0.1,
                "max_tokens": 350,
                "messages": [{"role": "user", "content": prompt}],
            }
            if "qwen" in ep.model.lower():
                kwargs["reasoning_effort"] = "none"
            elif "gpt-oss" in ep.model.lower():
                kwargs["reasoning_effort"] = "low"
            resp = client.chat.completions.create(**kwargs)
            parsed = extract_json(resp.choices[0].message.content or "")
            if isinstance(parsed, dict):
                def _pick(key: str) -> dict[str, float] | None:
                    raw = parsed.get(key)
                    if not isinstance(raw, dict):
                        return None
                    return {
                        "relevance": min(max(float(raw.get("relevance", 1.0)), 1.0), 5.0),
                        "accuracy": min(max(float(raw.get("accuracy", 1.0)), 1.0), 5.0),
                        "overall": min(max(float(raw.get("overall", 1.0)), 1.0), 10.0),
                    }

                winner_raw = str(parsed.get("winner", "")).strip().lower()
                winner = winner_raw if (is_compare and winner_raw in ("base", "fine_tuned", "tie")) else None
                reason_raw = str(parsed.get("reason", "")).strip()
                reason = reason_raw if (is_compare and reason_raw) else None
                return (
                    (_pick("base") if base_pred is not None else None),
                    (_pick("fine_tuned") if ft_pred is not None else None),
                    winner,
                    reason,
                )
        except Exception:
            continue
    return None, None, None, None


def evaluate_turn_outputs(
    question: str,
    ref: str | None,
    base_pred: str | None,
    ft_pred: str | None,
    use_llm_judge: bool = False,
) -> tuple[list[MetricRow] | None, str | None, str | None]:
    """Compute per-turn lexical, embedding, and Judge metrics plus compare winner/reason."""
    judge_base, judge_ft, judge_winner, judge_reason = (
        judge_single_with_llm(question, ref, base_pred, ft_pred)
        if use_llm_judge
        else (None, None, None, None)
    )

    def _extract_scores(pred: str, judged: dict[str, float] | None) -> dict[str, tuple[float, str]]:
        out: dict[str, tuple[float, str]] = {}
        if ref:
            info = score_sample(ref, pred, use_embeddings=True)
            bleu = sacrebleu.sentence_bleu(pred, [ref]).score / 100.0
            out.update(
                {
                    "BLEU": (bleu, ".4f"),
                    "ROUGE-L": (info["rougeL"], ".4f"),
                    "Relevance (1-5)": (info["relevance"], ".2f"),
                }
            )
        if judged:
            if "Relevance (1-5)" not in out:
                out["Relevance (1-5)"] = (judged["relevance"], ".2f")
            out["Accuracy (1-5)"] = (judged["accuracy"], ".2f")
            out["Overall Score (1-10)"] = (judged["overall"], ".2f")
        return out

    base_vals = _extract_scores(base_pred, judge_base) if base_pred is not None else None
    ft_vals = _extract_scores(ft_pred, judge_ft) if ft_pred is not None else None

    candidate_order = [
        "BLEU",
        "ROUGE-L",
        "Relevance (1-5)",
        "Accuracy (1-5)",
        "Overall Score (1-10)",
    ]
    rows: list[MetricRow] = []
    for name in candidate_order:
        if not ((base_vals and name in base_vals) or (ft_vals and name in ft_vals)):
            continue
        b_entry = base_vals.get(name) if base_vals else None
        f_entry = ft_vals.get(name) if ft_vals else None
        base_str = f"{b_entry[0]:{b_entry[1]}}" if b_entry else "-"
        ft_str = f"{f_entry[0]:{f_entry[1]}}" if f_entry else "-"
        delta_str = (
            f"{f_entry[0] - b_entry[0]:+{b_entry[1]}}"
            if (b_entry and f_entry)
            else "-"
        )
        rows.append(
            MetricRow(
                metric=name,
                base_model=base_str,
                fine_tuned_model=ft_str,
                delta=delta_str,
            )
        )
    return (rows or None), judge_winner, judge_reason


def build_single_metrics(
    ref: str,
    base_pred: str | None,
    ft_pred: str | None,
    question: str = "",
    use_llm_judge: bool = False,
) -> list[MetricRow]:
    """Return formatted MetricRow entries for one reference-backed sample."""
    rows, _, _ = evaluate_turn_outputs(question, ref, base_pred, ft_pred, use_llm_judge=use_llm_judge)
    return rows or []


def _get_reference_index() -> dict[str, Any]:
    """Load and cache normalized + embedding index over eval_questions_100.json and test.jsonl."""
    if _REF_INDEX_CACHE.get("ready"):
        return _REF_INDEX_CACHE

    questions: list[str] = []
    refs: list[str] = []
    by_norm: dict[str, str] = {}

    def _add_pair(q_raw: str, ref_raw: str) -> None:
        q = q_raw.strip()
        ref = ref_raw.strip()
        norm_q = normalize_question(q)
        if not q or not ref or not norm_q:
            return
        if norm_q not in by_norm:
            by_norm[norm_q] = ref
            questions.append(q)
            refs.append(ref)

    eval_q_path = find_eval_file("eval_questions_100.json")
    if eval_q_path:
        for row in load_json_or_jsonl(eval_q_path):
            _add_pair(
                str(row.get("question", "")),
                str(row.get("ground_truth") or row.get("reference_answer") or ""),
            )

    test_path = STAGE_FILES.get("test")
    if test_path and test_path.exists():
        for row in load_jsonl(test_path):
            msgs = row.get("messages", [])
            user_msg = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
            asst_msg = next((m.get("content", "") for m in msgs if m.get("role") == "assistant"), "")
            _add_pair(str(user_msg), str(asst_msg))

    _REF_INDEX_CACHE.update(
        {
            "ready": True,
            "questions": questions,
            "refs": refs,
            "by_norm": by_norm,
            "embeddings": None,
        }
    )
    return _REF_INDEX_CACHE


def find_test_reference(question: str, sem_threshold: float = 0.85) -> str | None:
    """Match a question strictly post-generation against eval ground truth for scoring only."""
    target = question.strip()
    if not target:
        return None
    idx = _get_reference_index()
    norm_target = normalize_question(target)
    if norm_target and norm_target in idx["by_norm"]:
        return idx["by_norm"][norm_target]

    questions: list[str] = idx["questions"]
    if not questions:
        return None
    embedder = get_embedder()
    if embedder is None:
        return None

    if idx["embeddings"] is None:
        idx["embeddings"] = embedder.encode(
            questions,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
    q_vec = embedder.encode([target], normalize_embeddings=True, show_progress_bar=False)[0]
    sims = (idx["embeddings"] @ q_vec).tolist()
    best_i = max(range(len(sims)), key=lambda i: sims[i])
    if float(sims[best_i]) >= sem_threshold:
        return idx["refs"][best_i]
    return None


def build_judge_benchmark_response(
    judge_path: Path,
    index: int,
    base_path: Path | None,
    ft_path: Path | None,
    training_history: list[dict[str, Any]],
) -> BenchmarkResponse:
    """Assemble BenchmarkResponse from a precomputed Separate LLM Judge report."""
    report = json.loads(judge_path.read_text(encoding="utf-8"))
    results = report.get("results", [])
    total = len(results)
    if total == 0:
        raise HTTPException(status_code=404, detail="LLM judge report has zero samples.")
    if index >= total:
        raise HTTPException(status_code=400, detail=f"Index {index} out of range (total={total}).")

    summary = report.get("summary", {})
    base_avg = summary.get("base", {})
    ft_avg = summary.get("fine_tuned", {})
    deltas = summary.get("delta", {})
    win_counts = summary.get("win_counts", {})

    def _judge_row(key: str, label: str, fmt: str = ".2f") -> MetricRow:
        b = float(base_avg.get(key, 0.0))
        f = float(ft_avg.get(key, 0.0))
        d = float(deltas.get(key, f - b))
        return MetricRow(
            metric=label,
            base_model=f"{b:{fmt}}",
            fine_tuned_model=f"{f:{fmt}}",
            delta=f"{d:+{fmt}}",
        )

    lexical_metrics, _ = compute_corpus_metrics_and_errors(results, results, use_embeddings=False)
    lexical_by_name = {row.metric: row for row in lexical_metrics}

    ft_wins = int(win_counts.get("fine_tuned", 0))
    base_wins = int(win_counts.get("base", 0))
    ft_rate = 100.0 * ft_wins / total
    base_rate = 100.0 * base_wins / total

    sem_summary = summary.get("semantic")
    corpus_metrics = [
        lexical_by_name["BLEU"],
        lexical_by_name["ROUGE-L"],
    ]
    if isinstance(sem_summary, dict):
        sb = sem_summary.get("base", {})
        sf = sem_summary.get("fine_tuned", {})
        sd = sem_summary.get("delta", {})
        corpus_metrics.append(
            MetricRow(
                metric="Relevance (1-5)",
                base_model=f"{float(sb.get('relevance', 0.0)):.2f}",
                fine_tuned_model=f"{float(sf.get('relevance', 0.0)):.2f}",
                delta=f"{float(sd.get('relevance', 0.0)):+.2f}",
            )
        )
    else:
        corpus_metrics.append(_judge_row("relevance", "Relevance (1-5)"))

    corpus_metrics.extend([
        _judge_row("overall", "Overall Score (1-10)"),
        _judge_row("accuracy", "Accuracy (1-5)"),
        MetricRow(
            metric="Judge Win Rate (%)",
            base_model=f"{base_rate:.1f}%",
            fine_tuned_model=f"{ft_rate:.1f}%",
            delta=f"{ft_rate - base_rate:+.1f}%",
        ),
    ])

    item = results[index]
    b_sc = item.get("base_scores", {})
    f_sc = item.get("fine_tuned_scores", {})
    b_sem = item.get("base_semantic")
    f_sem = item.get("fine_tuned_semantic")
    sample_gt = str(item.get("ground_truth", ""))
    sample_base = str(item.get("base_answer", ""))
    sample_ft = str(item.get("fine_tuned_answer", ""))
    sample_lex = {
        row.metric: row
        for row in build_single_metrics(sample_gt, sample_base, sample_ft, use_llm_judge=False)
    }
    sample_metrics = [
        sample_lex["BLEU"],
        sample_lex["ROUGE-L"],
    ]
    if isinstance(b_sem, dict) and isinstance(f_sem, dict):
        sample_metrics.append(
            MetricRow(
                metric="Relevance (1-5)",
                base_model=f"{float(b_sem.get('relevance', 0.0)):.2f}",
                fine_tuned_model=f"{float(f_sem.get('relevance', 0.0)):.2f}",
                delta=f"{float(f_sem.get('relevance', 0.0)) - float(b_sem.get('relevance', 0.0)):+.2f}",
            )
        )
    else:
        sample_metrics.append(
            MetricRow(
                metric="Relevance (1-5)",
                base_model=f"{float(b_sc.get('relevance', 0.0)):.2f}",
                fine_tuned_model=f"{float(f_sc.get('relevance', 0.0)):.2f}",
                delta=f"{float(f_sc.get('relevance', 0.0)) - float(b_sc.get('relevance', 0.0)):+.2f}",
            )
        )
    sample_metrics.extend([
        MetricRow(
            metric="Overall Score (1-10)",
            base_model=f"{float(b_sc.get('overall', 0.0)):.2f}",
            fine_tuned_model=f"{float(f_sc.get('overall', 0.0)):.2f}",
            delta=f"{float(f_sc.get('overall', 0.0)) - float(b_sc.get('overall', 0.0)):+.2f}",
        ),
        MetricRow(
            metric="Accuracy (1-5)",
            base_model=f"{float(b_sc.get('accuracy', 0.0)):.2f}",
            fine_tuned_model=f"{float(f_sc.get('accuracy', 0.0)):.2f}",
            delta=f"{float(f_sc.get('accuracy', 0.0)) - float(b_sc.get('accuracy', 0.0)):+.2f}",
        ),
        MetricRow(
            metric="Completeness (1-5)",
            base_model=f"{float(b_sc.get('completeness', 0.0)):.2f}",
            fine_tuned_model=f"{float(f_sc.get('completeness', 0.0)):.2f}",
            delta=f"{float(f_sc.get('completeness', 0.0)) - float(b_sc.get('completeness', 0.0)):+.2f}",
        ),
    ])

    sample = BenchmarkSample(
        index=index,
        question=str(item.get("question", "")),
        ground_truth=sample_gt,
        base_answer=sample_base,
        fine_tuned_answer=sample_ft,
        sample_metrics=sample_metrics,
        judge_winner=str(item.get("winner", "")),
        judge_reason=str(item.get("reason", "")),
    )

    err_counter: Counter[str] = Counter()
    scored_error_rows: list[ErrorExample] = []
    for row_idx, r in enumerate(results):
        gt = str(r.get("ground_truth", ""))
        b_ans = str(r.get("base_answer", ""))
        f_ans = str(r.get("fine_tuned_answer", ""))
        info = score_sample(gt, f_ans, use_embeddings=False)
        f_scores = r.get("fine_tuned_scores", {})
        judge_rel = float(f_scores.get("relevance", info["relevance"]))
        judge_ov = float(f_scores.get("overall", 0.0))
        cat = classify_judge_error(info, f_scores) if f_scores else classify_error(gt, f_ans, info)
        err_counter[cat] += 1
        scored_error_rows.append(
            ErrorExample(
                index=row_idx,
                question=str(r.get("question", "")),
                ground_truth=gt,
                base_answer=b_ans,
                fine_tuned_answer=f_ans,
                rougeL=round(info["rougeL"], 4),
                relevance_score=judge_rel,
                overall_score=judge_ov,
                category=cat,
                judge_winner=str(r.get("winner", "")),
                judge_reason=str(r.get("reason", "")),
            )
        )

    categories = [
        ErrorCategoryRow(
            category=cat,
            count=cnt,
            share_pct=f"{(100.0 * cnt / total):.1f}%",
        )
        for cat, cnt in err_counter.most_common()
    ]
    lowest_examples = sorted(
        scored_error_rows,
        key=lambda x: (x.overall_score or 0.0, x.relevance_score, x.rougeL),
    )[:10]

    return BenchmarkResponse(
        eval_files_found=True,
        total_samples=total,
        baseline_file=str(base_path) if base_path else str(judge_path),
        finetuned_file=str(ft_path) if ft_path else str(judge_path),
        judge_used=True,
        judge_models=list(report.get("judge_models", [])),
        win_counts={str(k): int(v) for k, v in win_counts.items()},
        metrics=corpus_metrics,
        sample=sample,
        training_history=training_history,
        error_analysis=ErrorAnalysisSummary(categories=categories, lowest_examples=lowest_examples),
    )


def get_benchmark_response(index: int) -> BenchmarkResponse:
    """Load evaluation outputs and training history to build BenchmarkResponse for /benchmark."""
    judge_path = find_eval_file("llm_judge_report.json")
    base_json_path = find_eval_file("base_answers_100.json")
    ft_json_path = find_eval_file("finetuned_answers_100.json")
    base_path = base_json_path or find_eval_file("baseline_outputs.jsonl")
    ft_path = ft_json_path or find_eval_file("finetuned_outputs.jsonl")
    hist_path = find_eval_file("training_history.json")
    report_path = find_eval_file("eval_report.json")

    training_history: list[dict[str, Any]] = []
    if hist_path:
        raw_hist = json.loads(hist_path.read_text(encoding="utf-8"))
        if isinstance(raw_hist, list):
            training_history = raw_hist

    if judge_path:
        return build_judge_benchmark_response(judge_path, index, base_path, ft_path, training_history)

    if not base_path or not ft_path:
        fallback_metrics = [
            MetricRow(metric=m, base_model="Not recorded", fine_tuned_model="Not recorded", delta="Not recorded")
            for m in ("BLEU", "ROUGE-L", "Relevance (1-5)", "Overall Score (1-10)")
        ]
        return BenchmarkResponse(
            eval_files_found=False,
            total_samples=0,
            baseline_file=str(base_path) if base_path else None,
            finetuned_file=str(ft_path) if ft_path else None,
            metrics=fallback_metrics,
            sample=None,
            training_history=training_history,
            error_analysis=None,
        )

    base_rows = load_json_or_jsonl(base_path)
    ft_rows = load_json_or_jsonl(ft_path)
    total = min(len(base_rows), len(ft_rows))
    if total == 0:
        raise HTTPException(status_code=404, detail="Evaluation output files are empty.")
    if index >= total:
        raise HTTPException(status_code=400, detail=f"Index {index} out of range (total={total}).")

    corpus_metrics, error_analysis = compute_corpus_metrics_and_errors(
        base_rows[:total], ft_rows[:total]
    )

    if report_path and base_path.suffix == ".jsonl":
        report_data = json.loads(report_path.read_text(encoding="utf-8"))
        ea = report_data.get("error_analysis", {})
        cats = ea.get("categories")
        lowest = ea.get("lowest_examples")
        if isinstance(cats, dict) and isinstance(lowest, list):
            total_ea = max(sum(cats.values()), 1)
            error_analysis = ErrorAnalysisSummary(
                categories=[
                    ErrorCategoryRow(
                        category=str(cat),
                        count=int(cnt),
                        share_pct=f"{(100.0 * int(cnt) / total_ea):.1f}%",
                    )
                    for cat, cnt in sorted(cats.items(), key=lambda kv: kv[1], reverse=True)
                ],
                lowest_examples=[ErrorExample(**item) for item in lowest],
            )

    b_row = base_rows[index]
    f_row = ft_rows[index]
    ground_truth = str(b_row.get("ground_truth") or b_row.get("reference_answer") or b_row.get("reference") or "")
    base_answer = str(b_row.get("base_answer") or b_row.get("base_prediction") or b_row.get("prediction") or "")
    ft_answer = str(f_row.get("finetuned_answer") or f_row.get("finetuned_prediction") or f_row.get("prediction") or "")

    sample = BenchmarkSample(
        index=index,
        question=str(b_row.get("question", "")),
        ground_truth=ground_truth,
        base_answer=base_answer,
        fine_tuned_answer=ft_answer,
        sample_metrics=build_single_metrics(ground_truth, base_answer, ft_answer),
    )
    return BenchmarkResponse(
        eval_files_found=True,
        total_samples=total,
        baseline_file=str(base_path),
        finetuned_file=str(ft_path),
        metrics=corpus_metrics,
        sample=sample,
        training_history=training_history,
        error_analysis=error_analysis,
    )
