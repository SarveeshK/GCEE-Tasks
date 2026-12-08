from collections import Counter
from contextlib import asynccontextmanager
import importlib.util
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Literal

os.environ.setdefault("HF_HOME", r"S:\hf_cache")

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from rouge_score import rouge_scorer
import sacrebleu
import torch

from openai import OpenAI
from src.core.config import load_endpoints
from src.core.llm_client import extract_json
from src.prompts import PERSONAS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
BASE_MODEL_ID = "Qwen/Qwen3-0.6B"
DEFAULT_FINETUNED_REL = "models/qwen3-0.6b-finetuned"
DEFAULT_ADAPTER_REL = "models/qwen3-0.6b-lora"

STAGE_FILES: dict[str, Path] = {
    "chunks": DATA_DIR / "chunks" / "ogmp_chunks.jsonl",
    "raw_qa": DATA_DIR / "raw_qa" / "ogmp_raw_qa.jsonl",
    "curated_qa": DATA_DIR / "curated_qa" / "ogmp_curated_qa.jsonl",
    "train": DATA_DIR / "final" / "train.jsonl",
    "val": DATA_DIR / "final" / "val.jsonl",
    "test": DATA_DIR / "final" / "test.jsonl",
}

EVAL_SEARCH_DIRS = [
    DATA_DIR / "eval",
    PROJECT_ROOT,
    DATA_DIR / "final",
    PROJECT_ROOT / "colab",
]

_STOPWORDS = {
    "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
    "can", "into", "such", "when", "what", "which", "their", "they", "have",
    "has", "not", "also", "used", "using", "between", "under", "than", "more",
}
_NUM_RE = re.compile(r"\d+(?:\.\d+)?%?")
_WORD_RE = re.compile(r"[a-z0-9]{3,}")
_ROUGE_SCORER = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)


class HealthResponse(BaseModel):
    status: str
    device: str
    base_model: str
    base_loaded: bool
    model_mode: str = "base_only"
    finetuned_path: str = ""
    finetuned_loaded: bool = False
    adapter_path: str
    adapter_loaded: bool
    load_reason: str = ""


class StageStat(BaseModel):
    count: int
    keys: list[str]


class PipelineStatsResponse(BaseModel):
    chunks: int
    raw_qa: int
    curated_qa: int
    train: int
    val: int
    test: int
    stages: dict[str, StageStat]


class PipelineSampleResponse(BaseModel):
    stage: str
    index: int
    total: int
    record: dict[str, Any]


class MetricRow(BaseModel):
    metric: str
    base_model: str
    fine_tuned_model: str
    delta: str


class BenchmarkSample(BaseModel):
    index: int
    question: str
    ground_truth: str
    base_answer: str
    fine_tuned_answer: str
    sample_metrics: list[MetricRow]
    judge_winner: str | None = None
    judge_reason: str | None = None


class ErrorCategoryRow(BaseModel):
    category: str
    count: int
    share_pct: str


class ErrorExample(BaseModel):
    index: int
    question: str
    ground_truth: str
    base_answer: str
    fine_tuned_answer: str
    rougeL: float
    relevance_score: float
    category: str
    overall_score: float | None = None
    judge_winner: str | None = None
    judge_reason: str | None = None


class ErrorAnalysisSummary(BaseModel):
    categories: list[ErrorCategoryRow]
    lowest_examples: list[ErrorExample]


class BenchmarkResponse(BaseModel):
    eval_files_found: bool
    total_samples: int
    baseline_file: str | None
    finetuned_file: str | None
    judge_used: bool = False
    judge_models: list[str] = []
    win_counts: dict[str, int] | None = None
    metrics: list[MetricRow]
    sample: BenchmarkSample | None
    training_history: list[dict[str, Any]]
    error_analysis: ErrorAnalysisSummary | None


class PredictRequest(BaseModel):
    question: str = Field(..., min_length=1)
    max_new_tokens: int = Field(default=256, ge=1, le=1024)
    reference_answer: str | None = None


class ModelOutput(BaseModel):
    answer: str
    latency_sec: float
    word_count: int


class PredictResponse(BaseModel):
    question: str
    reference_answer: str | None
    base: ModelOutput
    fine_tuned: ModelOutput
    metrics: list[MetricRow] | None


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(..., min_length=1)
    mode: Literal["base", "fine_tuned", "compare"] = "compare"
    max_new_tokens: int = Field(default=256, ge=1, le=1024)
    reference_answer: str | None = None


class ChatResponse(BaseModel):
    question: str
    mode: Literal["base", "fine_tuned", "compare"]
    reference_answer: str | None
    base: ModelOutput | None
    fine_tuned: ModelOutput | None = None
    metrics: list[MetricRow] | None


def _resolve_project_path(env_var: str, default_rel: str) -> Path:
    raw = os.getenv(env_var, default_rel).strip() or default_rel
    path = Path(raw)
    return path if path.is_absolute() else (PROJECT_ROOT / path)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _load_json_or_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        data = json.loads(text)
        return data if isinstance(data, list) else []
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _find_eval_file(filename: str) -> Path | None:
    for directory in EVAL_SEARCH_DIRS:
        candidate = directory / filename
        if candidate.exists():
            return candidate
    return None


def _active_system_prompt() -> str:
    for row in _load_jsonl(STAGE_FILES["train"])[:1]:
        msgs = row.get("messages", [])
        sys_msg = next((m.get("content", "") for m in msgs if m.get("role") == "system"), "")
        if sys_msg.strip():
            return sys_msg.strip()
    return PERSONAS.slm_assistant


def _score_sample(ref: str, pred: str) -> dict[str, Any]:
    rouge = _ROUGE_SCORER.score(ref, pred)
    rouge_l = rouge["rougeL"].fmeasure
    ref_words = {w for w in _WORD_RE.findall(ref.lower()) if w not in _STOPWORDS}
    pred_words = set(_WORD_RE.findall(pred.lower()))
    kw_recall = (len(ref_words & pred_words) / len(ref_words)) if ref_words else 1.0
    ref_nums = set(_NUM_RE.findall(ref))
    pred_nums = set(_NUM_RE.findall(pred))
    num_match = (len(ref_nums & pred_nums) / len(ref_nums)) if ref_nums else 1.0
    relevance = 1.0 + 4.0 * (0.5 * kw_recall + 0.3 * rouge_l + 0.2 * num_match)
    return {
        "rouge1": rouge["rouge1"].fmeasure,
        "rouge2": rouge["rouge2"].fmeasure,
        "rougeL": rouge_l,
        "relevance": relevance,
        "num_match": num_match,
        "has_nums": bool(ref_nums),
    }


def _classify_error(ref: str, pred: str, info: dict[str, Any]) -> str:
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


def _classify_judge_error(
    info: dict[str, Any], scores: dict[str, Any]
) -> str:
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


def _compute_corpus_metrics_and_errors(
    base_rows: list[dict[str, Any]], ft_rows: list[dict[str, Any]]
) -> tuple[list[MetricRow], ErrorAnalysisSummary]:
    refs: list[str] = []
    base_preds: list[str] = []
    ft_preds: list[str] = []
    base_totals = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0, "relevance": 0.0}
    ft_totals = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0, "relevance": 0.0}
    category_counts: Counter[str] = Counter()
    scored_rows: list[ErrorExample] = []

    for idx, (b_row, f_row) in enumerate(zip(base_rows, ft_rows)):
        ref = str(
            b_row.get("reference_answer")
            or b_row.get("ground_truth")
            or b_row.get("reference")
            or ""
        )
        b_pred = str(
            b_row.get("base_prediction")
            or b_row.get("base_answer")
            or b_row.get("prediction")
            or ""
        )
        f_pred = str(
            f_row.get("finetuned_prediction")
            or f_row.get("finetuned_answer")
            or f_row.get("fine_tuned_answer")
            or f_row.get("prediction")
            or ""
        )
        refs.append(ref)
        base_preds.append(b_pred)
        ft_preds.append(f_pred)

        b_info = _score_sample(ref, b_pred)
        f_info = _score_sample(ref, f_pred)
        for key in base_totals:
            base_totals[key] += b_info[key]
            ft_totals[key] += f_info[key]

        cat = _classify_error(ref, f_pred, f_info)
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
        MetricRow(
            metric="ROUGE-1",
            base_model=f"{base_totals['rouge1'] / n:.4f}",
            fine_tuned_model=f"{ft_totals['rouge1'] / n:.4f}",
            delta=f"{(ft_totals['rouge1'] - base_totals['rouge1']) / n:+.4f}",
        ),
        MetricRow(
            metric="ROUGE-2",
            base_model=f"{base_totals['rouge2'] / n:.4f}",
            fine_tuned_model=f"{ft_totals['rouge2'] / n:.4f}",
            delta=f"{(ft_totals['rouge2'] - base_totals['rouge2']) / n:+.4f}",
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


def _judge_single_with_llm(
    question: str,
    ref: str,
    base_pred: str | None,
    ft_pred: str | None,
) -> tuple[dict[str, float] | None, dict[str, float] | None]:
    """Score live responses by semantic meaning via configured Judge LLM; returns (base, ft) or (None, None)."""
    endpoints = load_endpoints(PROJECT_ROOT / "endpoints.json")
    if not endpoints or not ref:
        return None, None

    prompt = (
        "Grade by SEMANTIC MEANING and engineering correctness (NOT keyword overlap). "
        "Reward paraphrases with the same meaning; penalize keyword-stuffed hallucinations.\n"
        "Return ONLY valid JSON: "
        '{"base": {"relevance": 1-5, "accuracy": 1-5, "overall": 1-10}, '
        '"fine_tuned": {"relevance": 1-5, "accuracy": 1-5, "overall": 1-10}}\n\n'
        f"QUESTION:\n{question}\n\n"
        f"GROUND TRUTH:\n{ref}\n\n"
        f"BASE RESPONSE:\n{base_pred or '(not evaluated)'}\n\n"
        f"FINE-TUNED RESPONSE:\n{ft_pred or '(not evaluated)'}"
    )
    for ep in endpoints[:2]:
        try:
            client = OpenAI(api_key=ep.api_key, base_url=ep.base_url, timeout=8.0)
            kwargs: dict[str, Any] = {
                "model": ep.model,
                "temperature": 0.1,
                "max_tokens": 256,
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
                return (_pick("base") if base_pred is not None else None), (
                    _pick("fine_tuned") if ft_pred is not None else None
                )
        except Exception:
            continue
    return None, None


def _build_single_metrics(
    ref: str,
    base_pred: str | None,
    ft_pred: str | None,
    question: str = "",
    use_llm_judge: bool = False,
) -> list[MetricRow]:
    judge_base, judge_ft = (
        _judge_single_with_llm(question, ref, base_pred, ft_pred)
        if use_llm_judge
        else (None, None)
    )

    def _extract_scores(pred: str, judged: dict[str, float] | None) -> dict[str, tuple[float, str]]:
        info = _score_sample(ref, pred)
        bleu = sacrebleu.sentence_bleu(pred, [ref]).score / 100.0
        rel_val = judged["relevance"] if judged else info["relevance"]
        out: dict[str, tuple[float, str]] = {
            "BLEU": (bleu, ".4f"),
            "ROUGE-L": (info["rougeL"], ".4f"),
            "Relevance (1-5)": (rel_val, ".2f"),
            "ROUGE-1": (info["rouge1"], ".4f"),
            "ROUGE-2": (info["rouge2"], ".4f"),
        }
        if judged:
            out["Overall Score (1-10)"] = (judged["overall"], ".2f")
        return out

    base_vals = _extract_scores(base_pred, judge_base) if base_pred is not None else None
    ft_vals = _extract_scores(ft_pred, judge_ft) if ft_pred is not None else None

    metric_order = ["BLEU", "ROUGE-L", "Relevance (1-5)"]
    if (base_vals and "Overall Score (1-10)" in base_vals) or (ft_vals and "Overall Score (1-10)" in ft_vals):
        metric_order.append("Overall Score (1-10)")
    metric_order.extend(["ROUGE-1", "ROUGE-2"])

    rows: list[MetricRow] = []
    for name in metric_order:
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
    return rows


def _find_test_reference(question: str) -> str | None:
    target = question.strip()
    eval_q_path = _find_eval_file("eval_questions_100.json")
    if eval_q_path:
        for row in _load_json_or_jsonl(eval_q_path):
            if str(row.get("question", "")).strip() == target:
                ref = str(row.get("ground_truth") or row.get("reference_answer") or "").strip()
                if ref:
                    return ref

    for row in _load_jsonl(STAGE_FILES["test"]):
        msgs = row.get("messages", [])
        user_msg = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
        if user_msg.strip() == target:
            asst_msg = next((m.get("content", "") for m in msgs if m.get("role") == "assistant"), "")
            return asst_msg.strip() or None
    return None


def _generate_from_messages(
    model: Any, tokenizer: Any, chat_messages: list[dict[str, str]], max_new_tokens: int
) -> ModelOutput:
    messages = [{"role": "system", "content": _active_system_prompt()}, *chat_messages]
    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_tensors="pt",
    ).to(model.device)

    if hasattr(encoded, "input_ids"):
        input_ids = encoded["input_ids"]
        attention_mask = encoded.get("attention_mask", torch.ones_like(input_ids))
    else:
        input_ids = encoded
        attention_mask = torch.ones_like(input_ids)

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    start = time.perf_counter()
    with torch.no_grad():
        gen_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            max_length=None,
            do_sample=True,
            temperature=0.7,
            top_p=0.8,
            top_k=20,
            pad_token_id=pad_id,
        )
    latency_sec = round(time.perf_counter() - start, 4)

    new_tokens = gen_ids[0][input_ids.shape[-1] :]
    answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return ModelOutput(answer=answer, latency_sec=latency_sec, word_count=len(answer.split()))


@asynccontextmanager
async def lifespan(app: FastAPI):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    finetuned_path = _resolve_project_path("FINETUNED_MODEL_PATH", DEFAULT_FINETUNED_REL)
    adapter_path = _resolve_project_path("ADAPTER_PATH", DEFAULT_ADAPTER_REL)

    app.state.device = device
    app.state.finetuned_path = str(finetuned_path)
    app.state.adapter_path = str(adapter_path)
    app.state.model_mode = "base_only"
    app.state.base_loaded = False
    app.state.finetuned_loaded = False
    app.state.adapter_loaded = False
    app.state.base_model = None
    app.state.base_tokenizer = None
    app.state.ft_model = None
    app.state.ft_tokenizer = None
    app.state.model = None
    app.state.tokenizer = None
    app.state.load_reason = ""

    hf_cache = os.environ["HF_HOME"]
    try:
        try:
            Path(hf_cache).mkdir(parents=True, exist_ok=True)
        except OSError:
            hf_cache = str(PROJECT_ROOT / ".hf_cache")
            os.environ["HF_HOME"] = hf_cache
            Path(hf_cache).mkdir(parents=True, exist_ok=True)
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype = torch.float16 if device == "cuda" else torch.float32
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, cache_dir=hf_cache)
        base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID,
            torch_dtype=dtype,
            cache_dir=hf_cache,
        )
        base_model.to(device)
        base_model.eval()

        app.state.base_tokenizer = tokenizer
        app.state.base_model = base_model
        app.state.tokenizer = tokenizer
        app.state.model = base_model
        app.state.base_loaded = True

        has_standalone_ft = (
            (finetuned_path / "config.json").exists()
            and not (finetuned_path / "adapter_config.json").exists()
        )
        if has_standalone_ft:
            ft_tokenizer = AutoTokenizer.from_pretrained(str(finetuned_path))
            ft_model = AutoModelForCausalLM.from_pretrained(
                str(finetuned_path),
                torch_dtype=dtype,
            )
            ft_model.to(device)
            ft_model.eval()
            app.state.ft_tokenizer = ft_tokenizer
            app.state.ft_model = ft_model
            app.state.finetuned_loaded = True
            app.state.adapter_loaded = True
            app.state.model_mode = "standalone"
        elif adapter_path.exists() and importlib.util.find_spec("peft") is not None:
            from peft import PeftModel

            peft_model = PeftModel.from_pretrained(base_model, str(adapter_path))
            peft_model.to(device)
            peft_model.eval()
            app.state.base_model = peft_model
            app.state.ft_model = peft_model
            app.state.ft_tokenizer = tokenizer
            app.state.model = peft_model
            app.state.finetuned_loaded = True
            app.state.adapter_loaded = True
            app.state.model_mode = "lora_adapter"
        else:
            app.state.load_reason = (
                f"Fine-tuned model not found at '{finetuned_path}' (or adapter at '{adapter_path}'). "
                "Running in base-model mode."
            )
    except Exception as exc:
        app.state.load_reason = f"Failed to load model(s): {exc}"

    yield

    app.state.base_model = None
    app.state.base_tokenizer = None
    app.state.ft_model = None
    app.state.ft_tokenizer = None
    app.state.model = None
    app.state.tokenizer = None


app = FastAPI(
    title="OGMP SLM Fine-Tuning Chatbot & Evaluation API",
    version="3.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        device=app.state.device,
        base_model=BASE_MODEL_ID,
        base_loaded=app.state.base_loaded,
        model_mode=getattr(app.state, "model_mode", "base_only"),
        finetuned_path=getattr(app.state, "finetuned_path", ""),
        finetuned_loaded=getattr(app.state, "finetuned_loaded", False),
        adapter_path=app.state.adapter_path,
        adapter_loaded=app.state.adapter_loaded,
        load_reason=app.state.load_reason,
    )


@app.get("/pipeline/stats", response_model=PipelineStatsResponse)
def pipeline_stats() -> PipelineStatsResponse:
    loaded = {name: _load_jsonl(path) for name, path in STAGE_FILES.items()}
    stages = {
        name: StageStat(
            count=len(rows),
            keys=sorted(rows[0].keys()) if rows else [],
        )
        for name, rows in loaded.items()
    }
    return PipelineStatsResponse(
        chunks=len(loaded["chunks"]),
        raw_qa=len(loaded["raw_qa"]),
        curated_qa=len(loaded["curated_qa"]),
        train=len(loaded["train"]),
        val=len(loaded["val"]),
        test=len(loaded["test"]),
        stages=stages,
    )


@app.get("/pipeline/sample", response_model=PipelineSampleResponse)
def pipeline_sample(
    stage: Literal["chunks", "raw_qa", "curated_qa", "train", "val", "test"] = Query(default="curated_qa"),
    index: int = Query(default=0, ge=0),
) -> PipelineSampleResponse:
    rows = _load_jsonl(STAGE_FILES[stage])
    if not rows:
        raise HTTPException(status_code=404, detail=f"No records found for stage '{stage}'.")
    if index >= len(rows):
        raise HTTPException(
            status_code=400,
            detail=f"Index {index} out of range for stage '{stage}' (total={len(rows)}).",
        )
    return PipelineSampleResponse(
        stage=stage,
        index=index,
        total=len(rows),
        record=rows[index],
    )


def _build_judge_benchmark_response(
    judge_path: Path,
    index: int,
    base_path: Path | None,
    ft_path: Path | None,
    training_history: list[dict[str, Any]],
) -> BenchmarkResponse:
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

    lexical_metrics, _ = _compute_corpus_metrics_and_errors(results, results)
    lexical_by_name = {row.metric: row for row in lexical_metrics}

    ft_wins = int(win_counts.get("fine_tuned", 0))
    base_wins = int(win_counts.get("base", 0))
    ft_rate = 100.0 * ft_wins / total
    base_rate = 100.0 * base_wins / total

    corpus_metrics = [
        lexical_by_name["BLEU"],
        lexical_by_name["ROUGE-L"],
        _judge_row("relevance", "Relevance (1-5)"),
        _judge_row("overall", "Overall Score (1-10)"),
        _judge_row("accuracy", "Accuracy (1-5)"),
        lexical_by_name["ROUGE-1"],
        lexical_by_name["ROUGE-2"],
        MetricRow(
            metric="Judge Win Rate (%)",
            base_model=f"{base_rate:.1f}%",
            fine_tuned_model=f"{ft_rate:.1f}%",
            delta=f"{ft_rate - base_rate:+.1f}%",
        ),
    ]

    item = results[index]
    b_sc = item.get("base_scores", {})
    f_sc = item.get("fine_tuned_scores", {})
    sample_gt = str(item.get("ground_truth", ""))
    sample_base = str(item.get("base_answer", ""))
    sample_ft = str(item.get("fine_tuned_answer", ""))
    sample_lex = {
        row.metric: row
        for row in _build_single_metrics(sample_gt, sample_base, sample_ft)
    }
    sample_metrics = [
        sample_lex["BLEU"],
        sample_lex["ROUGE-L"],
        MetricRow(
            metric="Relevance (1-5)",
            base_model=f"{float(b_sc.get('relevance', 0.0)):.2f}",
            fine_tuned_model=f"{float(f_sc.get('relevance', 0.0)):.2f}",
            delta=f"{float(f_sc.get('relevance', 0.0)) - float(b_sc.get('relevance', 0.0)):+.2f}",
        ),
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
    ]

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
        info = _score_sample(gt, f_ans)
        f_scores = r.get("fine_tuned_scores", {})
        judge_rel = float(f_scores.get("relevance", info["relevance"]))
        judge_ov = float(f_scores.get("overall", 0.0))
        cat = _classify_judge_error(info, f_scores) if f_scores else _classify_error(gt, f_ans, info)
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


@app.get("/benchmark", response_model=BenchmarkResponse)
def benchmark(index: int = Query(default=0, ge=0)) -> BenchmarkResponse:
    judge_path = _find_eval_file("llm_judge_report.json")
    base_json_path = _find_eval_file("base_answers_100.json")
    ft_json_path = _find_eval_file("finetuned_answers_100.json")
    base_path = base_json_path or _find_eval_file("baseline_outputs.jsonl")
    ft_path = ft_json_path or _find_eval_file("finetuned_outputs.jsonl")
    hist_path = _find_eval_file("training_history.json")
    report_path = _find_eval_file("eval_report.json")

    training_history: list[dict[str, Any]] = []
    if hist_path:
        raw_hist = json.loads(hist_path.read_text(encoding="utf-8"))
        if isinstance(raw_hist, list):
            training_history = raw_hist

    if judge_path:
        return _build_judge_benchmark_response(judge_path, index, base_path, ft_path, training_history)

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

    base_rows = _load_json_or_jsonl(base_path)
    ft_rows = _load_json_or_jsonl(ft_path)
    total = min(len(base_rows), len(ft_rows))
    if total == 0:
        raise HTTPException(status_code=404, detail="Evaluation output files are empty.")
    if index >= total:
        raise HTTPException(status_code=400, detail=f"Index {index} out of range (total={total}).")

    corpus_metrics, error_analysis = _compute_corpus_metrics_and_errors(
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
        sample_metrics=_build_single_metrics(ground_truth, base_answer, ft_answer),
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


def _ensure_base_ready() -> tuple[Any, Any]:
    model = getattr(app.state, "base_model", None) or app.state.model
    tokenizer = getattr(app.state, "base_tokenizer", None) or app.state.tokenizer
    if not app.state.base_loaded or model is None or tokenizer is None:
        detail = app.state.load_reason or f"Base model '{BASE_MODEL_ID}' is not loaded."
        raise HTTPException(status_code=503, detail=detail)
    return model, tokenizer


def _ensure_model_ready() -> tuple[Any, Any]:
    _ensure_base_ready()
    ft_ready = bool(getattr(app.state, "finetuned_loaded", False) or app.state.adapter_loaded)
    model = getattr(app.state, "ft_model", None) or app.state.model
    tokenizer = getattr(app.state, "ft_tokenizer", None) or app.state.tokenizer
    if not ft_ready or model is None or tokenizer is None:
        detail = app.state.load_reason or (
            f"Fine-tuned model not loaded. Expected standalone model at '{getattr(app.state, 'finetuned_path', DEFAULT_FINETUNED_REL)}'."
        )
        raise HTTPException(status_code=503, detail=detail)
    return model, tokenizer


def _generate_base(
    model: Any, tokenizer: Any, chat_messages: list[dict[str, str]], max_new_tokens: int
) -> ModelOutput:
    mode = getattr(app.state, "model_mode", "base_only")
    use_disable = (
        (mode == "lora_adapter" or (mode == "base_only" and app.state.adapter_loaded))
        and hasattr(model, "disable_adapter")
    )
    if use_disable:
        with model.disable_adapter():
            return _generate_from_messages(model, tokenizer, chat_messages, max_new_tokens)
    return _generate_from_messages(model, tokenizer, chat_messages, max_new_tokens)


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    ft_model, ft_tokenizer = _ensure_model_ready()
    base_model, base_tokenizer = _ensure_base_ready()
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question must not be empty.")

    msgs = [{"role": "user", "content": question}]
    base_out = _generate_base(base_model, base_tokenizer, msgs, req.max_new_tokens)
    ft_out = _generate_from_messages(ft_model, ft_tokenizer, msgs, req.max_new_tokens)
    ref_answer = (req.reference_answer or "").strip() or _find_test_reference(question)
    metric_rows = (
        _build_single_metrics(
            ref_answer,
            base_out.answer,
            ft_out.answer,
            question=question,
            use_llm_judge=True,
        )
        if ref_answer
        else None
    )
    return PredictResponse(
        question=question,
        reference_answer=ref_answer,
        base=base_out,
        fine_tuned=ft_out,
        metrics=metric_rows,
    )


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    history = [{"role": m.role, "content": m.content.strip()} for m in req.messages if m.content.strip()]
    if not history or history[-1]["role"] != "user":
        raise HTTPException(status_code=400, detail="Last chat message must be a non-empty user turn.")

    question = history[-1]["content"]
    ref_answer = (req.reference_answer or "").strip() or _find_test_reference(question)

    if req.mode == "base":
        base_model, base_tokenizer = _ensure_base_ready()
        base_out = _generate_base(base_model, base_tokenizer, history, req.max_new_tokens)
        metric_rows = (
            _build_single_metrics(
                ref_answer,
                base_out.answer,
                None,
                question=question,
                use_llm_judge=True,
            )
            if ref_answer
            else None
        )
        return ChatResponse(
            question=question,
            mode=req.mode,
            reference_answer=ref_answer,
            base=base_out,
            fine_tuned=None,
            metrics=metric_rows,
        )

    ft_model, ft_tokenizer = _ensure_model_ready()
    base_out = None
    if req.mode == "compare":
        base_model, base_tokenizer = _ensure_base_ready()
        base_out = _generate_base(base_model, base_tokenizer, history, req.max_new_tokens)
    ft_out = _generate_from_messages(ft_model, ft_tokenizer, history, req.max_new_tokens)
    metric_rows = (
        _build_single_metrics(
            ref_answer,
            base_out.answer if base_out else None,
            ft_out.answer,
            question=question,
            use_llm_judge=True,
        )
        if ref_answer
        else None
    )
    return ChatResponse(
        question=question,
        mode=req.mode,
        reference_answer=ref_answer,
        base=base_out,
        fine_tuned=ft_out,
        metrics=metric_rows,
    )
