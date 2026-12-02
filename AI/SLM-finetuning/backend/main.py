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

from src.prompts import PERSONAS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
BASE_MODEL_ID = "Qwen/Qwen3-0.6B"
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


class ErrorAnalysisSummary(BaseModel):
    categories: list[ErrorCategoryRow]
    lowest_examples: list[ErrorExample]


class BenchmarkResponse(BaseModel):
    eval_files_found: bool
    total_samples: int
    baseline_file: str | None
    finetuned_file: str | None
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


def _resolve_adapter_path() -> Path:
    raw = os.getenv("ADAPTER_PATH", DEFAULT_ADAPTER_REL).strip() or DEFAULT_ADAPTER_REL
    path = Path(raw)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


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
        ref = str(b_row.get("reference_answer") or b_row.get("reference") or "")
        b_pred = str(b_row.get("base_prediction") or b_row.get("prediction") or "")
        f_pred = str(f_row.get("finetuned_prediction") or f_row.get("prediction") or "")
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


def _build_single_metrics(
    ref: str, base_pred: str | None, ft_pred: str | None
) -> list[MetricRow]:
    def _extract_scores(pred: str) -> dict[str, tuple[float, str]]:
        info = _score_sample(ref, pred)
        bleu = sacrebleu.sentence_bleu(pred, [ref]).score / 100.0
        return {
            "BLEU": (bleu, ".4f"),
            "ROUGE-L": (info["rougeL"], ".4f"),
            "Relevance (1-5)": (info["relevance"], ".2f"),
            "ROUGE-1": (info["rouge1"], ".4f"),
            "ROUGE-2": (info["rouge2"], ".4f"),
        }

    base_vals = _extract_scores(base_pred) if base_pred is not None else None
    ft_vals = _extract_scores(ft_pred) if ft_pred is not None else None

    rows: list[MetricRow] = []
    for name in ("BLEU", "ROUGE-L", "Relevance (1-5)", "ROUGE-1", "ROUGE-2"):
        b_entry = base_vals[name] if base_vals else None
        f_entry = ft_vals[name] if ft_vals else None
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
    adapter_path = _resolve_adapter_path()

    app.state.device = device
    app.state.adapter_path = str(adapter_path)
    app.state.base_loaded = False
    app.state.adapter_loaded = False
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

        app.state.tokenizer = tokenizer
        app.state.model = base_model
        app.state.base_loaded = True

        if not adapter_path.exists():
            app.state.load_reason = (
                f"LoRA adapter directory not found at '{adapter_path}'. "
                "Running in base-model mode."
            )
        elif importlib.util.find_spec("peft") is None:
            app.state.load_reason = (
                "Python package 'peft' is not installed in the active environment. "
                "Running in base-model mode."
            )
        else:
            from peft import PeftModel

            model = PeftModel.from_pretrained(base_model, str(adapter_path))
            model.to(device)
            model.eval()
            app.state.model = model
            app.state.adapter_loaded = True
    except Exception as exc:
        app.state.load_reason = f"Failed to load base model '{BASE_MODEL_ID}': {exc}"

    yield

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


@app.get("/benchmark", response_model=BenchmarkResponse)
def benchmark(index: int = Query(default=0, ge=0)) -> BenchmarkResponse:
    base_path = _find_eval_file("baseline_outputs.jsonl")
    ft_path = _find_eval_file("finetuned_outputs.jsonl")
    hist_path = _find_eval_file("training_history.json")
    report_path = _find_eval_file("eval_report.json")

    training_history: list[dict[str, Any]] = []
    if hist_path:
        raw_hist = json.loads(hist_path.read_text(encoding="utf-8"))
        if isinstance(raw_hist, list):
            training_history = raw_hist

    if not base_path or not ft_path:
        fallback_metrics = [
            MetricRow(metric=m, base_model="Not recorded", fine_tuned_model="Not recorded", delta="Not recorded")
            for m in ("BLEU", "ROUGE-L", "Relevance (1-5)", "ROUGE-1", "ROUGE-2")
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

    base_rows = _load_jsonl(base_path)
    ft_rows = _load_jsonl(ft_path)
    total = min(len(base_rows), len(ft_rows))
    if total == 0:
        raise HTTPException(status_code=404, detail="Evaluation output files are empty.")
    if index >= total:
        raise HTTPException(status_code=400, detail=f"Index {index} out of range (total={total}).")

    corpus_metrics, error_analysis = _compute_corpus_metrics_and_errors(
        base_rows[:total], ft_rows[:total]
    )

    if report_path:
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
    ground_truth = str(b_row.get("reference_answer") or b_row.get("reference") or "")
    base_answer = str(b_row.get("base_prediction") or b_row.get("prediction") or "")
    ft_answer = str(f_row.get("finetuned_prediction") or f_row.get("prediction") or "")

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
    if not app.state.base_loaded or app.state.model is None or app.state.tokenizer is None:
        detail = app.state.load_reason or f"Base model '{BASE_MODEL_ID}' is not loaded."
        raise HTTPException(status_code=503, detail=detail)
    return app.state.model, app.state.tokenizer


def _ensure_model_ready() -> tuple[Any, Any]:
    model, tokenizer = _ensure_base_ready()
    if not app.state.adapter_loaded:
        detail = app.state.load_reason or (
            f"Adapter not loaded. Expected directory at '{app.state.adapter_path}'."
        )
        raise HTTPException(status_code=503, detail=detail)
    return model, tokenizer


def _generate_base(
    model: Any, tokenizer: Any, chat_messages: list[dict[str, str]], max_new_tokens: int
) -> ModelOutput:
    if app.state.adapter_loaded and hasattr(model, "disable_adapter"):
        with model.disable_adapter():
            return _generate_from_messages(model, tokenizer, chat_messages, max_new_tokens)
    return _generate_from_messages(model, tokenizer, chat_messages, max_new_tokens)


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    model, tokenizer = _ensure_model_ready()
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question must not be empty.")

    msgs = [{"role": "user", "content": question}]
    base_out = _generate_base(model, tokenizer, msgs, req.max_new_tokens)
    ft_out = _generate_from_messages(model, tokenizer, msgs, req.max_new_tokens)
    ref_answer = (req.reference_answer or "").strip() or _find_test_reference(question)
    metric_rows = _build_single_metrics(ref_answer, base_out.answer, ft_out.answer) if ref_answer else None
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
        model, tokenizer = _ensure_base_ready()
        base_out = _generate_base(model, tokenizer, history, req.max_new_tokens)
        ft_out: ModelOutput | None = None
        metric_rows = _build_single_metrics(ref_answer, base_out.answer, None) if ref_answer else None
        return ChatResponse(
            question=question,
            mode=req.mode,
            reference_answer=ref_answer,
            base=base_out,
            fine_tuned=ft_out,
            metrics=metric_rows,
        )

    model, tokenizer = _ensure_model_ready()
    base_out = _generate_base(model, tokenizer, history, req.max_new_tokens) if req.mode == "compare" else None
    ft_out = _generate_from_messages(model, tokenizer, history, req.max_new_tokens)
    metric_rows = (
        _build_single_metrics(ref_answer, base_out.answer if base_out else None, ft_out.answer)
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
