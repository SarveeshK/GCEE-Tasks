from contextlib import asynccontextmanager
import importlib.util
import json
import os
import time
from pathlib import Path
from typing import Any, Literal

os.environ.setdefault("HF_HOME", r"S:\.cache\huggingface")

import torch
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from rouge_score import rouge_scorer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
BASE_MODEL_ID = "Qwen/Qwen3-0.6B"
DEFAULT_ADAPTER_REL = "models/qwen3-0.6b-lora"
SYSTEM_PROMPT = (
    "You are a knowledgeable assistant specializing in sustainable energy, "
    "green computing, and carbon-aware AI systems. Answer clearly and accurately."
)

STAGE_FILES: dict[str, Path] = {
    "chunks": DATA_DIR / "chunks" / "general_chunks.jsonl",
    "raw_qa": DATA_DIR / "raw_qa" / "general_raw_qa.jsonl",
    "curated_qa": DATA_DIR / "curated_qa" / "general_curated_qa.jsonl",
    "train": DATA_DIR / "final" / "train.jsonl",
    "val": DATA_DIR / "final" / "val.jsonl",
    "test": DATA_DIR / "final" / "test.jsonl",
    "ogmp_chunks": DATA_DIR / "chunks" / "ogmp_chunks.jsonl",
}

EVAL_SEARCH_DIRS = [
    PROJECT_ROOT,
    DATA_DIR / "eval",
    DATA_DIR / "final",
    PROJECT_ROOT / "colab",
]


class HealthResponse(BaseModel):
    status: str
    device: str
    base_model: str
    adapter_path: str
    adapter_loaded: bool


class StageStat(BaseModel):
    count: int
    keys: list[str]


class PipelineStatsResponse(BaseModel):
    general_chunks: int
    raw_qa: int
    curated_qa: int
    train: int
    val: int
    test: int
    ogmp_chunks: int
    stages: dict[str, StageStat]


class PipelineSampleResponse(BaseModel):
    stage: str
    index: int
    total: int
    record: dict[str, Any]


class RougeMetricRow(BaseModel):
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
    sample_metrics: list[RougeMetricRow]


class BenchmarkResponse(BaseModel):
    eval_files_found: bool
    total_samples: int
    baseline_file: str | None
    finetuned_file: str | None
    rouge_metrics: list[RougeMetricRow]
    sample: BenchmarkSample | None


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
    rouge_metrics: list[RougeMetricRow] | None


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


_ROUGE_SCORER = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)


def _compute_rouge_averages(rows: list[dict[str, Any]], pred_key: str) -> dict[str, float]:
    totals = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    for row in rows:
        ref = str(row.get("reference_answer") or row.get("reference") or "")
        pred = str(row.get(pred_key) or row.get("prediction") or "")
        scores = _ROUGE_SCORER.score(ref, pred)
        for key in totals:
            totals[key] += scores[key].fmeasure
    denom = max(len(rows), 1)
    return {key: val / denom for key, val in totals.items()}


def _build_rouge_rows(ref: str, base_pred: str, ft_pred: str) -> list[RougeMetricRow]:
    base_scores = _ROUGE_SCORER.score(ref, base_pred)
    ft_scores = _ROUGE_SCORER.score(ref, ft_pred)
    return [
        RougeMetricRow(
            metric=label,
            base_model=f"{base_scores[key].fmeasure:.4f}",
            fine_tuned_model=f"{ft_scores[key].fmeasure:.4f}",
            delta=f"{ft_scores[key].fmeasure - base_scores[key].fmeasure:+.4f}",
        )
        for key, label in [("rouge1", "ROUGE-1"), ("rouge2", "ROUGE-2"), ("rougeL", "ROUGE-L")]
    ]


def _find_test_reference(question: str) -> str | None:
    target = question.strip()
    for row in _load_jsonl(STAGE_FILES["test"]):
        msgs = row.get("messages", [])
        user_msg = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
        if user_msg.strip() == target:
            asst_msg = next((m.get("content", "") for m in msgs if m.get("role") == "assistant"), "")
            return asst_msg.strip() or None
    return None


def _generate_answer(model: Any, tokenizer: Any, question: str, max_new_tokens: int) -> ModelOutput:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question.strip()},
    ]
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
    app.state.adapter_loaded = False
    app.state.model = None
    app.state.tokenizer = None
    app.state.load_reason = ""

    if not adapter_path.exists():
        app.state.load_reason = (
            f"LoRA adapter directory not found at '{adapter_path}'. "
            "Running in data-only mode."
        )
    elif importlib.util.find_spec("peft") is None:
        app.state.load_reason = (
            "Python package 'peft' is not installed in the active environment. "
            "Running in data-only mode."
        )
    else:
        hf_cache = os.environ["HF_HOME"]
        Path(hf_cache).mkdir(parents=True, exist_ok=True)
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype = torch.float16 if device == "cuda" else torch.float32
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, cache_dir=hf_cache)
        base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID,
            torch_dtype=dtype,
            cache_dir=hf_cache,
        )
        model = PeftModel.from_pretrained(base_model, str(adapter_path))
        model.to(device)
        model.eval()

        app.state.tokenizer = tokenizer
        app.state.model = model
        app.state.adapter_loaded = True

    yield

    app.state.model = None
    app.state.tokenizer = None


app = FastAPI(
    title="Closed-Book SLM Evaluation API",
    version="1.0.0",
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
        adapter_path=app.state.adapter_path,
        adapter_loaded=app.state.adapter_loaded,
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
        general_chunks=len(loaded["chunks"]),
        raw_qa=len(loaded["raw_qa"]),
        curated_qa=len(loaded["curated_qa"]),
        train=len(loaded["train"]),
        val=len(loaded["val"]),
        test=len(loaded["test"]),
        ogmp_chunks=len(loaded["ogmp_chunks"]),
        stages=stages,
    )


@app.get("/pipeline/sample", response_model=PipelineSampleResponse)
def pipeline_sample(
    stage: Literal["chunks", "raw_qa", "curated_qa", "train", "test"] = Query(default="curated_qa"),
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

    if not base_path or not ft_path:
        fallback_metrics = [
            RougeMetricRow(metric="ROUGE-1", base_model="Not recorded", fine_tuned_model="Not recorded", delta="Not recorded"),
            RougeMetricRow(metric="ROUGE-2", base_model="Not recorded", fine_tuned_model="Not recorded", delta="Not recorded"),
            RougeMetricRow(metric="ROUGE-L", base_model="0.1828", fine_tuned_model="0.4449", delta="+0.2621"),
        ]
        return BenchmarkResponse(
            eval_files_found=False,
            total_samples=0,
            baseline_file=str(base_path) if base_path else None,
            finetuned_file=str(ft_path) if ft_path else None,
            rouge_metrics=fallback_metrics,
            sample=None,
        )

    base_rows = _load_jsonl(base_path)
    ft_rows = _load_jsonl(ft_path)
    total = min(len(base_rows), len(ft_rows))
    if total == 0:
        raise HTTPException(status_code=404, detail="Evaluation output files are empty.")
    if index >= total:
        raise HTTPException(status_code=400, detail=f"Index {index} out of range (total={total}).")

    base_scores = _compute_rouge_averages(base_rows, "base_prediction")
    ft_scores = _compute_rouge_averages(ft_rows, "finetuned_prediction")
    rouge_metrics = [
        RougeMetricRow(
            metric=label,
            base_model=f"{base_scores[key]:.4f}",
            fine_tuned_model=f"{ft_scores[key]:.4f}",
            delta=f"{ft_scores[key] - base_scores[key]:+.4f}",
        )
        for key, label in [("rouge1", "ROUGE-1"), ("rouge2", "ROUGE-2"), ("rougeL", "ROUGE-L")]
    ]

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
        sample_metrics=_build_rouge_rows(ground_truth, base_answer, ft_answer),
    )
    return BenchmarkResponse(
        eval_files_found=True,
        total_samples=total,
        baseline_file=str(base_path),
        finetuned_file=str(ft_path),
        rouge_metrics=rouge_metrics,
        sample=sample,
    )


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    if not app.state.adapter_loaded or app.state.model is None or app.state.tokenizer is None:
        detail = app.state.load_reason or (
            f"Adapter not loaded. Expected directory at '{app.state.adapter_path}'."
        )
        raise HTTPException(status_code=503, detail=detail)

    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question must not be empty.")

    model = app.state.model
    tokenizer = app.state.tokenizer

    with model.disable_adapter():
        base_out = _generate_answer(model, tokenizer, question, req.max_new_tokens)

    ft_out = _generate_answer(model, tokenizer, question, req.max_new_tokens)
    ref_answer = (req.reference_answer or "").strip() or _find_test_reference(question)
    rouge_rows = _build_rouge_rows(ref_answer, base_out.answer, ft_out.answer) if ref_answer else None
    return PredictResponse(
        question=question,
        reference_answer=ref_answer,
        base=base_out,
        fine_tuned=ft_out,
        rouge_metrics=rouge_rows,
    )
