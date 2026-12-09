"""FastAPI application entrypoint defining startup, middleware, and all API routes."""

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from backend.config import BASE_MODEL_ID, STAGE_FILES, load_jsonl
from backend.evaluation import evaluate_turn_outputs, find_test_reference, get_benchmark_response
from backend.model_service import (
    ensure_base_ready,
    ensure_finetuned_ready,
    generate_base,
    generate_from_messages,
    load_models_into_state,
    unload_models_from_state,
)
from backend.schemas import (
    BenchmarkResponse,
    ChatRequest,
    ChatResponse,
    HealthResponse,
    PipelineSampleResponse,
    PipelineStatsResponse,
    PredictRequest,
    PredictResponse,
    StageStat,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load Base and Fine-Tuned models on startup and release them on shutdown."""
    load_models_into_state(app.state)
    yield
    unload_models_from_state(app.state)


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
    state = app.state
    return HealthResponse(
        status="ok",
        device=getattr(state, "device", "unknown"),
        base_model=BASE_MODEL_ID,
        base_loaded=bool(getattr(state, "base_loaded", False)),
        model_mode=getattr(state, "model_mode", "base_only"),
        finetuned_path=getattr(state, "finetuned_path", ""),
        finetuned_loaded=bool(getattr(state, "finetuned_loaded", False)),
        adapter_path=getattr(state, "adapter_path", ""),
        adapter_loaded=bool(getattr(state, "adapter_loaded", False)),
        load_reason=getattr(state, "load_reason", ""),
    )


@app.get("/pipeline/stats", response_model=PipelineStatsResponse)
def pipeline_stats() -> PipelineStatsResponse:
    loaded = {name: load_jsonl(path) for name, path in STAGE_FILES.items()}
    stages = {
        name: StageStat(count=len(rows), keys=sorted(rows[0].keys()) if rows else [])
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
    rows = load_jsonl(STAGE_FILES[stage])
    if not rows:
        raise HTTPException(status_code=404, detail=f"No records found for stage '{stage}'.")
    if index >= len(rows):
        raise HTTPException(
            status_code=400,
            detail=f"Index {index} out of range for stage '{stage}' (total={len(rows)}).",
        )
    return PipelineSampleResponse(stage=stage, index=index, total=len(rows), record=rows[index])


@app.get("/benchmark", response_model=BenchmarkResponse)
def benchmark(index: int = Query(default=0, ge=0)) -> BenchmarkResponse:
    return get_benchmark_response(index)


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    ft_model, ft_tokenizer = ensure_finetuned_ready(app.state)
    base_model, base_tokenizer = ensure_base_ready(app.state)
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question must not be empty.")

    msgs = [{"role": "user", "content": question}]
    base_out = generate_base(app.state, base_model, base_tokenizer, msgs, req.max_new_tokens)
    ft_out = generate_from_messages(ft_model, ft_tokenizer, msgs, req.max_new_tokens)
    ref_answer = (req.reference_answer or "").strip() or find_test_reference(question)
    metrics, judge_winner, judge_reason = evaluate_turn_outputs(
        question, ref_answer, base_out.answer, ft_out.answer, use_llm_judge=True
    )
    return PredictResponse(
        question=question,
        reference_answer=ref_answer,
        base=base_out,
        fine_tuned=ft_out,
        metrics=metrics,
        judge_winner=judge_winner,
        judge_reason=judge_reason,
    )


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    history = [{"role": m.role, "content": m.content.strip()} for m in req.messages if m.content.strip()]
    if not history or history[-1]["role"] != "user":
        raise HTTPException(status_code=400, detail="Last chat message must be a non-empty user turn.")

    question = history[-1]["content"]
    ref_answer = (req.reference_answer or "").strip() or find_test_reference(question)

    if req.mode == "base":
        base_model, base_tokenizer = ensure_base_ready(app.state)
        base_out = generate_base(app.state, base_model, base_tokenizer, history, req.max_new_tokens)
        metrics, _, _ = evaluate_turn_outputs(question, ref_answer, base_out.answer, None, use_llm_judge=True)
        return ChatResponse(
            question=question,
            mode=req.mode,
            reference_answer=ref_answer,
            base=base_out,
            fine_tuned=None,
            metrics=metrics,
        )

    ft_model, ft_tokenizer = ensure_finetuned_ready(app.state)
    base_out = None
    if req.mode == "compare":
        base_model, base_tokenizer = ensure_base_ready(app.state)
        base_out = generate_base(app.state, base_model, base_tokenizer, history, req.max_new_tokens)
    ft_out = generate_from_messages(ft_model, ft_tokenizer, history, req.max_new_tokens)
    metrics, judge_winner, judge_reason = evaluate_turn_outputs(
        question,
        ref_answer,
        base_out.answer if base_out else None,
        ft_out.answer,
        use_llm_judge=True,
    )
    return ChatResponse(
        question=question,
        mode=req.mode,
        reference_answer=ref_answer,
        base=base_out,
        fine_tuned=ft_out,
        metrics=metrics,
        judge_winner=judge_winner,
        judge_reason=judge_reason,
    )
