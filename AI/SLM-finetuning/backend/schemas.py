"""Pydantic request and response models for the FastAPI backend."""

from typing import Any, Literal

from pydantic import BaseModel, Field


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
    judge_winner: str | None = None
    judge_reason: str | None = None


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
    judge_winner: str | None = None
    judge_reason: str | None = None
