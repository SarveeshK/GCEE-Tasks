import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class LLMConfig:
    api_key: str
    base_url: str
    model: str
    fallback_models: tuple[str, ...] = ()


@dataclass(frozen=True)
class PipelineConfig:
    generator: LLMConfig
    judge: LLMConfig
    embed_model: str = "BAAI/bge-base-en-v1.5"
    chunk_size_words: int = 450
    chunk_overlap_words: int = 75
    min_page_words: int = 35
    min_tail_words: int = 45
    max_concurrency: int = 1
    request_delay_sec: float = 3.0
    grounding_min_sim: float = 0.65
    dedup_auto_drop: float = 0.88
    dedup_judge_min: float = 0.82
    data_dir: Path = Path("data")


def _parse_fallback_models(raw: str, primary: str) -> tuple[str, ...]:
    """Parse a comma-separated list of fallback model IDs, deduplicated against primary."""
    seen = {primary}
    models: list[str] = []
    for item in raw.split(","):
        candidate = item.strip()
        if candidate and candidate not in seen:
            seen.add(candidate)
            models.append(candidate)
    return tuple(models)


def load_config() -> PipelineConfig:
    gen_key = os.getenv("GENERATOR_API_KEY", "").strip()
    judge_key = os.getenv("JUDGE_API_KEY", "").strip()
    if not gen_key or not judge_key:
        raise ValueError("Missing GENERATOR_API_KEY or JUDGE_API_KEY in .env")

    gen_model = os.getenv("GENERATOR_MODEL", "nvidia/nemotron-3-ultra-550b-a55b:free").strip()
    judge_model = os.getenv("JUDGE_MODEL", "openai/gpt-oss-120b").strip()
    request_delay_sec = max(0.0, float(os.getenv("REQUEST_DELAY_SEC", "3.0")))

    return PipelineConfig(
        generator=LLMConfig(
            api_key=gen_key,
            base_url=os.getenv("GENERATOR_BASE_URL", "https://openrouter.ai/api/v1").strip(),
            model=gen_model,
            fallback_models=_parse_fallback_models(
                os.getenv("GENERATOR_FALLBACK_MODELS", ""), gen_model
            ),
        ),
        judge=LLMConfig(
            api_key=judge_key,
            base_url=os.getenv("JUDGE_BASE_URL", "https://openrouter.ai/api/v1").strip(),
            model=judge_model,
            fallback_models=_parse_fallback_models(
                os.getenv("JUDGE_FALLBACK_MODELS", ""), judge_model
            ),
        ),
        request_delay_sec=request_delay_sec,
    )
