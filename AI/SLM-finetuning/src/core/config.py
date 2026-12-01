import json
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
    name: str = "default"
    max_concurrency: int = 1
    request_delay_sec: float = 3.0
    fallback_models: tuple[str, ...] = ()


@dataclass(frozen=True)
class PipelineConfig:
    endpoints: tuple[LLMConfig, ...]
    default_group: str = "ogmp"
    chunk_size_words: int = 450
    chunk_overlap_words: int = 75
    qa_passes: int = 12
    target_qa: int = 20000
    request_delay_sec: float = 3.0
    data_dir: Path = Path("data")
    endpoints_file: Path = Path("endpoints.json")


def _is_placeholder(value: str) -> bool:
    upper = value.strip().upper()
    return not upper or "PASTE_" in upper or upper.startswith("<")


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


def load_endpoints(endpoints_file: Path = Path("endpoints.json")) -> tuple[LLMConfig, ...]:
    """Load configured API endpoints from endpoints.json, falling back to .env GENERATOR_*."""
    default_delay = max(0.0, float(os.getenv("REQUEST_DELAY_SEC", "3.0")))
    loaded: list[LLMConfig] = []

    if endpoints_file.exists():
        raw_data = json.loads(endpoints_file.read_text(encoding="utf-8"))
        entries = raw_data.get("endpoints", []) if isinstance(raw_data, dict) else raw_data
        for idx, item in enumerate(entries, start=1):
            if not isinstance(item, dict) or item.get("enabled", True) is False:
                continue
            base_url = str(item.get("base_url", "")).strip()
            api_key = str(item.get("api_key", "")).strip()
            model = str(item.get("model", "")).strip()
            if _is_placeholder(base_url) or _is_placeholder(api_key) or _is_placeholder(model):
                continue
            loaded.append(
                LLMConfig(
                    name=str(item.get("name") or f"endpoint_{idx:02d}").strip(),
                    base_url=base_url,
                    api_key=api_key,
                    model=model,
                    max_concurrency=max(1, int(item.get("max_concurrency", 1))),
                    request_delay_sec=max(0.0, float(item.get("request_delay_sec", default_delay))),
                )
            )

    if loaded:
        return tuple(loaded)

    gen_key = os.getenv("GENERATOR_API_KEY", "").strip()
    gen_url = os.getenv("GENERATOR_BASE_URL", "").strip()
    gen_model = os.getenv("GENERATOR_MODEL", "").strip()
    if gen_key and gen_url and gen_model:
        return (
            LLMConfig(
                name="env_generator",
                api_key=gen_key,
                base_url=gen_url,
                model=gen_model,
                max_concurrency=1,
                request_delay_sec=default_delay,
                fallback_models=_parse_fallback_models(
                    os.getenv("GENERATOR_FALLBACK_MODELS", ""), gen_model
                ),
            ),
        )

    raise ValueError(
        f"No valid API endpoints found in '{endpoints_file}' and missing GENERATOR_* in .env."
    )


def load_config(endpoints_file: Path = Path("endpoints.json")) -> PipelineConfig:
    default_delay = max(0.0, float(os.getenv("REQUEST_DELAY_SEC", "3.0")))
    endpoints = load_endpoints(endpoints_file)
    return PipelineConfig(
        endpoints=endpoints,
        request_delay_sec=default_delay,
        endpoints_file=endpoints_file,
    )
