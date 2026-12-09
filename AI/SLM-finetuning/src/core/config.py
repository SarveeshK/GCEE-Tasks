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


def _invalid(value: str) -> bool:
    u = value.strip().upper()
    return not u or "PASTE_" in u or u.startswith("<")


def load_endpoints(endpoints_file: Path = Path("endpoints.json")) -> tuple[LLMConfig, ...]:
    delay = max(0.0, float(os.getenv("REQUEST_DELAY_SEC", "3.0")))
    loaded: list[LLMConfig] = []

    if endpoints_file.exists():
        raw = json.loads(endpoints_file.read_text(encoding="utf-8"))
        entries = raw.get("endpoints", []) if isinstance(raw, dict) else raw
        for idx, item in enumerate(entries, start=1):
            if not isinstance(item, dict) or item.get("enabled", True) is False:
                continue
            url, key, model = str(item.get("base_url", "")).strip(), str(item.get("api_key", "")).strip(), str(item.get("model", "")).strip()
            if _invalid(url) or _invalid(key) or _invalid(model):
                continue
            loaded.append(LLMConfig(
                api_key=key,
                base_url=url,
                model=model,
                name=str(item.get("name") or f"endpoint_{idx:02d}").strip(),
                max_concurrency=max(1, int(item.get("max_concurrency", 1))),
                request_delay_sec=max(0.0, float(item.get("request_delay_sec", delay))),
            ))

    if loaded:
        return tuple(loaded)

    key, url, model = os.getenv("GENERATOR_API_KEY", "").strip(), os.getenv("GENERATOR_BASE_URL", "").strip(), os.getenv("GENERATOR_MODEL", "").strip()
    if key and url and model:
        return (LLMConfig(api_key=key, base_url=url, model=model, name="env_generator", request_delay_sec=delay),)

    raise ValueError(f"No valid API endpoints found in '{endpoints_file}' or .env.")
