import asyncio
import json
import re
from typing import Any

import httpx
from openai import (
    AsyncOpenAI,
    AuthenticationError,
    BadRequestError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
)
from tenacity import retry, retry_if_not_exception_type, stop_after_attempt, wait_exponential

from src.core.config import LLMConfig

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


def classify_llm_error(exc: Exception) -> str:
    """Classify OpenAI-compatible API exceptions for fail-fast and model-rotation handling."""
    if isinstance(exc, (AuthenticationError, PermissionDeniedError)):
        return "auth_error"
    if isinstance(exc, NotFoundError):
        return "not_found"
    if isinstance(exc, RateLimitError):
        return "rate_limited"

    err_str = str(exc)
    lower = err_str.lower()
    if "authenticationerror" in lower or "401" in err_str or "invalid api key" in lower:
        return "auth_error"
    if (
        "notfounderror" in lower
        or "404" in err_str
        or "model_not_found" in lower
        or "does not exist" in lower
    ):
        return "not_found"
    if "ratelimiterror" in lower or "429" in err_str:
        return "rate_limited"
    return "error"


async def fetch_active_models(cfg: LLMConfig, timeout: float = 15.0) -> list[str]:
    """Query {base_url}/models and return active model IDs available for the API key."""
    url = f"{cfg.base_url.rstrip('/')}/models"
    headers = {"Authorization": f"Bearer {cfg.api_key}"}
    async with httpx.AsyncClient(timeout=timeout) as http_client:
        response = await http_client.get(url, headers=headers)
        response.raise_for_status()
        payload = response.json()

    items = payload.get("data", []) if isinstance(payload, dict) else []
    model_ids = [
        str(item["id"])
        for item in items
        if isinstance(item, dict) and item.get("id") and item.get("active", True) is not False
    ]
    return sorted(model_ids)


async def print_active_models(role: str, cfg: LLMConfig) -> list[str]:
    """Fetch and print active model IDs for a configured LLM role."""
    models = await fetch_active_models(cfg)
    print(f"[{role}] Active models at {cfg.base_url.rstrip('/')}/models ({len(models)}):")
    for model_id in models:
        marker = " (configured)" if model_id == cfg.model else ""
        print(f"  - {model_id}{marker}")
    return models


def extract_json(raw_text: str) -> Any:
    """Safely parses JSON even if the model wraps it in markdown fences or extra text."""
    text = raw_text.strip()
    match = _JSON_BLOCK_RE.search(text)
    if match:
        text = match.group(1).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        for open_ch, close_ch in (("[", "]"), ("{", "}")):
            start = text.find(open_ch)
            end = text.rfind(close_ch)
            if start != -1 and end != -1 and end > start:
                return json.loads(text[start : end + 1])
        raise


class AsyncLLMClient:
    """Rate-limited, retry-enabled async wrapper for OpenRouter / OpenAI-compatible APIs."""

    def __init__(self, cfg: LLMConfig, max_concurrency: int = 2, min_delay: float = 1.5) -> None:
        self.model = cfg.model
        self._min_delay = min_delay
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._client = AsyncOpenAI(
            api_key=cfg.api_key,
            base_url=cfg.base_url,
            default_headers={"X-Title": "CCAC-OGMP-SLM-Pipeline"},
        )

    @retry(
        retry=retry_if_not_exception_type(
            (
                AuthenticationError,
                PermissionDeniedError,
                NotFoundError,
                BadRequestError,
                RateLimitError,
            )
        ),
        wait=wait_exponential(min=2, max=30),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    async def _call_api(self, system_prompt: str, user_prompt: str, temperature: float) -> Any:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "temperature": temperature,
            "max_tokens": 4096,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if "gpt-oss" in self.model:
            kwargs["reasoning_effort"] = "low"
        elif "qwen" in self.model:
            kwargs["reasoning_effort"] = "none"

        response = await self._client.chat.completions.create(**kwargs)
        content = (response.choices[0].message.content or "").strip()
        if not content:
            raise ValueError("Empty response from model")
        return extract_json(content)

    async def generate_json(
        self, system_prompt: str, user_prompt: str, temperature: float = 0.2
    ) -> Any:
        async with self._semaphore:
            result = await self._call_api(system_prompt, user_prompt, temperature)
            if self._min_delay > 0:
                await asyncio.sleep(self._min_delay)
            return result

    async def close(self) -> None:
        await self._client.close()


class ModelRotator:
    """Tracks primary + fallback models and rotates AsyncLLMClient on 404 or 5x 429."""

    def __init__(self, cfg: LLMConfig, max_consecutive_rate_limits: int = 5) -> None:
        self.candidates = [cfg.model, *cfg.fallback_models]
        self.index = 0
        self.consecutive_rate_limits = 0
        self.max_consecutive_rate_limits = max_consecutive_rate_limits

    @property
    def current_model(self) -> str:
        return self.candidates[self.index]

    def rotate(self, client: AsyncLLMClient, reason: str) -> str | None:
        if self.index + 1 >= len(self.candidates):
            return None
        prev = self.current_model
        self.index += 1
        self.consecutive_rate_limits = 0
        client.model = self.current_model
        print(f"\n[ROTATE] {reason} Switching model '{prev}' -> '{client.model}'.")
        return client.model

    def record_success(self) -> None:
        self.consecutive_rate_limits = 0

    def handle_error(self, client: AsyncLLMClient, status: str) -> str:
        """Return 'retry_same', 'rotated', 'stop_rate_limited', 'fail_fast', or 'skip'."""
        if status == "auth_error":
            return "fail_fast"
        if status == "not_found":
            if self.rotate(client, f"NotFoundError (404) on '{client.model}'."):
                return "rotated"
            return "fail_fast"
        if status == "rate_limited":
            self.consecutive_rate_limits += 1
            if self.consecutive_rate_limits >= self.max_consecutive_rate_limits:
                if self.rotate(
                    client,
                    f"{self.max_consecutive_rate_limits} consecutive RateLimitErrors (429) on '{client.model}'.",
                ):
                    return "rotated"
                return "stop_rate_limited"
            return "retry_same"
        self.consecutive_rate_limits = 0
        return "skip"