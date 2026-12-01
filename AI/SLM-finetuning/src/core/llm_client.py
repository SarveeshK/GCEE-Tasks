import asyncio
from dataclasses import dataclass, field
import json
import re
import time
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
    """Classify OpenAI-compatible API exceptions for fail-fast and failover handling."""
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


def _parse_retry_after(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if raw is None:
        return None
    try:
        return max(1.0, float(raw))
    except ValueError:
        return None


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


async def print_pool_models(endpoints: tuple[LLMConfig, ...]) -> None:
    """Fetch and print active model IDs for each configured endpoint in the pool."""
    for cfg in endpoints:
        try:
            models = await fetch_active_models(cfg)
            print(f"[{cfg.name}] {cfg.base_url.rstrip('/')}/models ({len(models)} active):")
            for model_id in models:
                marker = " (configured)" if model_id == cfg.model else ""
                print(f"  - {model_id}{marker}")
        except Exception as exc:
            print(f"[{cfg.name}] Failed to query {cfg.base_url}: {exc}")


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


@dataclass
class _EndpointSlot:
    cfg: LLMConfig
    client: AsyncOpenAI
    semaphore: asyncio.Semaphore
    cooldown_until: float = 0.0
    disabled: bool = False
    consecutive_429: int = 0
    success_count: int = 0
    rate_limit_count: int = 0
    error_count: int = 0
    _in_flight: int = field(default=0, repr=False)


class AsyncEndpointPool:
    """Round-robin async pool across multiple OpenAI-compatible API endpoints with 429 cooldown failover."""

    def __init__(
        self,
        endpoints: tuple[LLMConfig, ...],
        base_cooldown_sec: float = 30.0,
        max_cooldown_sec: float = 240.0,
    ) -> None:
        if not endpoints:
            raise ValueError("AsyncEndpointPool requires at least one endpoint.")
        self._slots = [
            _EndpointSlot(
                cfg=cfg,
                client=AsyncOpenAI(
                    api_key=cfg.api_key,
                    base_url=cfg.base_url,
                    default_headers={"X-Title": "CCAC-OGMP-SLM-Pipeline"},
                ),
                semaphore=asyncio.Semaphore(cfg.max_concurrency),
            )
            for cfg in endpoints
        ]
        self._base_cooldown_sec = base_cooldown_sec
        self._max_cooldown_sec = max_cooldown_sec
        self._cursor = 0
        self._lock = asyncio.Lock()

    @property
    def active_count(self) -> int:
        return sum(1 for s in self._slots if not s.disabled)

    @property
    def total_capacity(self) -> int:
        return sum(s.cfg.max_concurrency for s in self._slots if not s.disabled)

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
        wait=wait_exponential(min=2, max=20),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    async def _invoke_slot(
        self, slot: _EndpointSlot, system_prompt: str, user_prompt: str, temperature: float
    ) -> Any:
        kwargs: dict[str, Any] = {
            "model": slot.cfg.model,
            "temperature": temperature,
            "max_tokens": 4096,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        lower_model = slot.cfg.model.lower()
        if "gpt-oss" in lower_model:
            kwargs["reasoning_effort"] = "low"
        elif "qwen" in lower_model:
            kwargs["reasoning_effort"] = "none"

        response = await slot.client.chat.completions.create(**kwargs)
        content = (response.choices[0].message.content or "").strip()
        if not content:
            raise ValueError("Empty response from model")
        return extract_json(content)

    async def _acquire_ready_slot(self) -> _EndpointSlot:
        while True:
            async with self._lock:
                enabled = [s for s in self._slots if not s.disabled]
                if not enabled:
                    raise RuntimeError(
                        "All configured API endpoints are disabled (401/404). Check endpoints.json or .env."
                    )

                now = time.monotonic()
                n = len(self._slots)
                for offset in range(n):
                    idx = (self._cursor + offset) % n
                    slot = self._slots[idx]
                    if (
                        not slot.disabled
                        and now >= slot.cooldown_until
                        and slot._in_flight < slot.cfg.max_concurrency
                    ):
                        slot._in_flight += 1
                        self._cursor = (idx + 1) % n
                        return slot

                non_cooling = [s for s in enabled if now >= s.cooldown_until]
                if non_cooling:
                    wait_sec = 0.25
                else:
                    earliest = min(s.cooldown_until for s in enabled)
                    wait_sec = min(max(0.5, earliest - now), 5.0)

            await asyncio.sleep(wait_sec)

    async def generate_json(
        self, system_prompt: str, user_prompt: str, temperature: float = 0.3
    ) -> Any:
        max_attempts = max(len(self._slots) * 3, 6)
        content_retries = 0
        last_exc: Exception | None = None

        for _ in range(max_attempts):
            slot = await self._acquire_ready_slot()
            try:
                async with slot.semaphore:
                    try:
                        result = await self._invoke_slot(slot, system_prompt, user_prompt, temperature)
                        slot.consecutive_429 = 0
                        slot.success_count += 1
                        if slot.cfg.request_delay_sec > 0:
                            await asyncio.sleep(slot.cfg.request_delay_sec)
                        return result
                    except Exception as exc:
                        last_exc = exc
                        err_kind = classify_llm_error(exc)
                        if err_kind in ("auth_error", "not_found"):
                            slot.disabled = True
                            slot.error_count += 1
                            print(
                                f"\n[ENDPOINT DISABLED] {slot.cfg.name} ({slot.cfg.model}) "
                                f"hit {err_kind}: {exc}"
                            )
                        elif err_kind == "rate_limited":
                            slot.consecutive_429 += 1
                            slot.rate_limit_count += 1
                            retry_after = _parse_retry_after(exc)
                            backoff = min(
                                self._base_cooldown_sec * (2 ** min(slot.consecutive_429 - 1, 3)),
                                self._max_cooldown_sec,
                            )
                            cooldown = retry_after if retry_after is not None else backoff
                            slot.cooldown_until = time.monotonic() + cooldown
                            print(
                                f"\n[429 COOLDOWN] {slot.cfg.name} ({slot.cfg.model}) "
                                f"cooling down {cooldown:.0f}s; routing to next endpoint."
                            )
                        elif isinstance(exc, (ValueError, json.JSONDecodeError)) and content_retries < 3:
                            content_retries += 1
                            slot.error_count += 1
                            print(
                                f"\n[RETRY CONTENT] {slot.cfg.name} returned invalid/empty JSON; "
                                f"retrying on next endpoint ({content_retries}/3)."
                            )
                        else:
                            slot.error_count += 1
                            raise
            finally:
                async with self._lock:
                    slot._in_flight = max(0, slot._in_flight - 1)

        raise RuntimeError(
            f"Exhausted {max_attempts} failover attempts across endpoint pool: {last_exc}"
        )

    def summary(self) -> str:
        parts = [
            f"{s.cfg.name}(ok={s.success_count},429={s.rate_limit_count},err={s.error_count}{',OFF' if s.disabled else ''})"
            for s in self._slots
        ]
        return " | ".join(parts)

    async def close(self) -> None:
        await asyncio.gather(*(s.client.close() for s in self._slots), return_exceptions=True)
