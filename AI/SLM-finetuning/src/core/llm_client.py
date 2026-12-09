import asyncio
from dataclasses import dataclass, field
import json
import re
import time
from typing import Any

import httpx
from openai import AsyncOpenAI, AuthenticationError, BadRequestError, NotFoundError, PermissionDeniedError, RateLimitError

from src.core.config import LLMConfig

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


def classify_llm_error(exc: Exception) -> str:
    if isinstance(exc, (AuthenticationError, PermissionDeniedError)):
        return "auth_error"
    if isinstance(exc, NotFoundError):
        return "not_found"
    if isinstance(exc, RateLimitError):
        return "rate_limited"
    s, low = str(exc), str(exc).lower()
    if "401" in s or "invalid api key" in low:
        return "auth_error"
    if "404" in s or "model_not_found" in low or "does not exist" in low:
        return "not_found"
    if "429" in s or "rate" in low:
        return "rate_limited"
    return "error"


def extract_json(raw_text: str) -> Any:
    text = raw_text.strip()
    m = _JSON_BLOCK_RE.search(text)
    if m:
        text = m.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        for open_ch, close_ch in (("[", "]"), ("{", "}")):
            start, end = text.find(open_ch), text.rfind(close_ch)
            if start != -1 and end > start:
                return json.loads(text[start : end + 1])
        raise


async def print_pool_models(endpoints: tuple[LLMConfig, ...]) -> None:
    async with httpx.AsyncClient(timeout=15.0) as client:
        for cfg in endpoints:
            try:
                resp = await client.get(f"{cfg.base_url.rstrip('/')}/models", headers={"Authorization": f"Bearer {cfg.api_key}"})
                resp.raise_for_status()
                items = resp.json().get("data", [])
                ids = sorted(str(i["id"]) for i in items if isinstance(i, dict) and i.get("id") and i.get("active", True) is not False)
                print(f"[{cfg.name}] ({len(ids)} active): " + ", ".join(ids[:10]))
            except Exception as exc:
                print(f"[{cfg.name}] Failed: {exc}")


@dataclass
class _Slot:
    cfg: LLMConfig
    client: AsyncOpenAI
    sem: asyncio.Semaphore
    cooldown_until: float = 0.0
    disabled: bool = False
    ok: int = 0
    err: int = 0
    in_flight: int = field(default=0, repr=False)


class AsyncEndpointPool:
    def __init__(self, endpoints: tuple[LLMConfig, ...]) -> None:
        if not endpoints:
            raise ValueError("AsyncEndpointPool requires at least one endpoint.")
        self._slots = [_Slot(c, AsyncOpenAI(api_key=c.api_key, base_url=c.base_url), asyncio.Semaphore(c.max_concurrency)) for c in endpoints]
        self._cursor = 0
        self._lock = asyncio.Lock()

    @property
    def total_capacity(self) -> int:
        return sum(s.cfg.max_concurrency for s in self._slots if not s.disabled)

    async def _next_slot(self) -> _Slot:
        while True:
            async with self._lock:
                active = [s for s in self._slots if not s.disabled]
                if not active:
                    raise RuntimeError("All configured API endpoints are disabled (401/404).")
                now, n = time.monotonic(), len(self._slots)
                for offset in range(n):
                    idx = (self._cursor + offset) % n
                    s = self._slots[idx]
                    if not s.disabled and now >= s.cooldown_until and s.in_flight < s.cfg.max_concurrency:
                        s.in_flight += 1
                        self._cursor = (idx + 1) % n
                        return s
                wait = 0.25 if any(now >= s.cooldown_until for s in active) else min(max(0.5, min(s.cooldown_until for s in active) - now), 5.0)
            await asyncio.sleep(wait)

    async def generate_json(self, system_prompt: str, user_prompt: str, temperature: float = 0.3) -> Any:
        attempts = max(len(self._slots) * 3, 6)
        last_exc: Exception | None = None

        for _ in range(attempts):
            slot = await self._next_slot()
            try:
                async with slot.sem:
                    kwargs: dict[str, Any] = {
                        "model": slot.cfg.model,
                        "temperature": temperature,
                        "max_tokens": 4096,
                        "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
                    }
                    low = slot.cfg.model.lower()
                    if "gpt-oss" in low:
                        kwargs["reasoning_effort"] = "low"
                    elif "qwen" in low:
                        kwargs["reasoning_effort"] = "none"

                    try:
                        resp = await slot.client.chat.completions.create(**kwargs)
                        text = (resp.choices[0].message.content or "").strip()
                        if not text:
                            raise ValueError("Empty response")
                        data = extract_json(text)
                        slot.ok += 1
                        if slot.cfg.request_delay_sec > 0:
                            await asyncio.sleep(slot.cfg.request_delay_sec)
                        return data
                    except Exception as exc:
                        last_exc = exc
                        kind = classify_llm_error(exc)
                        slot.err += 1
                        if kind in ("auth_error", "not_found"):
                            slot.disabled = True
                            print(f"\n[DISABLED] {slot.cfg.name}: {exc}")
                        elif kind == "rate_limited":
                            slot.cooldown_until = time.monotonic() + 30.0
                            print(f"\n[429 COOLDOWN] {slot.cfg.name} pausing 30s.")
                        elif isinstance(exc, (BadRequestError,)):
                            raise
                        elif not isinstance(exc, (ValueError, json.JSONDecodeError)):
                            await asyncio.sleep(2.0)
            finally:
                async with self._lock:
                    slot.in_flight = max(0, slot.in_flight - 1)

        raise RuntimeError(f"Exhausted {attempts} API attempts: {last_exc}")

    def summary(self) -> str:
        return " | ".join(f"{s.cfg.name}(ok={s.ok},err={s.err}{',OFF' if s.disabled else ''})" for s in self._slots)

    async def close(self) -> None:
        await asyncio.gather(*(s.client.close() for s in self._slots), return_exceptions=True)
