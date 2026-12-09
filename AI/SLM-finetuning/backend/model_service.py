import importlib.util
import os
from pathlib import Path
import time
from typing import Any

from fastapi import HTTPException
import torch

from backend.config import (
    BASE_MODEL_ID,
    DEFAULT_ADAPTER_REL,
    DEFAULT_FINETUNED_REL,
    PROJECT_ROOT,
    active_system_prompt,
    resolve_project_path,
)
from backend.schemas import ModelOutput


def _get_hf_cache() -> str:
    hf_cache = os.environ["HF_HOME"]
    try:
        Path(hf_cache).mkdir(parents=True, exist_ok=True)
        return hf_cache
    except OSError:
        fallback = str(PROJECT_ROOT / ".hf_cache")
        os.environ["HF_HOME"] = fallback
        Path(fallback).mkdir(parents=True, exist_ok=True)
        return fallback


def load_models_into_state(state: Any) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ft_path = resolve_project_path("FINETUNED_MODEL_PATH", DEFAULT_FINETUNED_REL)
    adapter_path = resolve_project_path("ADAPTER_PATH", DEFAULT_ADAPTER_REL)

    state.device = device
    state.finetuned_path = str(ft_path)
    state.adapter_path = str(adapter_path)
    state.model_mode = "base_only"
    state.base_loaded = state.finetuned_loaded = state.adapter_loaded = False
    state.base_model = state.base_tokenizer = state.ft_model = state.ft_tokenizer = None
    state.load_reason = ""

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        hf_cache = _get_hf_cache()
        dtype = torch.float16 if device == "cuda" else torch.float32

        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, cache_dir=hf_cache)
        base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, dtype=dtype, cache_dir=hf_cache)
        base_model.to(device).eval()

        state.base_tokenizer, state.base_model, state.base_loaded = tokenizer, base_model, True

        has_standalone = (ft_path / "config.json").exists() and not (ft_path / "adapter_config.json").exists()
        if has_standalone:
            state.ft_tokenizer = AutoTokenizer.from_pretrained(str(ft_path))
            ft_model = AutoModelForCausalLM.from_pretrained(str(ft_path), dtype=dtype)
            ft_model.to(device).eval()
            state.ft_model = ft_model
            state.finetuned_loaded = state.adapter_loaded = True
            state.model_mode = "standalone"
        elif adapter_path.exists() and importlib.util.find_spec("peft") is not None:
            from peft import PeftModel

            peft_model = PeftModel.from_pretrained(base_model, str(adapter_path))
            peft_model.to(device).eval()
            state.base_model = state.ft_model = peft_model
            state.ft_tokenizer = tokenizer
            state.finetuned_loaded = state.adapter_loaded = True
            state.model_mode = "lora_adapter"
        else:
            state.load_reason = f"Fine-tuned model not found at '{ft_path}'. Running in base-only mode."
    except Exception as exc:
        state.load_reason = f"Failed to load model(s): {exc}"


def unload_models_from_state(state: Any) -> None:
    state.base_model = state.base_tokenizer = state.ft_model = state.ft_tokenizer = None


def ensure_base_ready(state: Any) -> tuple[Any, Any]:
    if not getattr(state, "base_loaded", False) or not state.base_model or not state.base_tokenizer:
        raise HTTPException(status_code=503, detail=getattr(state, "load_reason", "") or f"Base model '{BASE_MODEL_ID}' is not loaded.")
    return state.base_model, state.base_tokenizer


def ensure_finetuned_ready(state: Any) -> tuple[Any, Any]:
    ensure_base_ready(state)
    ft_ready = bool(getattr(state, "finetuned_loaded", False) or getattr(state, "adapter_loaded", False))
    if not ft_ready or not state.ft_model or not state.ft_tokenizer:
        raise HTTPException(
            status_code=503,
            detail=getattr(state, "load_reason", "") or f"Fine-tuned model not loaded from '{state.finetuned_path}'.",
        )
    return state.ft_model, state.ft_tokenizer


def generate_from_messages(
    model: Any, tokenizer: Any, chat_messages: list[dict[str, str]], max_new_tokens: int
) -> ModelOutput:
    messages = [{"role": "system", "content": active_system_prompt()}, *chat_messages]
    encoded = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, enable_thinking=False, return_tensors="pt"
    ).to(model.device)

    input_ids = encoded["input_ids"] if hasattr(encoded, "input_ids") else encoded
    attention_mask = encoded.get("attention_mask", torch.ones_like(input_ids)) if hasattr(encoded, "input_ids") else torch.ones_like(input_ids)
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
    latency = round(time.perf_counter() - start, 4)
    answer = tokenizer.decode(gen_ids[0][input_ids.shape[-1] :], skip_special_tokens=True).strip()
    return ModelOutput(answer=answer, latency_sec=latency, word_count=len(answer.split()))


def generate_base(
    state: Any, model: Any, tokenizer: Any, chat_messages: list[dict[str, str]], max_new_tokens: int
) -> ModelOutput:
    if getattr(state, "model_mode", "base_only") == "lora_adapter" and hasattr(model, "disable_adapter"):
        with model.disable_adapter():
            return generate_from_messages(model, tokenizer, chat_messages, max_new_tokens)
    return generate_from_messages(model, tokenizer, chat_messages, max_new_tokens)
