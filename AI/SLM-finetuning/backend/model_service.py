"""Model lifecycle management, readiness guards, and text generation helpers."""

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


def load_models_into_state(state: Any) -> None:
    """Load the base Qwen3 model and standalone/LoRA fine-tuned model onto FastAPI app.state."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    finetuned_path = resolve_project_path("FINETUNED_MODEL_PATH", DEFAULT_FINETUNED_REL)
    adapter_path = resolve_project_path("ADAPTER_PATH", DEFAULT_ADAPTER_REL)

    state.device = device
    state.finetuned_path = str(finetuned_path)
    state.adapter_path = str(adapter_path)
    state.model_mode = "base_only"
    state.base_loaded = False
    state.finetuned_loaded = False
    state.adapter_loaded = False
    state.base_model = None
    state.base_tokenizer = None
    state.ft_model = None
    state.ft_tokenizer = None
    state.model = None
    state.tokenizer = None
    state.load_reason = ""

    hf_cache = os.environ["HF_HOME"]
    try:
        try:
            Path(hf_cache).mkdir(parents=True, exist_ok=True)
        except OSError:
            hf_cache = str(PROJECT_ROOT / ".hf_cache")
            os.environ["HF_HOME"] = hf_cache
            Path(hf_cache).mkdir(parents=True, exist_ok=True)

        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype = torch.float16 if device == "cuda" else torch.float32
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, cache_dir=hf_cache)
        base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID,
            torch_dtype=dtype,
            cache_dir=hf_cache,
        )
        base_model.to(device)
        base_model.eval()

        state.base_tokenizer = tokenizer
        state.base_model = base_model
        state.tokenizer = tokenizer
        state.model = base_model
        state.base_loaded = True

        has_standalone_ft = (
            (finetuned_path / "config.json").exists()
            and not (finetuned_path / "adapter_config.json").exists()
        )
        if has_standalone_ft:
            ft_tokenizer = AutoTokenizer.from_pretrained(str(finetuned_path))
            ft_model = AutoModelForCausalLM.from_pretrained(
                str(finetuned_path),
                torch_dtype=dtype,
            )
            ft_model.to(device)
            ft_model.eval()
            state.ft_tokenizer = ft_tokenizer
            state.ft_model = ft_model
            state.finetuned_loaded = True
            state.adapter_loaded = True
            state.model_mode = "standalone"
        elif adapter_path.exists() and importlib.util.find_spec("peft") is not None:
            from peft import PeftModel

            peft_model = PeftModel.from_pretrained(base_model, str(adapter_path))
            peft_model.to(device)
            peft_model.eval()
            state.base_model = peft_model
            state.ft_model = peft_model
            state.ft_tokenizer = tokenizer
            state.model = peft_model
            state.finetuned_loaded = True
            state.adapter_loaded = True
            state.model_mode = "lora_adapter"
        else:
            state.load_reason = (
                f"Fine-tuned model not found at '{finetuned_path}' (or adapter at '{adapter_path}'). "
                "Running in base-model mode."
            )
    except Exception as exc:
        state.load_reason = f"Failed to load model(s): {exc}"


def unload_models_from_state(state: Any) -> None:
    """Release loaded model and tokenizer references on shutdown."""
    state.base_model = None
    state.base_tokenizer = None
    state.ft_model = None
    state.ft_tokenizer = None
    state.model = None
    state.tokenizer = None


def ensure_base_ready(state: Any) -> tuple[Any, Any]:
    """Return (base_model, base_tokenizer) or raise HTTP 503 if not ready."""
    model = getattr(state, "base_model", None) or getattr(state, "model", None)
    tokenizer = getattr(state, "base_tokenizer", None) or getattr(state, "tokenizer", None)
    if not getattr(state, "base_loaded", False) or model is None or tokenizer is None:
        detail = getattr(state, "load_reason", "") or f"Base model '{BASE_MODEL_ID}' is not loaded."
        raise HTTPException(status_code=503, detail=detail)
    return model, tokenizer


def ensure_finetuned_ready(state: Any) -> tuple[Any, Any]:
    """Return (ft_model, ft_tokenizer) or raise HTTP 503 if fine-tuned model is not loaded."""
    ensure_base_ready(state)
    ft_ready = bool(getattr(state, "finetuned_loaded", False) or getattr(state, "adapter_loaded", False))
    model = getattr(state, "ft_model", None) or getattr(state, "model", None)
    tokenizer = getattr(state, "ft_tokenizer", None) or getattr(state, "tokenizer", None)
    if not ft_ready or model is None or tokenizer is None:
        detail = getattr(state, "load_reason", "") or (
            f"Fine-tuned model not loaded. Expected standalone model at '{getattr(state, 'finetuned_path', DEFAULT_FINETUNED_REL)}'."
        )
        raise HTTPException(status_code=503, detail=detail)
    return model, tokenizer


def generate_from_messages(
    model: Any, tokenizer: Any, chat_messages: list[dict[str, str]], max_new_tokens: int
) -> ModelOutput:
    """Run closed-book chat-template inference and measure latency + word count."""
    messages = [{"role": "system", "content": active_system_prompt()}, *chat_messages]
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


def generate_base(
    state: Any,
    model: Any,
    tokenizer: Any,
    chat_messages: list[dict[str, str]],
    max_new_tokens: int,
) -> ModelOutput:
    """Generate using the base model, disabling LoRA adapters when running in lora_adapter mode."""
    mode = getattr(state, "model_mode", "base_only")
    use_disable = (
        (mode == "lora_adapter" or (mode == "base_only" and getattr(state, "adapter_loaded", False)))
        and hasattr(model, "disable_adapter")
    )
    if use_disable:
        with model.disable_adapter():
            return generate_from_messages(model, tokenizer, chat_messages, max_new_tokens)
    return generate_from_messages(model, tokenizer, chat_messages, max_new_tokens)
