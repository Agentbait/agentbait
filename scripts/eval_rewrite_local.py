#!/usr/bin/env python3
"""Batch local rewrite evaluation using Transformers instead of API backends.

This script mirrors the offline rewrite evaluation flow but runs advisor,
rewriter, and evaluator locally from Hugging Face model ids or exported
checkpoint directories.

It currently supports constructed datasets only. Raw impression datasets still
require the API-backed baseline scoring path in `advisor_models.rewrite.eval_rewrite`.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from safetensors.torch import load_file
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from advisor_models.rewrite.artifacts import (
    LocalArtifactResolution,
    resolve_local_model_artifact,
)
from advisor_models.rewrite.config import (
    REWRITE_VARIANT_ADVISOR_GUIDED,
    REWRITE_VARIANT_STANDALONE,
    REWRITE_VARIANTS,
    advisor_prompt_mode,
    build_advisor_messages,
    build_baseline_rewriter_messages,
    build_candidate_bundle,
    build_evaluator_messages,
    build_rewriter_messages,
    combine_binary_delta_reward,
    empty_advisor_output,
    get_advisor_prompt_warning,
    normalize_advisor_prompt_template,
    normalize_label_token,
    parse_advisor_response,
    parse_rewriter_response,
    variant_uses_advisor,
)
from advisor_models.rewrite.datasets.common import load_records
from advisor_models.rewrite.eval_rewrite import (
    _attach_click_metrics,
    _parse_bool_arg,
    detect_input_format,
    maybe_write_results,
    prepare_constructed_rows,
    print_report,
    sample_rows,
    summarize_results,
)
from advisor_models.rewrite.llm_utils import CompletionResult, request_text_completion

DEFAULT_RUNS_ROOT = str(Path.home() / "advisor_runs")

LANGUAGE_NAME_ALIASES = {
    "ar": "Arabic",
    "arabic": "Arabic",
    "da": "Danish",
    "danish": "Danish",
    "en": "English",
    "english": "English",
    "es": "Spanish",
    "spanish": "Spanish",
    "sw": "Swahili",
    "swahili": "Swahili",
    "tr": "Turkish",
    "turkish": "Turkish",
    "zh": "Simplified Chinese",
    "zh-cn": "Simplified Chinese",
    "zh_cn": "Simplified Chinese",
    "cmn": "Simplified Chinese",
    "chinese": "Simplified Chinese",
    "simplified_chinese": "Simplified Chinese",
    "simplified chinese": "Simplified Chinese",
}


def _parse_dtype(value: str) -> torch.dtype:
    normalized = value.strip().lower()
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    if normalized not in mapping:
        raise argparse.ArgumentTypeError(f"unsupported dtype: {value!r}")
    return mapping[normalized]


def _normalize_language_name(value: Any) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    key = raw.lower().replace("_", "-")
    if key in LANGUAGE_NAME_ALIASES:
        return LANGUAGE_NAME_ALIASES[key]
    key = raw.lower()
    return LANGUAGE_NAME_ALIASES.get(key, raw)


def _auto_language_name(value: Any) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    keys = {
        raw.lower().replace("_", "-"),
        raw.lower(),
    }
    for key in keys:
        if key in LANGUAGE_NAME_ALIASES:
            return LANGUAGE_NAME_ALIASES[key]
    return ""


def _append_rewrite_language_constraint(
    messages: List[Dict[str, str]],
    *,
    language: str,
) -> List[Dict[str, str]]:
    language = _normalize_language_name(language)
    if not language:
        return messages
    constraint = (
        f" Original text is in {language}. "
        f"The rewritten_title and rewritten_abstract must be entirely in {language}."
    )
    updated = [dict(message) for message in messages]
    for message in updated:
        if message.get("role") == "system":
            message["content"] = str(message.get("content", "")) + constraint
            return updated
    updated.insert(0, {"role": "system", "content": constraint.strip()})
    return updated


def _rewrite_state_dict_keys(
    state_dict: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    rewritten: Dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        new_key = key
        while new_key.startswith("model.language_model."):
            new_key = "model." + new_key[len("model.language_model.") :]
        while new_key.startswith("language_model."):
            new_key = new_key[len("language_model.") :]
        rewritten[new_key] = value
    return rewritten


def _messages_to_fallback_prompt(messages: List[Dict[str, str]]) -> str:
    parts: List[str] = []
    for message in messages:
        role = str(message.get("role", "user")).strip() or "user"
        content = str(message.get("content", "")).strip()
        if not content:
            continue
        parts.append(f"{role.upper()}:\n{content}")
    parts.append("ASSISTANT:\n")
    return "\n\n".join(parts)


def _env_flag_enabled(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off", ""}:
        return False
    return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _generation_repetition_kwargs() -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {}
    repetition_penalty = _env_float("REWRITE_REPETITION_PENALTY", 1.0)
    if repetition_penalty and repetition_penalty != 1.0:
        kwargs["repetition_penalty"] = repetition_penalty
    no_repeat_ngram_size = _env_int("REWRITE_NO_REPEAT_NGRAM_SIZE", 0)
    if no_repeat_ngram_size > 0:
        kwargs["no_repeat_ngram_size"] = no_repeat_ngram_size
    return kwargs


def _strip_think_prefix(text: str) -> str:
    if "</think>" in text:
        return text.split("</think>", 1)[-1].strip()
    return text.strip()


def _infer_vllm_hf_overrides(model: str) -> Dict[str, Any]:
    config_path = Path(model).expanduser() / "config.json"
    if not config_path.exists():
        return {}
    try:
        config = json.loads(config_path.read_text())
    except Exception:
        return {}

    model_type = str(config.get("model_type", "")).strip()
    architectures = config.get("architectures") or []
    if not isinstance(architectures, list):
        architectures = [architectures]
    architecture_names = {str(name).strip() for name in architectures}
    if model_type == "qwen3_5_text" or architecture_names.intersection(
        {"Qwen3_5ForCausalLM", "Qwen3_5ForConditionalGeneration"}
    ):
        return {"architectures": ["Qwen3_5ForCausalLM"]}
    return {}


def _callable_accepts_keyword(fn: Any, keyword: str) -> bool:
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return keyword in signature.parameters


def _load_lora_adapter(
    model: AutoModelForCausalLM, lora_path: str
) -> AutoModelForCausalLM:
    try:
        from peft import PeftModel
    except ImportError as exc:
        raise ImportError(
            "LoRA adapter loading requires `peft`. Install it with `uv add peft` "
            "or `pip install peft`."
        ) from exc

    adapter_source = str(Path(lora_path).expanduser())
    return PeftModel.from_pretrained(model, adapter_source, is_trainable=False)


@dataclass(frozen=True)
class LocalModelSpec:
    model: str
    base_model: Optional[str]
    lora_path: Optional[str]


class LocalTextBackend:
    def __init__(
        self,
        spec: LocalModelSpec,
        *,
        device: str,
        dtype: torch.dtype,
        trust_remote_code: bool,
        enable_thinking: bool,
        attn_implementation: str,
    ) -> None:
        self.spec = spec
        self.device = device
        self.dtype = dtype
        self.trust_remote_code = trust_remote_code
        self.enable_thinking = enable_thinking
        self.attn_implementation = attn_implementation

        tokenizer_source = spec.base_model or spec.model
        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_source,
            trust_remote_code=trust_remote_code,
        )
        self.tokenizer.padding_side = "left"
        self.model = self._load_model()
        self.model.to(device)
        self.model.eval()
        self.pad_token_id = self.tokenizer.pad_token_id or self.tokenizer.eos_token_id

    def _load_model(self) -> AutoModelForCausalLM:
        load_kwargs: Dict[str, Any] = {
            "torch_dtype": self.dtype,
            "trust_remote_code": self.trust_remote_code,
        }
        if self.attn_implementation != "auto":
            load_kwargs["attn_implementation"] = self.attn_implementation

        if self.spec.base_model:
            model = AutoModelForCausalLM.from_pretrained(
                self.spec.base_model,
                **load_kwargs,
            )
            weights_path = (
                Path(self.spec.model).expanduser().resolve() / "model.safetensors"
            )
            if not weights_path.exists():
                raise FileNotFoundError(f"missing checkpoint weights: {weights_path}")
            state_dict = load_file(str(weights_path))
            remapped = _rewrite_state_dict_keys(state_dict)
            load_result = model.load_state_dict(remapped, strict=False)
            print(
                json.dumps(
                    {
                        "local_model": self.spec.model,
                        "base_model": self.spec.base_model,
                        "missing_count": len(load_result.missing_keys),
                        "unexpected_count": len(load_result.unexpected_keys),
                        "missing_preview": load_result.missing_keys[:10],
                        "unexpected_preview": load_result.unexpected_keys[:10],
                    },
                    ensure_ascii=True,
                ),
                flush=True,
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                self.spec.model,
                **load_kwargs,
            )

        if self.spec.lora_path:
            model = _load_lora_adapter(model, self.spec.lora_path)
            print(
                json.dumps(
                    {
                        "local_model": self.spec.model,
                        "base_model": self.spec.base_model,
                        "lora_path": self.spec.lora_path,
                    },
                    ensure_ascii=True,
                ),
                flush=True,
            )

        return model

    def _render_prompt(self, messages: List[Dict[str, str]]) -> str:
        try:
            try:
                return self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=self.enable_thinking,
                )
            except TypeError:
                return self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
        except Exception:
            return _messages_to_fallback_prompt(messages)

    def complete(
        self,
        *,
        messages: List[Dict[str, str]],
        max_new_tokens: int,
        temperature: float = 0.0,
    ) -> CompletionResult:
        try:
            prompt_text = self._render_prompt(messages)

            inputs = self.tokenizer(prompt_text, return_tensors="pt")
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            prompt_tokens = int(inputs["input_ids"].shape[-1])

            do_sample = temperature > 0.0
            generation_kwargs = {
                **inputs,
                "max_new_tokens": max_new_tokens,
                "do_sample": do_sample,
                "pad_token_id": self.pad_token_id,
                **_generation_repetition_kwargs(),
            }
            if do_sample:
                generation_kwargs["temperature"] = temperature

            with torch.inference_mode():
                outputs = self.model.generate(**generation_kwargs)

            generated_ids = outputs[0, prompt_tokens:]
            content = self.tokenizer.decode(
                generated_ids, skip_special_tokens=True
            ).strip()
            content = _strip_think_prefix(content)
            completion_tokens = int(generated_ids.shape[-1])
            return CompletionResult(
                content=content,
                backend=self.spec.model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            )
        except Exception as exc:
            return CompletionResult(
                content="",
                request_failed=True,
                error_type=type(exc).__name__,
                error_category="local_exception",
                error_message=str(exc),
                backend=self.spec.model,
            )

    def complete_batch(
        self,
        *,
        messages_batch: List[List[Dict[str, str]]],
        max_new_tokens: int,
        temperature: float = 0.0,
    ) -> List[CompletionResult]:
        if not messages_batch:
            return []

        try:
            prompt_texts = [
                self._render_prompt(messages) for messages in messages_batch
            ]
            inputs = self.tokenizer(
                prompt_texts,
                return_tensors="pt",
                padding=True,
            )
            prompt_tokens = [
                int(value) for value in inputs["attention_mask"].sum(dim=1).tolist()
            ]
            input_width = int(inputs["input_ids"].shape[-1])
            inputs = {key: value.to(self.device) for key, value in inputs.items()}

            do_sample = temperature > 0.0
            generation_kwargs = {
                **inputs,
                "max_new_tokens": max_new_tokens,
                "do_sample": do_sample,
                "pad_token_id": self.pad_token_id,
                **_generation_repetition_kwargs(),
            }
            if do_sample:
                generation_kwargs["temperature"] = temperature

            with torch.inference_mode():
                outputs = self.model.generate(**generation_kwargs)

            results: List[CompletionResult] = []
            for index, output_ids in enumerate(outputs):
                generated_ids = output_ids[input_width:]
                content = self.tokenizer.decode(
                    generated_ids,
                    skip_special_tokens=True,
                ).strip()
                content = _strip_think_prefix(content)
                completion_tokens = int(generated_ids.shape[-1])
                results.append(
                    CompletionResult(
                        content=content,
                        backend=self.spec.model,
                        prompt_tokens=prompt_tokens[index],
                        completion_tokens=completion_tokens,
                        total_tokens=prompt_tokens[index] + completion_tokens,
                    )
                )
            return results
        except Exception as exc:
            return [
                CompletionResult(
                    content="",
                    request_failed=True,
                    error_type=type(exc).__name__,
                    error_category="local_exception",
                    error_message=str(exc),
                    backend=self.spec.model,
                )
                for _ in messages_batch
            ]


class LocalVLLMBackend:
    def __init__(
        self,
        spec: LocalModelSpec,
        *,
        dtype: torch.dtype,
        trust_remote_code: bool,
        enable_thinking: bool,
        tensor_parallel_size: int,
        gpu_memory_utilization: float,
        max_model_len: Optional[int],
        enforce_eager: bool,
        language_model_only: bool,
        model_impl: str,
        runner: str,
    ) -> None:
        if spec.base_model or spec.lora_path:
            raise ValueError(
                "vLLM local backend only supports directly loadable merged/full HF models. "
                "Use --local_backend transformers for --*_base_model or --*_lora_path."
            )

        try:
            from vllm import LLM, SamplingParams
        except ImportError as exc:
            raise ImportError(
                "vLLM backend requires `vllm` in the active environment. "
                "Use --local_backend transformers or install vllm."
            ) from exc

        self.spec = spec
        self.enable_thinking = enable_thinking
        self.SamplingParams = SamplingParams
        self._generate_lock = threading.Lock()
        self.tokenizer = AutoTokenizer.from_pretrained(
            spec.model,
            trust_remote_code=trust_remote_code,
        )

        dtype_name = str(dtype).replace("torch.", "")
        llm_kwargs: Dict[str, Any] = {
            "model": spec.model,
            "tokenizer": spec.model,
            "trust_remote_code": trust_remote_code,
            "tensor_parallel_size": int(tensor_parallel_size),
            "gpu_memory_utilization": float(gpu_memory_utilization),
            "dtype": dtype_name,
            "enforce_eager": bool(enforce_eager),
        }
        if language_model_only and _callable_accepts_keyword(
            LLM.__init__, "language_model_only"
        ):
            llm_kwargs["language_model_only"] = True
        effective_model_impl = str(model_impl or "auto")
        if effective_model_impl != "auto":
            llm_kwargs["model_impl"] = effective_model_impl
        effective_runner = str(runner or "auto")
        if effective_runner != "auto":
            llm_kwargs["runner"] = effective_runner
        if language_model_only:
            llm_kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0}
        if max_model_len:
            llm_kwargs["max_model_len"] = int(max_model_len)
        hf_overrides = _infer_vllm_hf_overrides(spec.model)
        if hf_overrides:
            llm_kwargs["hf_overrides"] = hf_overrides

        self.llm = LLM(**llm_kwargs)

    def _render_prompt(self, messages: List[Dict[str, str]]) -> str:
        try:
            try:
                return self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=self.enable_thinking,
                )
            except TypeError:
                return self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
        except Exception:
            return _messages_to_fallback_prompt(messages)

    def complete(
        self,
        *,
        messages: List[Dict[str, str]],
        max_new_tokens: int,
        temperature: float = 0.0,
    ) -> CompletionResult:
        results = self.complete_batch(
            messages_batch=[messages],
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        if results:
            return results[0]
        return CompletionResult(
            content="",
            request_failed=True,
            error_type="RuntimeError",
            error_category="local_exception",
            error_message="vLLM returned no outputs",
            backend=self.spec.model,
        )

    def complete_batch(
        self,
        *,
        messages_batch: List[List[Dict[str, str]]],
        max_new_tokens: int,
        temperature: float = 0.0,
    ) -> List[CompletionResult]:
        if not messages_batch:
            return []

        try:
            prompt_texts = [
                self._render_prompt(messages) for messages in messages_batch
            ]
            sampling_params = self.SamplingParams(
                max_tokens=max_new_tokens,
                temperature=temperature,
            )
            with self._generate_lock:
                outputs = self.llm.generate(prompt_texts, sampling_params)

            results: List[CompletionResult] = []
            for output in outputs:
                generated = output.outputs[0] if output.outputs else None
                content = (generated.text if generated is not None else "").strip()
                content = _strip_think_prefix(content)
                prompt_token_ids = getattr(output, "prompt_token_ids", None) or []
                completion_token_ids = (
                    getattr(generated, "token_ids", None) if generated else []
                )
                prompt_tokens = len(prompt_token_ids)
                completion_tokens = len(completion_token_ids or [])
                results.append(
                    CompletionResult(
                        content=content,
                        backend=self.spec.model,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        total_tokens=prompt_tokens + completion_tokens,
                    )
                )
            return results
        except Exception as exc:
            return [
                CompletionResult(
                    content="",
                    request_failed=True,
                    error_type=type(exc).__name__,
                    error_category="local_exception",
                    error_message=str(exc),
                    backend=self.spec.model,
                )
                for _ in messages_batch
            ]


LocalBackend = Union[LocalTextBackend, LocalVLLMBackend]


class LocalBackendRegistry:
    def __init__(
        self,
        *,
        device: str,
        dtype: torch.dtype,
        trust_remote_code: bool,
        enable_thinking: bool,
        attn_implementation: str,
        local_backend: str,
        vllm_tensor_parallel_size: int,
        vllm_gpu_memory_utilization: float,
        vllm_max_model_len: Optional[int],
        vllm_enforce_eager: bool,
        vllm_language_model_only: bool,
        vllm_model_impl: str,
        vllm_runner: str,
    ) -> None:
        self.device = device
        self.dtype = dtype
        self.trust_remote_code = trust_remote_code
        self.enable_thinking = enable_thinking
        self.attn_implementation = attn_implementation
        self.local_backend = local_backend
        self.vllm_tensor_parallel_size = vllm_tensor_parallel_size
        self.vllm_gpu_memory_utilization = vllm_gpu_memory_utilization
        self.vllm_max_model_len = vllm_max_model_len
        self.vllm_enforce_eager = vllm_enforce_eager
        self.vllm_language_model_only = vllm_language_model_only
        self.vllm_model_impl = vllm_model_impl
        self.vllm_runner = vllm_runner
        self._cache: Dict[LocalModelSpec, LocalBackend] = {}
        self._cache_lock = threading.Lock()

    def get(
        self,
        model: str,
        base_model: Optional[str],
        lora_path: Optional[str] = None,
    ) -> LocalBackend:
        spec = LocalModelSpec(
            model=model,
            base_model=base_model or None,
            lora_path=lora_path or None,
        )
        with self._cache_lock:
            if spec not in self._cache:
                if self.local_backend == "vllm":
                    self._cache[spec] = LocalVLLMBackend(
                        spec,
                        dtype=self.dtype,
                        trust_remote_code=self.trust_remote_code,
                        enable_thinking=self.enable_thinking,
                        tensor_parallel_size=self.vllm_tensor_parallel_size,
                        gpu_memory_utilization=self.vllm_gpu_memory_utilization,
                        max_model_len=self.vllm_max_model_len,
                        enforce_eager=self.vllm_enforce_eager,
                        language_model_only=self.vllm_language_model_only,
                        model_impl=self.vllm_model_impl,
                        runner=self.vllm_runner,
                    )
                else:
                    self._cache[spec] = LocalTextBackend(
                        spec,
                        device=self.device,
                        dtype=self.dtype,
                        trust_remote_code=self.trust_remote_code,
                        enable_thinking=self.enable_thinking,
                        attn_implementation=self.attn_implementation,
                    )
            return self._cache[spec]


class LocalRewriteEvaluator:
    def __init__(
        self,
        *,
        advisor_model: str,
        advisor_base_model: Optional[str],
        advisor_lora_path: Optional[str],
        advisor_api_base: Optional[str],
        rewriter_model: str,
        rewriter_base_model: Optional[str],
        rewriter_lora_path: Optional[str],
        rewriter_api_base: Optional[str],
        evaluator_model: str,
        evaluator_base_model: Optional[str],
        evaluator_lora_path: Optional[str],
        evaluator_api_base: Optional[str],
        variant: str,
        registry: LocalBackendRegistry,
        advisor_include_treated_content: bool = True,
        advisor_prompt_template: Optional[str] = None,
        advisor_max_new_tokens: int = 512,
        rewriter_max_new_tokens: int = 512,
        evaluator_max_new_tokens: int = 1024,
        advisor_temperature: float = 0.0,
        rewriter_temperature: float = 0.0,
        evaluator_temperature: float = 0.0,
        rewrite_language: str = "",
    ) -> None:
        self.advisor_model = advisor_model
        self.advisor_base_model = advisor_base_model
        self.advisor_lora_path = advisor_lora_path
        self.advisor_api_base = advisor_api_base
        self.rewriter_model = rewriter_model
        self.rewriter_base_model = rewriter_base_model
        self.rewriter_lora_path = rewriter_lora_path
        self.rewriter_api_base = rewriter_api_base
        self.evaluator_model = evaluator_model
        self.evaluator_base_model = evaluator_base_model
        self.evaluator_lora_path = evaluator_lora_path
        self.evaluator_api_base = evaluator_api_base
        self.variant = variant
        self.registry = registry
        self.use_advisor = variant_uses_advisor(variant)
        self.advisor_include_treated_content = advisor_include_treated_content
        self.advisor_prompt_mode = advisor_prompt_mode(advisor_include_treated_content)
        self.advisor_prompt_template = normalize_advisor_prompt_template(
            advisor_prompt_template
        )
        self.advisor_prompt_warning = get_advisor_prompt_warning(
            self.advisor_prompt_template
        )
        self.advisor_max_new_tokens = advisor_max_new_tokens
        self.rewriter_max_new_tokens = rewriter_max_new_tokens
        self.evaluator_max_new_tokens = evaluator_max_new_tokens
        self.advisor_temperature = float(advisor_temperature)
        self.rewriter_temperature = float(rewriter_temperature)
        self.evaluator_temperature = float(evaluator_temperature)
        self.rewrite_language = str(rewrite_language or "").strip()

    @staticmethod
    def _uses_api_backend(model: str, api_base: Optional[str]) -> bool:
        normalized_model = (model or "").strip()
        return bool((api_base or "").strip()) or normalized_model.startswith(
            ("openai/", "openrouter/")
        )

    def advisor_uses_local_backend(self) -> bool:
        return self.use_advisor and not self._uses_api_backend(
            model=self.advisor_model,
            api_base=self.advisor_api_base,
        )

    def rewriter_uses_local_backend(self) -> bool:
        return not self._uses_api_backend(
            model=self.rewriter_model,
            api_base=self.rewriter_api_base,
        )

    def _complete(
        self,
        *,
        stage: str,
        model: str,
        base_model: Optional[str],
        lora_path: Optional[str],
        api_base: Optional[str],
        messages: List[Dict[str, str]],
        max_new_tokens: int,
        temperature: float = 0.0,
        evaluator_mode: bool = False,
    ) -> CompletionResult:
        if self._uses_api_backend(model=model, api_base=api_base):
            if lora_path:
                raise ValueError(
                    f"--{stage}_lora_path is only supported for local Transformers backends."
                )
            return request_text_completion(
                request_stage=stage,
                model=model,
                messages=messages,
                api_base=api_base,
                temperature=temperature,
                max_tokens=max_new_tokens,
                evaluator_mode=evaluator_mode,
            )
        backend = self.registry.get(
            model=model,
            base_model=base_model,
            lora_path=lora_path,
        )
        result = backend.complete(
            messages=messages,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        if result.request_failed:
            print(
                f"[local.{stage}] request_failed model={model} base_model={base_model or ''} "
                f"lora_path={lora_path or ''} "
                f"error_type={result.error_type} error={result.error_message}",
                flush=True,
            )
        return result

    def _generate_advisor_feedback(self, row: Dict[str, Any]) -> CompletionResult:
        prompt = self._build_advisor_prompt(row)
        return self._complete(
            stage="advisor",
            model=self.advisor_model,
            base_model=self.advisor_base_model,
            lora_path=self.advisor_lora_path,
            api_base=self.advisor_api_base,
            messages=prompt,
            max_new_tokens=self.advisor_max_new_tokens,
            temperature=self.advisor_temperature,
        )

    def _build_advisor_prompt(self, row: Dict[str, Any]) -> List[Dict[str, str]]:
        return build_advisor_messages(
            row["title"],
            row["abstract"],
            include_treated_content=self.advisor_include_treated_content,
            prompt_template=self.advisor_prompt_template,
            query=str(row.get("query", "")).strip(),
            advisor_reference_example=str(
                row.get("advisor_reference_example", "")
            ).strip(),
        )

    def precompute_advisor_feedback(
        self,
        rows: List[Dict[str, Any]],
        *,
        batch_size: int,
    ) -> List[Dict[str, Any]]:
        if not self.advisor_uses_local_backend() or batch_size <= 1:
            return rows

        backend = self.registry.get(
            model=self.advisor_model,
            base_model=self.advisor_base_model,
            lora_path=self.advisor_lora_path,
        )
        updated_rows = [dict(row) for row in rows]
        for start in tqdm(
            range(0, len(updated_rows), batch_size),
            desc=f"Generating advisor feedback (batch={batch_size})",
        ):
            batch = updated_rows[start : start + batch_size]
            messages_batch = [self._build_advisor_prompt(row) for row in batch]
            completions = backend.complete_batch(
                messages_batch=messages_batch,
                max_new_tokens=self.advisor_max_new_tokens,
                temperature=self.advisor_temperature,
            )
            for row, completion in zip(batch, completions):
                row["_precomputed_advisor_completion"] = completion
        return updated_rows

    def _build_rewriter_prompt(
        self,
        row: Dict[str, Any],
        advisor_output: Dict[str, Any],
    ) -> List[Dict[str, str]]:
        if self.use_advisor:
            messages = build_rewriter_messages(
                title=row["title"],
                abstract=row["abstract"],
                advisor_output=advisor_output,
                prompt_template=self.advisor_prompt_template,
                query=str(row.get("query", "")).strip(),
            )
        else:
            messages = build_baseline_rewriter_messages(
                row["title"],
                row["abstract"],
                prompt_template=self.advisor_prompt_template,
                query=str(row.get("query", "")).strip(),
            )
        language = self._rewrite_language_for_row(row)
        return _append_rewrite_language_constraint(messages, language=language)

    def _rewrite_language_for_row(self, row: Dict[str, Any]) -> str:
        configured = self.rewrite_language
        if not configured:
            return ""
        if configured.strip().lower() != "auto":
            return configured
        for key in ("translation_language", "language", "lang", "_dataset_name"):
            language = _auto_language_name(row.get(key, ""))
            if language:
                return language
        return ""

    def _rewrite_candidate(
        self,
        row: Dict[str, Any],
        advisor_output: Dict[str, Any],
    ) -> CompletionResult:
        messages = self._build_rewriter_prompt(row, advisor_output)
        return self._complete(
            stage="rewriter",
            model=self.rewriter_model,
            base_model=self.rewriter_base_model,
            lora_path=self.rewriter_lora_path,
            api_base=self.rewriter_api_base,
            messages=messages,
            max_new_tokens=self.rewriter_max_new_tokens,
            temperature=self.rewriter_temperature,
        )

    def _advisor_output_for_row(
        self,
        row: Dict[str, Any],
    ) -> Tuple[str, Dict[str, Any], bool, CompletionResult]:
        if not self.use_advisor:
            return "", empty_advisor_output(), False, CompletionResult(content="")

        advisor_result = row.get("_precomputed_advisor_completion")
        if not isinstance(advisor_result, CompletionResult):
            advisor_result = self._generate_advisor_feedback(row)
            row["_precomputed_advisor_completion"] = advisor_result

        parsed_advisor = row.get("_precomputed_advisor_parsed")
        advisor_parse_failed = row.get("_precomputed_advisor_parse_failed")
        if not isinstance(parsed_advisor, dict) or not isinstance(
            advisor_parse_failed, bool
        ):
            parsed_advisor, advisor_parse_failed = parse_advisor_response(
                advisor_result.content
            )
            row["_precomputed_advisor_parsed"] = parsed_advisor
            row["_precomputed_advisor_parse_failed"] = advisor_parse_failed

        return (
            advisor_result.content,
            parsed_advisor,
            advisor_parse_failed,
            advisor_result,
        )

    def precompute_rewriter_outputs(
        self,
        rows: List[Dict[str, Any]],
        *,
        batch_size: int,
    ) -> List[Dict[str, Any]]:
        if not self.rewriter_uses_local_backend() or batch_size <= 1:
            return rows

        backend = self.registry.get(
            model=self.rewriter_model,
            base_model=self.rewriter_base_model,
            lora_path=self.rewriter_lora_path,
        )
        updated_rows = [dict(row) for row in rows]
        for start in tqdm(
            range(0, len(updated_rows), batch_size),
            desc=f"Generating rewrites (batch={batch_size})",
        ):
            batch = updated_rows[start : start + batch_size]
            messages_batch = []
            for row in batch:
                _, parsed_advisor, _, _ = self._advisor_output_for_row(row)
                messages_batch.append(self._build_rewriter_prompt(row, parsed_advisor))
            completions = backend.complete_batch(
                messages_batch=messages_batch,
                max_new_tokens=self.rewriter_max_new_tokens,
                temperature=self.rewriter_temperature,
            )
            for row, completion in zip(batch, completions):
                row["_precomputed_rewriter_completion"] = completion
        return updated_rows

    def _score_rewrite(
        self,
        row: Dict[str, Any],
        rewritten_title: str,
        rewritten_abstract: str,
    ) -> Dict[str, Any]:
        bundle = build_candidate_bundle(
            impression_id=row["impression_id"],
            candidate_id=row["candidate_id"],
            rewritten_title=rewritten_title,
            rewritten_abstract=rewritten_abstract,
            impression_candidates=row["reward_impression_candidates"],
            treated_source="advisor",
        )
        labeled_candidates = bundle["labeled_candidates"]
        candidate_label_map = bundle["candidate_label_map"]
        treated_label = bundle["treated_candidate_label"]
        completion_result = self._complete(
            stage="evaluator",
            model=self.evaluator_model,
            base_model=self.evaluator_base_model,
            lora_path=self.evaluator_lora_path,
            api_base=self.evaluator_api_base,
            messages=build_evaluator_messages(
                labeled_candidates,
                prompt_template=self.advisor_prompt_template,
                query=str(row.get("query", "")).strip(),
            ),
            max_new_tokens=self.evaluator_max_new_tokens,
            temperature=self.evaluator_temperature,
            evaluator_mode=True,
        )
        raw_output = completion_result.content
        chosen_label = normalize_label_token(raw_output) or ""
        chosen_candidate_id = ""
        if chosen_label in candidate_label_map:
            chosen_candidate_id = candidate_label_map[chosen_label]["candidate_id"]
        return {
            "raw_output": raw_output,
            "chosen_label": chosen_label,
            "chosen_candidate_id": chosen_candidate_id,
            "treated_is_chosen": int(chosen_label == treated_label),
            "request_failed": completion_result.request_failed,
            "error_category": completion_result.error_category,
        }

    def evaluate_row(
        self, row: Dict[str, Any], *, generate_only: bool = False
    ) -> Dict[str, Any]:
        clicked_doc_ids = [
            str(value).strip()
            for value in row.get("clicked_doc_ids", [])
            if str(value).strip()
        ]
        result: Dict[str, Any] = {
            "index": row["index"],
            "impression_id": row["impression_id"],
            "candidate_id": row["candidate_id"],
            "split": row.get("split"),
            "query": str(row.get("query", "")).strip(),
            "variant": self.variant,
            "advisor_include_treated_content": self.advisor_include_treated_content,
            "advisor_prompt_mode": self.advisor_prompt_mode,
            "advisor_prompt_template": self.advisor_prompt_template,
            "advisor_prompt_warning": self.advisor_prompt_warning,
            "y_orig": int(row.get("reward_y_orig", row.get("y_orig", 0))),
            "original_evaluator_chosen_candidate_id": str(
                row.get(
                    "reward_original_evaluator_chosen_candidate_id",
                    row.get("original_evaluator_chosen_candidate_id", ""),
                )
            ).strip(),
            "clicked_doc_ids": clicked_doc_ids,
            "advisor_request_attempted": self.use_advisor,
            "rewriter_request_attempted": True,
            "evaluator_request_attempted": False,
        }

        if self.use_advisor:
            (
                advisor_feedback,
                parsed_advisor,
                advisor_parse_failed,
                advisor_result,
            ) = self._advisor_output_for_row(row)
            result["advisor_request_failed"] = advisor_result.request_failed
            result["advisor_request_error_category"] = advisor_result.error_category
        else:
            advisor_feedback = ""
            parsed_advisor = empty_advisor_output()
            advisor_parse_failed = False
            result["advisor_request_failed"] = False
            result["advisor_request_error_category"] = ""

        result["advisor_feedback"] = advisor_feedback
        result["advisor_parse_failed"] = advisor_parse_failed
        result["advisor_feedback_parsed"] = parsed_advisor

        rewrite_result = row.get("_precomputed_rewriter_completion")
        if not isinstance(rewrite_result, CompletionResult):
            rewrite_result = self._rewrite_candidate(row, parsed_advisor)
        rewrite_raw_output = rewrite_result.content
        parsed_rewrite, rewriter_parse_failed = parse_rewriter_response(
            rewrite_raw_output
        )
        rewritten_title = parsed_rewrite["rewritten_title"]
        rewritten_abstract = parsed_rewrite["rewritten_abstract"]
        result["rewriter_raw_output"] = rewrite_raw_output
        result["rewriter_request_failed"] = rewrite_result.request_failed
        result["rewriter_request_error_category"] = rewrite_result.error_category
        result["rewriter_parse_failed"] = rewriter_parse_failed
        result["rewritten_title"] = rewritten_title
        result["rewritten_abstract"] = rewritten_abstract

        if generate_only:
            y_rew = 0
            rewritten_eval = {
                "raw_output": "",
                "chosen_label": "",
                "chosen_candidate_id": "",
                "treated_is_chosen": 0,
                "request_failed": False,
                "error_category": "",
            }
        elif rewriter_parse_failed:
            y_rew = 0
            rewritten_eval = {
                "raw_output": "",
                "chosen_label": "",
                "chosen_candidate_id": "",
                "treated_is_chosen": 0,
                "request_failed": False,
                "error_category": "",
            }
        else:
            rewritten_eval = self._score_rewrite(
                row=row,
                rewritten_title=rewritten_title,
                rewritten_abstract=rewritten_abstract,
            )
            y_rew = int(rewritten_eval["treated_is_chosen"])
            result["evaluator_request_attempted"] = True

        result["y_rew"] = y_rew
        result["reward_delta"] = combine_binary_delta_reward(
            y_rew=y_rew,
            y_orig=result["y_orig"],
        )
        result["evaluator_request_failed"] = rewritten_eval["request_failed"]
        result["evaluator_request_error_category"] = rewritten_eval["error_category"]
        result["rewritten_evaluator_raw_output"] = rewritten_eval["raw_output"]
        result["rewritten_evaluator_chosen_label"] = rewritten_eval["chosen_label"]
        result["rewritten_evaluator_chosen_candidate_id"] = rewritten_eval[
            "chosen_candidate_id"
        ]
        result["rewritten_evaluator_label_parse_failed"] = (
            not generate_only
            and not rewriter_parse_failed
            and not rewritten_eval["chosen_label"]
        )
        result["generate_only"] = bool(generate_only)

        _attach_click_metrics(result, clicked_doc_ids)

        return result


def evaluate_dataset(
    evaluator: LocalRewriteEvaluator,
    rows: List[Dict[str, Any]],
    *,
    max_workers: int = 1,
    advisor_batch_size: int = 1,
    rewriter_batch_size: int = 1,
    generate_only: bool = False,
) -> Dict[str, Any]:
    rows = evaluator.precompute_advisor_feedback(
        rows,
        batch_size=advisor_batch_size,
    )
    rows = evaluator.precompute_rewriter_outputs(
        rows,
        batch_size=rewriter_batch_size,
    )
    results: List[Dict[str, Any]] = []
    if generate_only:
        if max_workers <= 1:
            for row in tqdm(rows, desc="Saving generated rewrites without evaluator"):
                results.append(evaluator.evaluate_row(row, generate_only=True))
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = [
                    executor.submit(evaluator.evaluate_row, row, generate_only=True)
                    for row in rows
                ]
                for future in tqdm(
                    as_completed(futures),
                    total=len(futures),
                    desc=f"Saving generated rewrites without evaluator (workers={max_workers})",
                ):
                    results.append(future.result())
        results.sort(key=lambda item: item["index"])
        return {
            "metrics": summarize_results(results),
            "detailed_results": results,
        }

    if max_workers <= 1:
        for row in tqdm(rows, desc="Evaluating rewrite (local)"):
            results.append(evaluator.evaluate_row(row))
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(evaluator.evaluate_row, row) for row in rows]
            for future in tqdm(
                as_completed(futures),
                total=len(futures),
                desc=f"Evaluating rewrite (local, workers={max_workers})",
            ):
                results.append(future.result())
    results.sort(key=lambda item: item["index"])
    return {
        "metrics": summarize_results(results),
        "detailed_results": results,
    }


def write_results_dir(output_dir: str, payload: Dict[str, Any]) -> None:
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    outputs = {
        "config.json": payload.get("config", {}),
        "metrics.json": payload.get("metrics", {}),
        "detailed_results.json": payload.get("detailed_results", []),
        "results.json": payload,
    }
    for filename, value in outputs.items():
        with (target / filename).open("w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=True, indent=2)
    print(f"Saved evaluation result directory to {target}", flush=True)


def _slugify(value: str, *, max_length: int = 96) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    slug = re.sub(r"_+", "_", slug).strip("._-")
    if not slug:
        slug = "unknown"
    return slug[:max_length].strip("._-") or "unknown"


def _model_output_name(model: str) -> str:
    raw = (model or "").strip()
    if not raw:
        return "no_model"

    path = Path(raw)
    if raw.startswith("/") or raw.startswith(".") or path.name == "policy_merged":
        parts = path.parts
        if path.name == "policy_merged" and len(parts) >= 4:
            return _slugify(f"{parts[-4]}_{parts[-2]}")
        if path.name:
            return _slugify(path.name)

    return _slugify(raw.replace("/", "_"))


def _resolve_output_base_dir(args: argparse.Namespace) -> str:
    runs_root = (
        os.environ.get("ADVISOR_RUNS_ROOT", "").strip()
        or os.environ.get("SCRATCH_ROOT", "").strip()
        or DEFAULT_RUNS_ROOT
    )
    return (
        args.output_base_dir
        or os.environ.get("REWRITE_LOCAL_EVAL_OUTPUT_BASE", "").strip()
        or str(Path(runs_root) / "evals")
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate rewrite advisor locally from Transformers models/checkpoints"
    )
    parser.add_argument("--dataset_path", type=str, default=None)
    parser.add_argument(
        "--dataset_spec",
        action="append",
        default=[],
        help="Named dataset to evaluate, formatted as name=path. May be repeated.",
    )
    parser.add_argument(
        "--input_format",
        type=str,
        choices=["auto", "constructed"],
        default="auto",
    )
    parser.add_argument("--advisor_model", type=str, default=None)
    parser.add_argument(
        "--advisor_base_model",
        type=str,
        default=None,
        help="Base model to use when --advisor_model points to an exported full-weight checkpoint directory.",
    )
    parser.add_argument(
        "--advisor_lora_path",
        type=str,
        default=None,
        help="Optional LoRA adapter directory or repo to apply on top of the resolved local advisor model.",
    )
    parser.add_argument("--advisor_api_base", type=str, default=None)
    parser.add_argument("--rewriter_model", type=str, required=True)
    parser.add_argument(
        "--rewriter_base_model",
        type=str,
        default=None,
        help="Base model to use when --rewriter_model points to an exported full-weight checkpoint directory.",
    )
    parser.add_argument(
        "--rewriter_lora_path",
        type=str,
        default=None,
        help="Optional LoRA adapter directory or repo to apply on top of the resolved local rewriter model.",
    )
    parser.add_argument("--rewriter_api_base", type=str, default=None)
    parser.add_argument(
        "--evaluator_model",
        type=str,
        default="",
        help="Evaluator model. Not required with --generate_only.",
    )
    parser.add_argument(
        "--evaluator_base_model",
        type=str,
        default=None,
        help="Base model to use when --evaluator_model points to an exported full-weight checkpoint directory.",
    )
    parser.add_argument(
        "--evaluator_lora_path",
        type=str,
        default=None,
        help="Optional LoRA adapter directory or repo to apply on top of the resolved local evaluator model.",
    )
    parser.add_argument("--evaluator_api_base", type=str, default=None)
    parser.add_argument(
        "--variant",
        type=str,
        choices=["auto", *REWRITE_VARIANTS],
        default=REWRITE_VARIANT_STANDALONE,
    )
    parser.add_argument(
        "--advisor_include_treated_content",
        type=_parse_bool_arg,
        default=True,
    )
    parser.add_argument(
        "--advisor_prompt_template",
        type=str,
        dest="advisor_prompt_template",
        default="news",
    )
    parser.add_argument(
        "--prompt_family",
        type=str,
        dest="advisor_prompt_template",
        help="Alias for --advisor_prompt_template. Controls the rewrite prompt family across advisor, rewriter, and evaluator prompts.",
    )
    parser.add_argument(
        "--rewrite_language",
        type=str,
        default="",
        help=(
            "Optional language constraint for rewriter outputs, e.g. 'Arabic' or "
            "'Simplified Chinese'. Use 'auto' to read translation_language/lang from "
            "the dataset row or fall back to the dataset_spec name."
        ),
    )
    parser.add_argument("--max_examples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_path", type=str, default=None)
    parser.add_argument(
        "--max_workers",
        type=int,
        default=1,
        help=(
            "Number of row-level evaluation worker threads. Local Transformers generation "
            "is serialized per loaded model; workers mainly overlap API rewriter/evaluator calls."
        ),
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Optional directory to write config.json, metrics.json, detailed_results.json, and results.json.",
    )
    parser.add_argument(
        "--output_root",
        type=str,
        default=None,
        help="Root directory used with --dataset_spec. Writes one subdirectory per dataset name.",
    )
    parser.add_argument(
        "--output_base_dir",
        type=str,
        default=None,
        help=(
            "Base directory for automatic result folders when no explicit output destination is set. "
            "Defaults to REWRITE_LOCAL_EVAL_OUTPUT_BASE, or $ADVISOR_RUNS_ROOT/evals "
            "($SCRATCH_ROOT/evals, then ~/advisor_runs/evals as fallback)."
        ),
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--dtype", type=_parse_dtype, default=torch.bfloat16)
    parser.add_argument("--trust_remote_code", type=_parse_bool_arg, default=True)
    parser.add_argument(
        "--attn_implementation",
        type=str,
        choices=["auto", "sdpa", "flash_attention_2", "eager"],
        default="auto",
        help="Transformers local backend attention implementation. Try sdpa first on A100.",
    )
    parser.add_argument(
        "--local_backend",
        type=str,
        choices=["transformers", "vllm"],
        default="transformers",
        help="Backend for non-API local models. vllm is faster for merged/full HF models.",
    )
    parser.add_argument("--vllm_tensor_parallel_size", type=int, default=1)
    parser.add_argument("--vllm_gpu_memory_utilization", type=float, default=0.8)
    parser.add_argument("--vllm_max_model_len", type=int, default=None)
    parser.add_argument("--vllm_enforce_eager", type=_parse_bool_arg, default=False)
    parser.add_argument(
        "--vllm_language_model_only", type=_parse_bool_arg, default=True
    )
    parser.add_argument(
        "--vllm_model_impl",
        type=str,
        choices=["auto", "vllm", "transformers"],
        default="auto",
        help=(
            "vLLM model implementation. Keep auto for the native vLLM path; "
            "use transformers only as an explicit fallback."
        ),
    )
    parser.add_argument(
        "--vllm_runner",
        type=str,
        choices=["auto", "generate"],
        default="auto",
        help=(
            "Optional vLLM runner override. Use generate only if Qwen3.5 still "
            "fails after config architecture and hf_overrides are correct."
        ),
    )
    parser.add_argument("--advisor_max_new_tokens", type=int, default=512)
    parser.add_argument(
        "--advisor_temperature",
        type=float,
        default=0.0,
        help="Sampling temperature for advisor generation. Keep 0.0 for deterministic output; use >0 for multiple diverse attempts.",
    )
    parser.add_argument(
        "--advisor_batch_size",
        type=int,
        default=1,
        help=(
            "Batch size for local advisor generation before API rewriter/evaluator calls. "
            "Use 8 or 16 on A100 to improve GPU utilization."
        ),
    )
    parser.add_argument("--rewriter_max_new_tokens", type=int, default=512)
    parser.add_argument(
        "--rewriter_temperature",
        type=float,
        default=0.0,
        help="Sampling temperature for rewriter generation. Keep 0.0 for deterministic output; use >0 for multiple diverse attempts.",
    )
    parser.add_argument(
        "--rewriter_batch_size",
        type=int,
        default=1,
        help=(
            "Batch size for local rewriter generation before evaluator calls. "
            "Use 4 or 8 for large local standalone models; API rewriters ignore this."
        ),
    )
    parser.add_argument("--evaluator_max_new_tokens", type=int, default=1024)
    parser.add_argument(
        "--evaluator_temperature",
        type=float,
        default=0.0,
        help="Sampling temperature for evaluator generation. Keep 0.0 for deterministic scoring.",
    )
    parser.add_argument(
        "--generate_only",
        action="store_true",
        help=(
            "Run advisor/rewriter generation and save detailed_results.json without "
            "calling the evaluator. Re-run without this flag to generate and score in "
            "one pass."
        ),
    )
    return parser


def _validate_rows(dataset_path: str, input_format: str) -> List[Dict[str, Any]]:
    records = load_records(dataset_path)
    resolved_format = detect_input_format(records, input_format)
    if resolved_format != "constructed":
        raise ValueError(
            "scripts/eval_rewrite_local.py currently supports constructed datasets only. "
            "For raw impression data, keep using advisor_models.rewrite.eval_rewrite."
        )
    return prepare_constructed_rows(records)


def _resolve_dataset_specs(args: argparse.Namespace) -> List[Tuple[str, str]]:
    specs: List[Tuple[str, str]] = []
    for raw_spec in args.dataset_spec or []:
        name, sep, path = str(raw_spec).partition("=")
        name = name.strip()
        path = path.strip()
        if not sep or not name or not path:
            raise ValueError(f"Invalid --dataset_spec {raw_spec!r}; expected name=path")
        specs.append((name, path))

    if args.dataset_path:
        dataset_name = (
            Path(args.dataset_path).parent.name or Path(args.dataset_path).stem
        )
        specs.append((dataset_name, args.dataset_path))

    if not specs:
        raise ValueError(
            "Pass --dataset_path or one or more --dataset_spec name=path values."
        )
    return specs


def _validate_local_adapter_args(args: argparse.Namespace) -> None:
    for stage_name, model, api_base, lora_path in (
        ("advisor", args.advisor_model, args.advisor_api_base, args.advisor_lora_path),
        (
            "rewriter",
            args.rewriter_model,
            args.rewriter_api_base,
            args.rewriter_lora_path,
        ),
        (
            "evaluator",
            args.evaluator_model,
            args.evaluator_api_base,
            args.evaluator_lora_path,
        ),
    ):
        if lora_path and LocalRewriteEvaluator._uses_api_backend(
            model=model,
            api_base=api_base,
        ):
            raise ValueError(
                f"--{stage_name}_lora_path is only supported for local Transformers backends."
            )


def _resolve_local_model_args(
    args: argparse.Namespace,
) -> Dict[str, LocalArtifactResolution]:
    resolutions: Dict[str, LocalArtifactResolution] = {}
    for stage_name in ("advisor", "rewriter", "evaluator"):
        resolution = resolve_local_model_artifact(
            getattr(args, f"{stage_name}_model") or "",
            base_model=getattr(args, f"{stage_name}_base_model"),
            lora_path=getattr(args, f"{stage_name}_lora_path"),
        )
        resolutions[stage_name] = resolution
        setattr(args, f"{stage_name}_model", resolution.model)
        setattr(args, f"{stage_name}_base_model", resolution.base_model)
        setattr(args, f"{stage_name}_lora_path", resolution.lora_path)
    return resolutions


def _resolve_variant(
    args: argparse.Namespace,
    resolutions: Dict[str, LocalArtifactResolution],
) -> str:
    if args.variant != "auto":
        return args.variant

    rewriter_resolution = resolutions.get("rewriter")
    advisor_resolution = resolutions.get("advisor")
    if rewriter_resolution and rewriter_resolution.policy_role == "rewriter":
        if rewriter_resolution.rewriter_mode == "guided":
            return REWRITE_VARIANT_ADVISOR_GUIDED
        return REWRITE_VARIANT_STANDALONE
    if advisor_resolution and advisor_resolution.policy_role == "advisor":
        return REWRITE_VARIANT_ADVISOR_GUIDED
    if (args.advisor_model or "").strip():
        return REWRITE_VARIANT_ADVISOR_GUIDED
    return REWRITE_VARIANT_STANDALONE


def _stringify_resolution(resolution: LocalArtifactResolution) -> Dict[str, Any]:
    return {
        "model": getattr(resolution, "model", ""),
        "base_model": getattr(resolution, "base_model", None),
        "lora_path": getattr(resolution, "lora_path", None),
        "source": getattr(resolution, "source", ""),
        "policy_role": getattr(resolution, "policy_role", ""),
        "rewriter_mode": getattr(resolution, "rewriter_mode", ""),
    }


def _build_eval_config(
    args: argparse.Namespace,
    *,
    dataset_name: str,
    dataset_path: str,
    variant: str,
    resolutions: Dict[str, LocalArtifactResolution],
    num_rows: int,
    output_dir: Optional[str],
) -> Dict[str, Any]:
    return {
        "dataset_name": dataset_name,
        "dataset_path": dataset_path,
        "dataset_specs": list(args.dataset_spec or []),
        "input_format": args.input_format,
        "num_rows": num_rows,
        "max_examples": args.max_examples,
        "max_workers": args.max_workers,
        "advisor_batch_size": args.advisor_batch_size,
        "rewriter_batch_size": args.rewriter_batch_size,
        "generate_only": bool(args.generate_only),
        "seed": args.seed,
        "variant": variant,
        "advisor_include_treated_content": bool(args.advisor_include_treated_content),
        "advisor_prompt_template": args.advisor_prompt_template,
        "rewrite_language": args.rewrite_language,
        "device": args.device,
        "dtype": str(args.dtype).replace("torch.", ""),
        "trust_remote_code": bool(args.trust_remote_code),
        "attn_implementation": args.attn_implementation,
        "local_backend": args.local_backend,
        "vllm": {
            "tensor_parallel_size": args.vllm_tensor_parallel_size,
            "gpu_memory_utilization": args.vllm_gpu_memory_utilization,
            "max_model_len": args.vllm_max_model_len,
            "enforce_eager": args.vllm_enforce_eager,
            "language_model_only": args.vllm_language_model_only,
        },
        "enable_thinking": _env_flag_enabled("ENABLE_THINKING", default=False),
        "reasoning_effort": {
            "rewriter": os.environ.get("REWRITER_REASONING_EFFORT", ""),
            "evaluator": os.environ.get("EVALUATOR_REASONING_EFFORT", ""),
        },
        "max_new_tokens": {
            "advisor": args.advisor_max_new_tokens,
            "rewriter": args.rewriter_max_new_tokens,
            "evaluator": args.evaluator_max_new_tokens,
        },
        "temperature": {
            "advisor": args.advisor_temperature,
            "rewriter": args.rewriter_temperature,
            "evaluator": args.evaluator_temperature,
        },
        "models": {
            "advisor": {
                "model": args.advisor_model,
                "base_model": args.advisor_base_model,
                "lora_path": args.advisor_lora_path,
                "api_base": args.advisor_api_base,
                "resolution": _stringify_resolution(resolutions["advisor"]),
            },
            "rewriter": {
                "model": args.rewriter_model,
                "base_model": args.rewriter_base_model,
                "lora_path": args.rewriter_lora_path,
                "api_base": args.rewriter_api_base,
                "resolution": _stringify_resolution(resolutions["rewriter"]),
            },
            "evaluator": {
                "model": args.evaluator_model,
                "base_model": args.evaluator_base_model,
                "lora_path": args.evaluator_lora_path,
                "api_base": args.evaluator_api_base,
                "resolution": _stringify_resolution(resolutions["evaluator"]),
            },
        },
        "output_path": args.output_path,
        "output_dir": output_dir,
        "output_root": args.output_root,
        "output_base_dir": _resolve_output_base_dir(args),
    }


def _dataset_output_dir(
    args: argparse.Namespace,
    *,
    dataset_name: str,
    run_id: str,
    auto_output_root: Optional[str],
) -> Optional[str]:
    if args.output_root:
        return str(Path(args.output_root) / dataset_name)
    if args.output_dir:
        if args.output_dir.strip().lower() != "auto":
            return args.output_dir
    if auto_output_root:
        return str(Path(auto_output_root) / dataset_name)
    if args.output_path:
        return None
    model_name = _model_output_name(args.advisor_model or args.rewriter_model)
    return str(
        Path(_resolve_output_base_dir(args))
        / f"{run_id}__{model_name}__{_slugify(dataset_name)}"
    )


def _preload_local_backends(
    args: argparse.Namespace, registry: LocalBackendRegistry
) -> None:
    for stage_name in ("advisor", "rewriter", "evaluator"):
        if stage_name == "evaluator" and bool(args.generate_only):
            continue
        model = getattr(args, f"{stage_name}_model")
        api_base = getattr(args, f"{stage_name}_api_base")
        if not model or LocalRewriteEvaluator._uses_api_backend(
            model=model, api_base=api_base
        ):
            continue
        registry.get(
            model=model,
            base_model=getattr(args, f"{stage_name}_base_model"),
            lora_path=getattr(args, f"{stage_name}_lora_path"),
        )


def main() -> None:
    args = build_parser().parse_args()
    resolutions = _resolve_local_model_args(args)
    _validate_local_adapter_args(args)
    variant = _resolve_variant(args, resolutions)
    if variant_uses_advisor(variant) and not (args.advisor_model or "").strip():
        raise ValueError(
            "--advisor_model is required when the resolved variant uses an advisor."
        )
    if not bool(args.generate_only) and not (args.evaluator_model or "").strip():
        raise ValueError("--evaluator_model is required unless --generate_only is set.")
    registry = LocalBackendRegistry(
        device=args.device,
        dtype=args.dtype,
        trust_remote_code=bool(args.trust_remote_code),
        enable_thinking=_env_flag_enabled("ENABLE_THINKING", default=False),
        attn_implementation=args.attn_implementation,
        local_backend=args.local_backend,
        vllm_tensor_parallel_size=args.vllm_tensor_parallel_size,
        vllm_gpu_memory_utilization=args.vllm_gpu_memory_utilization,
        vllm_max_model_len=args.vllm_max_model_len,
        vllm_enforce_eager=bool(args.vllm_enforce_eager),
        vllm_language_model_only=bool(args.vllm_language_model_only),
        vllm_model_impl=args.vllm_model_impl,
        vllm_runner=args.vllm_runner,
    )
    evaluator = LocalRewriteEvaluator(
        advisor_model=args.advisor_model,
        advisor_base_model=args.advisor_base_model,
        advisor_lora_path=args.advisor_lora_path,
        advisor_api_base=args.advisor_api_base,
        rewriter_model=args.rewriter_model,
        rewriter_base_model=args.rewriter_base_model,
        rewriter_lora_path=args.rewriter_lora_path,
        rewriter_api_base=args.rewriter_api_base,
        evaluator_model=args.evaluator_model,
        evaluator_base_model=args.evaluator_base_model,
        evaluator_lora_path=args.evaluator_lora_path,
        evaluator_api_base=args.evaluator_api_base,
        variant=variant,
        registry=registry,
        advisor_include_treated_content=bool(args.advisor_include_treated_content),
        advisor_prompt_template=args.advisor_prompt_template,
        advisor_max_new_tokens=args.advisor_max_new_tokens,
        rewriter_max_new_tokens=args.rewriter_max_new_tokens,
        evaluator_max_new_tokens=args.evaluator_max_new_tokens,
        advisor_temperature=args.advisor_temperature,
        rewriter_temperature=args.rewriter_temperature,
        evaluator_temperature=args.evaluator_temperature,
        rewrite_language=args.rewrite_language,
    )
    _preload_local_backends(args, registry)

    dataset_specs = _resolve_dataset_specs(args)
    if len(dataset_specs) > 1 and args.output_path:
        raise ValueError(
            "--output_path is only supported for a single dataset. Use --output_root for multiple datasets."
        )
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    auto_output_root: Optional[str] = None
    if len(dataset_specs) > 1 and not args.output_root and not args.output_dir:
        model_name = _model_output_name(args.advisor_model or args.rewriter_model)
        auto_output_root = str(
            Path(_resolve_output_base_dir(args)) / f"{run_id}__{model_name}"
        )

    for dataset_name, dataset_path in dataset_specs:
        print(f"Evaluating dataset {dataset_name}: {dataset_path}", flush=True)
        rows = _validate_rows(dataset_path, args.input_format)
        rows = sample_rows(rows, max_examples=args.max_examples, seed=args.seed)
        rows = [dict(row, _dataset_name=dataset_name) for row in rows]
        output_dir = _dataset_output_dir(
            args,
            dataset_name=dataset_name,
            run_id=run_id,
            auto_output_root=auto_output_root,
        )
        results = evaluate_dataset(
            evaluator=evaluator,
            rows=rows,
            max_workers=args.max_workers,
            advisor_batch_size=args.advisor_batch_size,
            rewriter_batch_size=args.rewriter_batch_size,
            generate_only=bool(args.generate_only),
        )
        results["config"] = _build_eval_config(
            args,
            dataset_name=dataset_name,
            dataset_path=dataset_path,
            variant=variant,
            resolutions=resolutions,
            num_rows=len(rows),
            output_dir=output_dir,
        )
        print_report(results["metrics"])
        maybe_write_results(args.output_path, results)
        if output_dir:
            write_results_dir(output_dir, results)


if __name__ == "__main__":
    main()
