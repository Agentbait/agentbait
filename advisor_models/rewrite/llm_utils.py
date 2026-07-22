"""Shared LiteLLM helpers for rewrite experiments."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import litellm
from litellm import completion, completion_cost
from openai import OpenAI

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None


@dataclass
class CompletionResult:
    content: str
    request_failed: bool = False
    error_type: str = ""
    error_category: str = ""
    error_message: str = ""
    backend: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0


OPENROUTER_API_BASE = "https://openrouter.ai/api/v1"
ALLOWED_REASONING_EFFORTS = {"none", "minimal", "low", "medium", "high", "xhigh"}
ALLOWED_OPENROUTER_SERVICE_TIERS = {"auto", "default", "flex", "priority"}

# Suppress LiteLLM provider/help noise; request/error handling is surfaced by our own logs.
litellm.suppress_debug_info = True


def _coerce_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _coerce_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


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


def _resolve_usage_logging_paths() -> Dict[str, str]:
    return {
        "jsonl": os.environ.get("REWRITE_OPENAI_USAGE_JSONL", "").strip(),
        "jsonl_max_lines": os.environ.get(
            "REWRITE_OPENAI_USAGE_JSONL_MAX_LINES", ""
        ).strip(),
        "csv": os.environ.get("REWRITE_OPENAI_USAGE_CSV", "").strip(),
        "summary": os.environ.get("REWRITE_OPENAI_USAGE_SUMMARY_JSON", "").strip(),
        "summary_min_interval_seconds": os.environ.get(
            "REWRITE_OPENAI_USAGE_SUMMARY_MIN_INTERVAL_SECONDS", ""
        ).strip(),
        "tag": os.environ.get("REWRITE_OPENAI_USAGE_TAG", "").strip()
        or os.environ.get("REWRITE_RUN_TAG", "").strip()
        or "rewrite",
        "note": os.environ.get("REWRITE_OPENAI_USAGE_NOTE", "").strip(),
    }


def _lock_file(handle) -> None:
    if fcntl is not None:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)


def _unlock_file(handle) -> None:
    if fcntl is not None:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _write_json(path: str, payload: Dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8") as handle:
        _lock_file(handle)
        try:
            json.dump(payload, handle, ensure_ascii=True, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
        finally:
            _unlock_file(handle)


def _append_line(path: str, line: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "a", encoding="utf-8") as handle:
        _lock_file(handle)
        try:
            handle.write(line)
            handle.flush()
        finally:
            _unlock_file(handle)


def _usage_jsonl_state_path(jsonl_path: str) -> Path:
    target = Path(jsonl_path)
    return target.parent / ".usage_jsonl_state.json"


def _usage_jsonl_shard_path(jsonl_path: str, index: int) -> Path:
    target = Path(jsonl_path)
    stem = target.stem
    suffix = "".join(target.suffixes) or ".jsonl"
    return target.parent / f"{stem}_{index:05d}{suffix}"


def _append_jsonl_with_rotation(path: str, line: str, max_lines: int) -> None:
    if max_lines <= 0:
        _append_line(path, line)
        return

    state_path = _usage_jsonl_state_path(path)
    state_path.parent.mkdir(parents=True, exist_ok=True)

    with open(state_path, "a+", encoding="utf-8") as handle:
        _lock_file(handle)
        try:
            handle.seek(0)
            try:
                state = json.load(handle)
            except json.JSONDecodeError:
                state = {}

            if not isinstance(state, dict):
                state = {}

            current_index = _coerce_int(state.get("current_index", 1))
            current_line_count = _coerce_int(state.get("current_line_count", 0))
            if current_index <= 0:
                current_index = 1
            if current_line_count < 0:
                current_line_count = 0

            if current_line_count >= max_lines:
                current_index += 1
                current_line_count = 0

            shard_path = _usage_jsonl_shard_path(path, current_index)
            _append_line(str(shard_path), line)

            current_line_count += 1
            state = {
                "current_index": current_index,
                "current_line_count": current_line_count,
                "max_lines": max_lines,
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            handle.seek(0)
            handle.truncate()
            json.dump(state, handle, ensure_ascii=True, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
        finally:
            _unlock_file(handle)


def _ensure_csv_header(path: str) -> None:
    target = Path(path)
    if target.exists() and target.stat().st_size > 0:
        return
    header = (
        "timestamp,run_tag,run_note,stage,model,backend,api_base,prompt_tokens,"
        "completion_tokens,total_tokens,reasoning_tokens,cost_usd,request_failed,"
        "error_category\n"
    )
    _append_line(path, header)


def _extract_usage_fields(response: Any) -> Dict[str, int]:
    usage = _safe_get(response, "usage", {})
    prompt_tokens = _coerce_int(_safe_get(usage, "prompt_tokens", 0))
    completion_tokens = _coerce_int(_safe_get(usage, "completion_tokens", 0))
    total_tokens = _coerce_int(_safe_get(usage, "total_tokens", 0))

    completion_details = _safe_get(usage, "completion_tokens_details", {})
    reasoning_tokens = _coerce_int(_safe_get(completion_details, "reasoning_tokens", 0))

    if total_tokens <= 0:
        total_tokens = prompt_tokens + completion_tokens

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "reasoning_tokens": reasoning_tokens,
    }


def _compute_cost_usd(response: Any, model: str) -> float:
    try:
        return _coerce_float(
            completion_cost(completion_response=response, model=model or None)
        )
    except Exception:
        return 0.0


def _update_usage_summary(summary_path: str, event: Dict[str, Any]) -> None:
    target = Path(summary_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "a+", encoding="utf-8") as handle:
        _lock_file(handle)
        try:
            handle.seek(0)
            try:
                summary = json.load(handle)
            except json.JSONDecodeError:
                summary = {}

            if not isinstance(summary, dict):
                summary = {}

            summary.setdefault("run_tag", event["run_tag"])
            summary.setdefault("run_note", event["run_note"])
            summary.setdefault("updated_at", event["timestamp"])
            summary.setdefault("totals", {})
            summary.setdefault("by_stage", {})
            summary.setdefault("by_model", {})
            summary["updated_at"] = event["timestamp"]

            totals = summary["totals"]
            totals["requests"] = _coerce_int(totals.get("requests")) + 1
            totals["request_failures"] = _coerce_int(
                totals.get("request_failures")
            ) + int(bool(event["request_failed"]))
            totals["prompt_tokens"] = (
                _coerce_int(totals.get("prompt_tokens")) + event["prompt_tokens"]
            )
            totals["completion_tokens"] = (
                _coerce_int(totals.get("completion_tokens"))
                + event["completion_tokens"]
            )
            totals["total_tokens"] = (
                _coerce_int(totals.get("total_tokens")) + event["total_tokens"]
            )
            totals["reasoning_tokens"] = (
                _coerce_int(totals.get("reasoning_tokens")) + event["reasoning_tokens"]
            )
            totals["cost_usd"] = (
                _coerce_float(totals.get("cost_usd")) + event["cost_usd"]
            )

            for group_name, key in (
                ("by_stage", event["stage"]),
                ("by_model", event["model"]),
            ):
                bucket = summary[group_name].setdefault(
                    key,
                    {
                        "requests": 0,
                        "request_failures": 0,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                        "reasoning_tokens": 0,
                        "cost_usd": 0.0,
                    },
                )
                bucket["requests"] += 1
                bucket["request_failures"] += int(bool(event["request_failed"]))
                bucket["prompt_tokens"] += event["prompt_tokens"]
                bucket["completion_tokens"] += event["completion_tokens"]
                bucket["total_tokens"] += event["total_tokens"]
                bucket["reasoning_tokens"] += event["reasoning_tokens"]
                bucket["cost_usd"] += event["cost_usd"]

            handle.seek(0)
            handle.truncate()
            json.dump(summary, handle, ensure_ascii=True, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
        finally:
            _unlock_file(handle)


def _best_effort_usage_log(path: str, sink_name: str, writer) -> None:
    try:
        writer()
    except OSError as exc:
        print(
            "[rewrite.llm] "
            f"usage_log_failed sink={sink_name} path={path} error_type={type(exc).__name__} error={exc}",
            flush=True,
        )


def _should_update_usage_summary(
    summary_path: str, min_interval_seconds: float
) -> bool:
    if min_interval_seconds <= 0:
        return True
    target = Path(summary_path)
    if not target.exists():
        return True
    try:
        age_seconds = time.time() - target.stat().st_mtime
    except OSError:
        return True
    return age_seconds >= min_interval_seconds


def _log_usage_event(
    *,
    request_stage: str,
    model: str,
    backend: str,
    api_base: Optional[str],
    response: Any = None,
    request_failed: bool = False,
    error_category: str = "",
) -> Dict[str, Any]:
    config = _resolve_usage_logging_paths()
    usage = (
        _extract_usage_fields(response)
        if response is not None
        else {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "reasoning_tokens": 0,
        }
    )
    cost_usd = _compute_cost_usd(response, model) if response is not None else 0.0
    event = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "run_tag": config["tag"],
        "run_note": config["note"],
        "stage": request_stage,
        "model": model,
        "backend": backend,
        "api_base": api_base or "",
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": usage["completion_tokens"],
        "total_tokens": usage["total_tokens"],
        "reasoning_tokens": usage["reasoning_tokens"],
        "cost_usd": cost_usd,
        "request_failed": bool(request_failed),
        "error_category": error_category,
    }

    if not any((config["jsonl"], config["csv"], config["summary"])):
        return event

    if config["jsonl"]:
        jsonl_max_lines = _coerce_int(config["jsonl_max_lines"])
        _best_effort_usage_log(
            config["jsonl"],
            "jsonl",
            lambda: (
                _append_jsonl_with_rotation(
                    config["jsonl"],
                    json.dumps(event, ensure_ascii=True, sort_keys=True) + "\n",
                    jsonl_max_lines,
                )
                if jsonl_max_lines > 0
                else _append_line(
                    config["jsonl"],
                    json.dumps(event, ensure_ascii=True, sort_keys=True) + "\n",
                )
            ),
        )
    if config["csv"]:
        csv_line = (
            f"{event['timestamp']},{json.dumps(event['run_tag'])},{json.dumps(event['run_note'])},"
            f"{event['stage']},{json.dumps(event['model'])},{json.dumps(event['backend'])},"
            f"{json.dumps(event['api_base'])},{event['prompt_tokens']},{event['completion_tokens']},"
            f"{event['total_tokens']},{event['reasoning_tokens']},{event['cost_usd']:.10f},"
            f"{int(event['request_failed'])},{event['error_category']}\n"
        )
        _best_effort_usage_log(
            config["csv"],
            "csv",
            lambda: (
                _ensure_csv_header(config["csv"]),
                _append_line(config["csv"], csv_line),
            ),
        )
    if config["summary"]:
        summary_min_interval_seconds = _coerce_float(
            config["summary_min_interval_seconds"]
        )
        if _should_update_usage_summary(
            config["summary"], summary_min_interval_seconds
        ):
            _best_effort_usage_log(
                config["summary"],
                "summary",
                lambda: _update_usage_summary(config["summary"], event),
            )

    return event


def _safe_get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def extract_message_content(choice: Any) -> str:
    """Extract text content from a LiteLLM/OpenAI-style response choice."""
    message = _safe_get(choice, "message")
    content = _safe_get(message, "content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
            else:
                text = _safe_get(item, "text")
            if text:
                parts.append(str(text))
        return "".join(parts).strip()
    return ""


def _strip_openrouter_prefix(model: str) -> str:
    model_name = (model or "").strip()
    if model_name.lower().startswith("openrouter/"):
        return model_name.split("/", 1)[1]
    return model_name


def _strip_openai_prefix(model: str) -> str:
    model_name = (model or "").strip()
    if model_name.lower().startswith("openai/"):
        return model_name.split("/", 1)[1]
    return model_name


def _is_openrouter_api_base(api_base: Optional[str]) -> bool:
    if not api_base:
        return False
    parsed = urlparse(api_base)
    netloc = parsed.netloc.lower()
    return "openrouter.ai" in netloc or "openrouter.ai" in api_base.lower()


def _is_openrouter_request(model: str, api_base: Optional[str]) -> bool:
    model_name = (model or "").strip().lower()
    return model_name.startswith("openrouter/") or _is_openrouter_api_base(api_base)


def _family_model_name(model: str, api_base: Optional[str]) -> str:
    model_name = (model or "").strip()
    if _is_openrouter_request(model_name, api_base):
        model_name = _strip_openrouter_prefix(model_name)
        if "/" in model_name:
            model_name = model_name.split("/", 1)[1]
    model_name = _strip_openai_prefix(model_name)
    return model_name.lower()


def _reasoning_effort_env_name(request_stage: str) -> str:
    normalized = (request_stage or "").strip().upper() or "REWRITER"
    return f"{normalized}_REASONING_EFFORT"


def _reasoning_exclude_env_name(request_stage: str) -> str:
    normalized = (request_stage or "").strip().upper() or "REWRITER"
    return f"{normalized}_REASONING_EXCLUDE"


def _resolve_reasoning_effort(request_stage: str) -> Optional[str]:
    raw = os.environ.get(_reasoning_effort_env_name(request_stage), "").strip().lower()
    if not raw:
        return None
    if raw not in ALLOWED_REASONING_EFFORTS:
        raise ValueError(
            f"Unsupported reasoning effort {raw!r}. "
            f"Expected one of {sorted(ALLOWED_REASONING_EFFORTS)}."
        )
    return raw


def _resolve_request_target(
    model: str,
    api_base: Optional[str],
) -> Dict[str, Optional[str]]:
    resolved_model = model
    resolved_api_base = api_base
    api_key = None

    if _is_openrouter_request(model, api_base):
        resolved_model = _strip_openrouter_prefix(model)
        resolved_api_base = resolved_api_base or OPENROUTER_API_BASE
        api_key = os.environ.get("OPENROUTER_API_KEY", "").strip() or None
    elif _infer_backend(model, api_base) == "openai":
        resolved_model = _strip_openai_prefix(model)
        api_key = os.environ.get("OPENAI_API_KEY", "").strip() or None

    return {
        "model": resolved_model,
        "api_base": resolved_api_base,
        "api_key": api_key,
    }


def _completion_temperature_kwargs(
    model: str,
    temperature: float,
    api_base: Optional[str],
) -> Dict[str, float]:
    model_name = _family_model_name(model, api_base)
    if model_name.startswith("gpt-5"):
        return {"temperature": 1}
    return {"temperature": temperature}


def _openai_max_tokens_kwargs(
    model: str,
    api_base: Optional[str],
    max_tokens: Optional[int],
) -> Dict[str, int]:
    if max_tokens is None:
        return {}
    model_name = _family_model_name(model, api_base)
    if model_name.startswith("gpt-5"):
        return {"max_completion_tokens": max_tokens}
    return {"max_tokens": max_tokens}


def _completion_extra_kwargs(model: str, api_base: Optional[str]) -> Dict[str, Any]:
    if _is_openrouter_request(model, api_base):
        return {}
    if _infer_backend(model, api_base) == "openai":
        return {}
    model_name = (model or "").strip().lower()
    if model_name.startswith(("gemini/", "vertex_ai/")):
        return {}
    return {
        "extra_body": {
            "chat_template_kwargs": {
                "enable_thinking": _env_flag_enabled("ENABLE_THINKING", default=False)
            }
        }
    }


def _completion_reasoning_kwargs(
    request_stage: str,
    model: str,
    api_base: Optional[str],
) -> Dict[str, Any]:
    effort = _resolve_reasoning_effort(request_stage)
    if _is_openrouter_request(model, api_base):
        exclude = _env_flag_enabled(
            _reasoning_exclude_env_name(request_stage), default=False
        )
        if effort is None and not exclude:
            return {}
        reasoning: Dict[str, Any] = {}
        if effort is not None:
            reasoning["effort"] = effort
        if exclude:
            reasoning["exclude"] = True
        return {"reasoning": reasoning}
    if _infer_backend(model, api_base) == "openai" and effort is not None:
        return {"reasoning_effort": effort}
    return {}


def _completion_service_tier_kwargs(
    model: str, api_base: Optional[str]
) -> Dict[str, str]:
    if not _is_openrouter_request(model, api_base):
        return {}
    raw = os.environ.get("OPENROUTER_SERVICE_TIER", "").strip().lower()
    if not raw:
        return {}
    if raw not in ALLOWED_OPENROUTER_SERVICE_TIERS:
        raise ValueError(
            f"Unsupported OpenRouter service tier {raw!r}. "
            f"Expected one of {sorted(ALLOWED_OPENROUTER_SERVICE_TIERS)}."
        )
    return {"service_tier": raw}


def _infer_backend(model: str, api_base: Optional[str]) -> str:
    if _is_openrouter_request(model, api_base):
        return "openrouter.ai"
    if api_base:
        parsed = urlparse(api_base)
        if parsed.netloc:
            netloc = parsed.netloc.lower()
            if netloc in {"api.openai.com", "openai.com"} or netloc.endswith(
                ".openai.com"
            ):
                return "openai"
            return parsed.netloc
        return api_base
    model_name = _strip_openai_prefix((model or "").strip()).lower()
    if model_name.startswith("gpt-"):
        return "openai"
    if model_name.startswith("gemini/"):
        return "gemini"
    if model_name.startswith("vertex_ai/"):
        return "vertex_ai"
    return "custom"


def _classify_request_error(exc: Exception) -> str:
    message = f"{type(exc).__name__}: {exc}".lower()
    if (
        "incorrect api key" in message
        or "invalid_api_key" in message
        or "401" in message
    ):
        return "auth_401"
    if "403" in message or "permission" in message or "forbidden" in message:
        return "permission_403"
    if "badrequest" in message or "400" in message or "json body" in message:
        return "bad_request"
    return "other"


def _is_unsupported_reasoning_error(exc: Exception) -> bool:
    message = f"{type(exc).__name__}: {exc}".lower()
    return (
        "unknown parameter: 'reasoning'" in message
        or 'unknown parameter: "reasoning"' in message
        or "unknown parameter: 'reasoning_effort'" in message
        or 'unknown parameter: "reasoning_effort"' in message
    )


def _dispatch_completion(
    *,
    model: str,
    messages: List[Dict[str, Any]],
    api_base: Optional[str],
    api_key: Optional[str],
    timeout: float,
    max_tokens: Optional[int],
    temperature_kwargs: Dict[str, float],
    extra_kwargs: Dict[str, Any],
) -> Any:
    if _is_openrouter_request(model, api_base):
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY is not set")
        client = OpenAI(base_url=api_base, api_key=api_key)
        kwargs: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "timeout": timeout,
            **temperature_kwargs,
        }
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if extra_kwargs:
            kwargs["extra_body"] = extra_kwargs
        return client.chat.completions.create(**kwargs)

    if _infer_backend(model, api_base) == "openai":
        client = OpenAI(api_key=api_key)
        kwargs = {
            "model": model,
            "messages": messages,
            "timeout": timeout,
            **temperature_kwargs,
        }
        kwargs.update(_openai_max_tokens_kwargs(model, api_base, max_tokens))
        kwargs.update(extra_kwargs)
        return client.chat.completions.create(**kwargs)

    kwargs = {
        "model": model,
        "messages": messages,
        "timeout": timeout,
        "base_url": api_base,
        **temperature_kwargs,
        **extra_kwargs,
    }
    if api_key:
        kwargs["api_key"] = api_key
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    return completion(**kwargs)


def _without_reasoning_kwargs(extra_kwargs: Dict[str, Any]) -> Dict[str, Any]:
    sanitized = dict(extra_kwargs)
    sanitized.pop("reasoning", None)
    sanitized.pop("reasoning_effort", None)
    return sanitized


def request_text_completion(
    *,
    request_stage: str,
    model: str,
    messages: List[Dict[str, Any]],
    api_base: Optional[str],
    temperature: float,
    timeout: float = 120.0,
    max_tokens: Optional[int] = None,
    evaluator_mode: bool = False,
) -> CompletionResult:
    """Run a standardized LiteLLM text completion for rewrite tasks."""
    resolved_target = _resolve_request_target(model, api_base)
    resolved_model = resolved_target["model"] or model
    resolved_api_base = resolved_target["api_base"]
    resolved_api_key = resolved_target["api_key"]
    backend = _infer_backend(model, resolved_api_base)
    temperature_kwargs = _completion_temperature_kwargs(
        model,
        temperature,
        resolved_api_base,
    )
    extra_kwargs = {
        **_completion_extra_kwargs(model, resolved_api_base),
        **_completion_reasoning_kwargs(request_stage, model, resolved_api_base),
        **_completion_service_tier_kwargs(model, resolved_api_base),
    }
    try:
        try:
            response = _dispatch_completion(
                model=resolved_model,
                messages=messages,
                api_base=resolved_api_base,
                api_key=resolved_api_key,
                timeout=timeout,
                max_tokens=max_tokens,
                temperature_kwargs=temperature_kwargs,
                extra_kwargs=extra_kwargs,
            )
        except Exception as exc:
            if _is_unsupported_reasoning_error(exc):
                print(
                    "[rewrite.llm] "
                    f"retry_without_reasoning stage={request_stage} model={resolved_model} "
                    f"backend={backend} api_base={resolved_api_base or '-'}",
                    flush=True,
                )
                response = _dispatch_completion(
                    model=resolved_model,
                    messages=messages,
                    api_base=resolved_api_base,
                    api_key=resolved_api_key,
                    timeout=timeout,
                    max_tokens=max_tokens,
                    temperature_kwargs=temperature_kwargs,
                    extra_kwargs=_without_reasoning_kwargs(extra_kwargs),
                )
            else:
                raise
        content = extract_message_content(response.choices[0])
        usage_event = _log_usage_event(
            request_stage=request_stage,
            model=resolved_model,
            backend=backend,
            api_base=resolved_api_base,
            response=response,
        )
        if not content:
            print(
                "[rewrite.llm] "
                f"request_empty stage={request_stage} model={resolved_model} "
                f"backend={backend} api_base={resolved_api_base or '-'}",
                flush=True,
            )
        return CompletionResult(
            content=content,
            backend=backend,
            prompt_tokens=_coerce_int(usage_event.get("prompt_tokens")),
            completion_tokens=_coerce_int(usage_event.get("completion_tokens")),
            total_tokens=_coerce_int(usage_event.get("total_tokens")),
            reasoning_tokens=_coerce_int(usage_event.get("reasoning_tokens")),
            cost_usd=_coerce_float(usage_event.get("cost_usd")),
        )
    except Exception as exc:  # pragma: no cover
        error_type = type(exc).__name__
        error_category = _classify_request_error(exc)
        _log_usage_event(
            request_stage=request_stage,
            model=resolved_model,
            backend=backend,
            api_base=resolved_api_base,
            response=None,
            request_failed=True,
            error_category=error_category,
        )
        print(
            "[rewrite.llm] "
            f"request_failed stage={request_stage} model={resolved_model} "
            f"backend={backend} api_base={resolved_api_base or '-'} "
            f"error_type={error_type} error_category={error_category} error={exc}",
            flush=True,
        )
        return CompletionResult(
            content="",
            request_failed=True,
            error_type=error_type,
            error_category=error_category,
            error_message=str(exc),
            backend=backend,
        )
