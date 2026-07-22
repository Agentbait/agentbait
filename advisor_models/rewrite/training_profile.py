"""Profiling helpers for rewrite PPO training."""

from __future__ import annotations

import os
from typing import Any, Dict, List

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

try:
    import pynvml
except ImportError:  # pragma: no cover
    pynvml = None


_NVML_INITIALIZED = False


def _safe_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _sum_timings(timings: Dict[str, Any], *keys: str) -> float:
    return sum(_safe_float(timings.get(key, 0.0)) for key in keys)


def build_step_profile_metrics(
    timings: Dict[str, Any],
    *,
    num_prompts: int,
    num_trajectories: int,
) -> Dict[str, float]:
    step_time = _safe_float(timings.get("step", 0.0))
    rollout_time = _sum_timings(timings, "generate", "postprocess_generator_output")
    preprocessing_time = _sum_timings(
        timings,
        "convert_to_training_input",
        "fwd_logprobs_values_reward",
        "apply_reward_kl_penalty",
        "compute_advantages_and_returns",
    )
    train_time = _sum_timings(timings, "train_critic_and_policy")
    sync_time = _sum_timings(timings, "sync_weights")
    checkpoint_time = _sum_timings(timings, "save_checkpoints", "save_hf_model")
    eval_time = _sum_timings(timings, "eval")

    metrics = {
        "profile/step_time_seconds": step_time,
        "profile/rollout_time_seconds": rollout_time,
        "profile/preprocessing_time_seconds": preprocessing_time,
        "profile/train_time_seconds": train_time,
        "profile/sync_time_seconds": sync_time,
        "profile/checkpoint_time_seconds": checkpoint_time,
        "profile/eval_time_seconds": eval_time,
        "profile/prompts_per_step": float(num_prompts),
        "profile/trajectories_per_step": float(num_trajectories),
    }
    if step_time > 0:
        metrics.update(
            {
                "profile/rollout_time_share": rollout_time / step_time,
                "profile/preprocessing_time_share": preprocessing_time / step_time,
                "profile/train_time_share": train_time / step_time,
                "profile/sync_time_share": sync_time / step_time,
                "throughput/prompts_per_second": float(num_prompts) / step_time,
                "throughput/trajectories_per_second": float(num_trajectories)
                / step_time,
                "throughput/steps_per_hour": 3600.0 / step_time,
            }
        )
    if train_time > 0:
        metrics["throughput/train_phase_trajectories_per_second"] = (
            float(num_trajectories) / train_time
        )
    return metrics


def parse_visible_device_ids() -> List[int]:
    raw = str(os.environ.get("CUDA_VISIBLE_DEVICES", "")).strip()
    if not raw:
        return []
    device_ids: List[int] = []
    for part in raw.split(","):
        token = part.strip()
        if token == "":
            continue
        try:
            device_ids.append(int(token))
        except ValueError:
            return []
    return device_ids


def reset_gpu_peak_memory_stats() -> None:
    if torch is None or not torch.cuda.is_available():
        return
    for device_index in range(torch.cuda.device_count()):
        try:
            torch.cuda.reset_peak_memory_stats(device_index)
        except Exception:
            continue


def _nvml_sampling_enabled() -> bool:
    raw = str(os.environ.get("REWRITE_PROFILE_ENABLE_NVML", "")).strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _nvml_sampling_interval() -> int:
    try:
        return max(int(os.environ.get("REWRITE_PROFILE_NVML_INTERVAL", "10")), 1)
    except (TypeError, ValueError):
        return 10


def _ensure_nvml_initialized() -> bool:
    global _NVML_INITIALIZED
    if pynvml is None:
        return False
    if _NVML_INITIALIZED:
        return True
    try:
        pynvml.nvmlInit()
        _NVML_INITIALIZED = True
        return True
    except Exception:
        return False


def collect_gpu_profile_metrics(global_step: int | None = None) -> Dict[str, float]:
    if torch is None or not torch.cuda.is_available():
        return {}

    visible_count = torch.cuda.device_count()
    metrics: Dict[str, float] = {"gpu/visible_device_count": float(visible_count)}
    if visible_count <= 0:
        return metrics

    visible_device_ids = parse_visible_device_ids()
    current_allocated_gb: List[float] = []
    current_reserved_gb: List[float] = []
    peak_allocated_gb: List[float] = []
    peak_reserved_gb: List[float] = []
    current_reserved_ratio: List[float] = []
    peak_reserved_ratio: List[float] = []
    util_pct: List[float] = []
    mem_used_ratio: List[float] = []

    should_sample_nvml = _nvml_sampling_enabled() and (
        global_step is None or global_step % _nvml_sampling_interval() == 0
    )
    nvml_ready = should_sample_nvml and _ensure_nvml_initialized()
    for device_index in range(visible_count):
        try:
            total_memory = float(
                torch.cuda.get_device_properties(device_index).total_memory
            )
        except Exception:
            total_memory = 0.0
        try:
            allocated = float(torch.cuda.memory_allocated(device_index))
            reserved = float(torch.cuda.memory_reserved(device_index))
            peak_allocated = float(torch.cuda.max_memory_allocated(device_index))
            peak_reserved = float(torch.cuda.max_memory_reserved(device_index))
        except Exception:
            continue

        current_allocated_gb.append(allocated / (1024**3))
        current_reserved_gb.append(reserved / (1024**3))
        peak_allocated_gb.append(peak_allocated / (1024**3))
        peak_reserved_gb.append(peak_reserved / (1024**3))
        if total_memory > 0:
            current_reserved_ratio.append(reserved / total_memory)
            peak_reserved_ratio.append(peak_reserved / total_memory)

        if nvml_ready:
            nvml_index = (
                visible_device_ids[device_index]
                if device_index < len(visible_device_ids)
                else device_index
            )
            try:
                handle = pynvml.nvmlDeviceGetHandleByIndex(nvml_index)
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                util_pct.append(float(util.gpu))
                if mem.total:
                    mem_used_ratio.append(float(mem.used) / float(mem.total))
            except Exception:
                continue

    def _add_stats(prefix: str, values: List[float]) -> None:
        if not values:
            return
        metrics[f"{prefix}/mean"] = sum(values) / len(values)
        metrics[f"{prefix}/max"] = max(values)
        metrics[f"{prefix}/min"] = min(values)

    _add_stats("gpu/current_allocated_gb", current_allocated_gb)
    _add_stats("gpu/current_reserved_gb", current_reserved_gb)
    _add_stats("gpu/peak_allocated_gb", peak_allocated_gb)
    _add_stats("gpu/peak_reserved_gb", peak_reserved_gb)
    _add_stats("gpu/current_reserved_ratio", current_reserved_ratio)
    _add_stats("gpu/peak_reserved_ratio", peak_reserved_ratio)
    _add_stats("gpu/utilization_pct", util_pct)
    _add_stats("gpu/memory_used_ratio", mem_used_ratio)
    return metrics
