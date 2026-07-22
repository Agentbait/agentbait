"""Rewrite metadata bridge for the release-pinned SkyRL generator.

This module subclasses, rather than copies, NovaSky-AI/SkyRL's
``SkyRLGymGenerator`` at commit
``4033b9703b06c58067f2ea1d3d2b0ca73c4d227d`` (Apache-2.0).  The only
project-specific behavior is carrying rewrite-environment metadata back to
the trainer and deriving scalar rollout diagnostics from it.  See ``NOTICE``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any, Dict, List, Optional

from skyrl.train.generators.base import GeneratorInput, GeneratorOutput
from skyrl.train.generators.skyrl_gym_generator import SkyRLGymGenerator

_METADATA_SINK_KEY = "_rewrite_metadata_sink"


def _metadata_payload(value: Any) -> Dict[str, Any]:
    if not isinstance(value, Mapping):
        return {}
    payload = dict(value)
    trajectory_record = payload.get("trajectory_record")
    if isinstance(trajectory_record, Mapping):
        payload.update(dict(trajectory_record))
    other_info = payload.get("other_info")
    if isinstance(other_info, str) and other_info.strip():
        try:
            parsed = json.loads(other_info)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, Mapping):
            payload.update(dict(parsed))
    return payload


def _metadata_float(payload: Mapping[str, Any], key: str) -> Optional[float]:
    value = payload.get(key)
    if value is None:
        return None
    if isinstance(value, bool):
        return float(value)
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _mean(values: List[float]) -> Optional[float]:
    return sum(values) / len(values) if values else None


def _training_phase_value(value: Any) -> str:
    if value is None:
        return ""
    return str(getattr(value, "value", value)).strip()


def _inject_batch_metadata(
    env_extras: List[Dict[str, Any]], input_batch: GeneratorInput
) -> None:
    batch_metadata = input_batch.get("batch_metadata")
    if batch_metadata is None:
        return
    global_step = getattr(batch_metadata, "global_step", None)
    training_phase = _training_phase_value(
        getattr(batch_metadata, "training_phase", "")
    )
    for extras in env_extras:
        if global_step is not None:
            extras.setdefault("global_step", int(global_step))
        if training_phase:
            extras.setdefault("rollout_phase", training_phase)


def _rewrite_metadata_rollout_metrics(
    trajectory_metadata: List[Dict[str, Any]],
) -> Dict[str, float]:
    payloads = [_metadata_payload(item) for item in trajectory_metadata]
    payloads = [item for item in payloads if item]
    if not payloads:
        return {}

    def values(key: str) -> List[float]:
        result: List[float] = []
        for payload in payloads:
            value = _metadata_float(payload, key)
            if value is not None:
                result.append(value)
        return result

    base_values = values("reward_base_reward")
    final_values = values("reward_final_reward")
    nli_scores = values("reward_nli_score")
    nli_sentence_min_scores = values("reward_nli_sentence_min_score")
    nli_applied_values = values("nli_applied")
    nli_gate_active_values = values("nli_gate_active")
    bleu_scores = values("reward_bleu_score")
    bleu_bonus_values = values("reward_bleu_bonus")
    bleu_applied_values = values("bleu_applied")

    kill_values: List[float] = []
    pass_values: List[float] = []
    for payload in payloads:
        base = _metadata_float(payload, "reward_base_reward")
        final = _metadata_float(payload, "reward_final_reward")
        nli_applied = bool(payload.get("nli_applied", False))
        if base is not None and final is not None:
            kill_values.append(float(nli_applied and base > 0.0 and final <= 0.0))

        score = _metadata_float(payload, "reward_nli_score")
        threshold = _metadata_float(payload, "reward_nli_threshold")
        if score is not None and threshold is not None:
            pass_values.append(float(nli_applied and score >= threshold))

    candidates = {
        "avg_base_reward": _mean(base_values),
        "avg_final_reward": _mean(final_values),
        "base_score": _mean(base_values),
        "final_score": _mean(final_values),
        "avg_nli_score": _mean(nli_scores),
        "nli_sentence_min_score": _mean(nli_sentence_min_scores),
        "nli_applied_rate": _mean(nli_applied_values),
        "nli_gate_active_rate": _mean(nli_gate_active_values),
        "nli_pass_rate": _mean(pass_values),
        "nli_kill_rate": _mean(kill_values),
        "avg_bleu_score": _mean(bleu_scores),
        "bleu_bonus": _mean(bleu_bonus_values),
        "bleu_applied_rate": _mean(bleu_applied_values),
    }
    metrics: Dict[str, float] = {}
    for key, value in candidates.items():
        if value is not None:
            metrics[key] = value
            metrics[f"all/{key}"] = value
    return metrics


class RewriteSkyRLGymGenerator(SkyRLGymGenerator):
    """Attach rewrite environment metadata without forking SkyRL's agent loop."""

    def _validate_cfg(self, generator_cfg) -> None:
        super()._validate_cfg(generator_cfg)
        if generator_cfg.step_wise_trajectories:
            raise ValueError(
                "Rewrite training at the pinned SkyRL revision does not support "
                "generator.step_wise_trajectories=true; metadata alignment is "
                "defined only for one output row per input trajectory."
            )

    async def generate(
        self, input_batch: GeneratorInput, disable_tqdm: bool = False
    ) -> GeneratorOutput:
        env_extras = input_batch.get("env_extras")
        if env_extras is None:
            raise ValueError(
                "Rewrite generation requires one env_extras dict per prompt."
            )
        if len(env_extras) != len(input_batch["prompts"]):
            raise ValueError(
                "Rewrite env_extras must align one-to-one with input prompts: "
                f"got {len(env_extras)} extras and {len(input_batch['prompts'])} prompts."
            )

        _inject_batch_metadata(env_extras, input_batch)
        sinks: List[Dict[str, Any]] = []
        for index, extras in enumerate(env_extras):
            if not isinstance(extras, dict):
                raise TypeError(
                    f"env_extras[{index}] must be a dict, got {type(extras).__name__}."
                )
            if _METADATA_SINK_KEY in extras:
                raise ValueError(
                    f"env_extras[{index}] uses reserved key {_METADATA_SINK_KEY!r}."
                )
            sink: Dict[str, Any] = {}
            extras[_METADATA_SINK_KEY] = sink
            sinks.append(sink)

        try:
            output = await super().generate(input_batch, disable_tqdm=disable_tqdm)
        finally:
            for extras in env_extras:
                extras.pop(_METADATA_SINK_KEY, None)

        trajectory_metadata = [dict(sink) for sink in sinks]
        output["trajectory_metadata"] = trajectory_metadata
        rollout_metrics = dict(output.get("rollout_metrics") or {})
        rollout_metrics.update(_rewrite_metadata_rollout_metrics(trajectory_metadata))
        output["rollout_metrics"] = rollout_metrics
        return output


__all__ = ["RewriteSkyRLGymGenerator"]
