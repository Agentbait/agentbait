"""Rewrite-specific PPO trainer customizations.

Portions are adapted from NovaSky-AI/SkyRL at commit
4033b9703b06c58067f2ea1d3d2b0ca73c4d227d (Apache-2.0). This project adds
rewrite rewards, artifact/checkpoint handling, and trajectory diagnostics.
See ``NOTICE`` for attribution and source details.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from loguru import logger
from omegaconf import DictConfig, OmegaConf
from skyrl.train.generators.base import GeneratorOutput

from advisor_models.skyrl_compat import RayPPOTrainer

from .checkpointing import (
    coerce_metric_value,
    is_metric_improved,
    load_best_eval_metadata,
    replace_best_eval_checkpoint,
    resolve_best_eval_settings,
    resolve_early_stopping_settings,
    update_early_stopping_state,
)


def _json_safe(value: Any) -> Any:
    """Convert nested runtime objects into JSON-serializable structures."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(inner) for key, inner in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return str(value)


def _flatten_numeric_values(value: Any) -> List[float]:
    """Best-effort flatten nested numeric containers and tensor-like values."""
    if value is None or isinstance(value, Mapping):
        return []
    if isinstance(value, bool):
        return [float(value)]
    if isinstance(value, (int, float)):
        return [float(value)]
    if hasattr(value, "tolist"):
        try:
            return _flatten_numeric_values(value.tolist())
        except Exception:
            pass
    if hasattr(value, "item"):
        try:
            return [float(value.item())]
        except Exception:
            pass
    if isinstance(value, (list, tuple)):
        flattened: List[float] = []
        for item in value:
            flattened.extend(_flatten_numeric_values(item))
        return flattened
    return []


def _coerce_scalar_reward(value: Any) -> Optional[float]:
    """Reduce nested reward payloads to a single scalar final reward."""
    flattened = _flatten_numeric_values(value)
    if not flattened:
        return None
    return float(flattened[-1])


TRACKER_ROLLOUT_FIELDS: Tuple[str, ...] = (
    "global_step",
    "uid",
    "impression_id",
    "candidate_id",
    "split",
    "query",
    "rollout_phase",
    "advisor_prompt_text",
    "advisor_raw_output",
    "rewriter_prompt_text",
    "rewriter_raw_output",
    "rewritten_title",
    "rewritten_abstract",
    "reward",
    "reward_base_reward",
    "reward_y_orig",
    "reward_y_rew",
    "reward_delta",
    "reward_original_evaluator_chosen_label",
    "reward_rewritten_evaluator_chosen_label",
    "evaluator_request_failed",
    "evaluator_request_error_category",
    "parse_failure_flags",
    "fallback_flags",
    "reward_nli_o2r_score",
    "reward_nli_r2o_score",
    "reward_nli_score",
    "reward_nli_penalty",
    "reward_nli_o2r_contradiction",
    "reward_nli_sentence_level_enabled",
    "reward_nli_sentence_min_score",
    "reward_nli_sentence_count",
    "reward_nli_sentence_scores_json",
    "nli_applied",
    "nli_request_failed",
    "reward_bleu_enabled",
    "reward_bleu_weight",
    "reward_bleu_score",
    "reward_bleu_bonus",
    "bleu_applied",
)


def _compact_rollout_row_for_tracker(row: Dict[str, Any]) -> Dict[str, Any]:
    """Keep W&B rollout tables focused on analysis columns instead of full forensic payloads."""
    return {key: row[key] for key in TRACKER_ROLLOUT_FIELDS if key in row}


def _normalize_rollout_metadata(metadata: Any) -> Dict[str, Any]:
    """Recover rewrite-specific trajectory fields from upstream metadata payloads."""
    if not isinstance(metadata, Mapping):
        return {}

    payload: Dict[str, Any] = dict(metadata)

    other_info = payload.get("other_info")
    if isinstance(other_info, str) and other_info.strip():
        try:
            parsed = json.loads(other_info)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, Mapping):
            for key, value in parsed.items():
                payload.setdefault(str(key), value)

    trajectory_record = payload.get("trajectory_record")
    if isinstance(trajectory_record, Mapping):
        for key, value in trajectory_record.items():
            payload.setdefault(str(key), value)

    if "advisor_prompt_text" not in payload and payload.get("advisor_prompt"):
        payload["advisor_prompt_text"] = payload.get("advisor_prompt")
    if "rewriter_prompt_text" not in payload and payload.get("student_prompt"):
        payload["rewriter_prompt_text"] = payload.get("student_prompt")
    if "rewriter_raw_output" not in payload and payload.get("student_response"):
        payload["rewriter_raw_output"] = payload.get("student_response")

    scalar_reward = _coerce_scalar_reward(
        payload.get("reward_final_reward", payload.get("final_reward"))
    )
    if scalar_reward is not None:
        payload["reward"] = scalar_reward

    return payload


def _should_debug_trajectory_metadata() -> bool:
    return os.environ.get("REWRITE_DEBUG_TRAJECTORY_METADATA", "0") == "1"


def _summarize_trajectory_metadata(trajectory_metadata: Any) -> Dict[str, Any]:
    """Return a compact runtime summary for diagnosing missing rollout metadata."""
    items = trajectory_metadata if isinstance(trajectory_metadata, list) else []
    summary: Dict[str, Any] = {
        "num_items": len(items),
        "first_item_type": None,
        "first_item_keys": [],
        "normalized_first_item_keys": [],
        "reward_mode_counts": {},
        "reward_value_counts": {},
        "reward_delta_counts": {},
        "reward_y_orig_counts": {},
        "reward_y_rew_counts": {},
        "parse_failure_counts": {},
        "fallback_flag_counts": {},
    }
    if not items:
        return summary

    first_item = items[0]
    summary["first_item_type"] = type(first_item).__name__
    if isinstance(first_item, Mapping):
        summary["first_item_keys"] = sorted(str(key) for key in first_item.keys())
        normalized = _normalize_rollout_metadata(first_item)
        summary["normalized_first_item_keys"] = sorted(
            str(key) for key in normalized.keys()
        )

    reward_mode_counts: Dict[str, int] = {}
    reward_value_counts: Dict[str, int] = {}
    reward_delta_counts: Dict[str, int] = {}
    reward_y_orig_counts: Dict[str, int] = {}
    reward_y_rew_counts: Dict[str, int] = {}
    parse_failure_counts: Dict[str, int] = {}
    fallback_flag_counts: Dict[str, int] = {}

    for item in items:
        normalized = _normalize_rollout_metadata(item)
        if not normalized:
            continue

        reward_mode = str(normalized.get("reward_mode", "")).strip()
        if reward_mode:
            reward_mode_counts[reward_mode] = reward_mode_counts.get(reward_mode, 0) + 1

        scalar_reward = _coerce_scalar_reward(
            normalized.get("reward", normalized.get("reward_final_reward"))
        )
        if scalar_reward is not None:
            reward_key = str(scalar_reward)
            reward_value_counts[reward_key] = reward_value_counts.get(reward_key, 0) + 1

        reward_delta = _coerce_scalar_reward(normalized.get("reward_delta"))
        if reward_delta is not None:
            delta_key = str(reward_delta)
            reward_delta_counts[delta_key] = reward_delta_counts.get(delta_key, 0) + 1

        y_orig = _coerce_scalar_reward(normalized.get("reward_y_orig"))
        if y_orig is not None:
            y_orig_key = str(int(y_orig))
            reward_y_orig_counts[y_orig_key] = (
                reward_y_orig_counts.get(y_orig_key, 0) + 1
            )

        y_rew = _coerce_scalar_reward(normalized.get("reward_y_rew"))
        if y_rew is not None:
            y_rew_key = str(int(y_rew))
            reward_y_rew_counts[y_rew_key] = reward_y_rew_counts.get(y_rew_key, 0) + 1

        parse_failure_flags = normalized.get("parse_failure_flags")
        if isinstance(parse_failure_flags, Mapping):
            for key, value in parse_failure_flags.items():
                if value:
                    parse_failure_counts[str(key)] = (
                        parse_failure_counts.get(str(key), 0) + 1
                    )

        fallback_flags = normalized.get("fallback_flags")
        if isinstance(fallback_flags, Mapping):
            for key, value in fallback_flags.items():
                if value:
                    fallback_flag_counts[str(key)] = (
                        fallback_flag_counts.get(str(key), 0) + 1
                    )

    summary["reward_mode_counts"] = reward_mode_counts
    summary["reward_value_counts"] = reward_value_counts
    summary["reward_delta_counts"] = reward_delta_counts
    summary["reward_y_orig_counts"] = reward_y_orig_counts
    summary["reward_y_rew_counts"] = reward_y_rew_counts
    summary["parse_failure_counts"] = parse_failure_counts
    summary["fallback_flag_counts"] = fallback_flag_counts
    return summary


def _compute_rollout_signal_metrics(
    generator_output: Any, uids: List[str]
) -> Dict[str, float]:
    """Derive scalar health metrics for rollout rewards and env metadata propagation."""
    metrics: Dict[str, float] = {}
    rewards = generator_output.get("rewards") or []
    trajectory_metadata = generator_output.get("trajectory_metadata") or []

    total_rows = max(len(uids), len(rewards), len(trajectory_metadata), 1)
    normalized_items = [
        _normalize_rollout_metadata(item)
        for item in trajectory_metadata
        if isinstance(item, Mapping)
    ]
    nonempty_metadata = [item for item in normalized_items if item]

    metrics["train_signal/trajectory_metadata_coverage"] = float(
        len(nonempty_metadata)
    ) / float(total_rows)

    scalar_rewards = []
    for reward in rewards:
        scalar_reward = _coerce_scalar_reward(reward)
        if scalar_reward is not None:
            scalar_rewards.append(float(scalar_reward))
    if scalar_rewards:
        metrics["train_signal/final_reward_mean"] = sum(scalar_rewards) / len(
            scalar_rewards
        )
        if len(scalar_rewards) == len(uids):
            grouped_rewards: Dict[str, List[float]] = {}
            for uid, reward in zip(uids, scalar_rewards):
                grouped_rewards.setdefault(str(uid), []).append(float(reward))

            if grouped_rewards:
                group_means: Dict[str, float] = {
                    uid: (sum(group_values) / len(group_values))
                    for uid, group_values in grouped_rewards.items()
                    if group_values
                }
                centered_rewards = [
                    float(reward) - group_means[str(uid)]
                    for uid, reward in zip(uids, scalar_rewards)
                    if str(uid) in group_means
                ]
                effective_group_flags = [
                    1.0
                    if any(value != group_values[0] for value in group_values[1:])
                    else 0.0
                    for group_values in grouped_rewards.values()
                    if group_values
                ]
                group_reward_stds = []
                for group_values in grouped_rewards.values():
                    if not group_values:
                        continue
                    group_mean = sum(group_values) / len(group_values)
                    variance = sum(
                        (value - group_mean) ** 2 for value in group_values
                    ) / len(group_values)
                    group_reward_stds.append(math.sqrt(variance))

                if centered_rewards:
                    metrics["train_signal/centered_reward_rms"] = math.sqrt(
                        sum(value * value for value in centered_rewards)
                        / len(centered_rewards)
                    )
                if effective_group_flags:
                    metrics["train_signal/effective_group_frac"] = sum(
                        effective_group_flags
                    ) / len(effective_group_flags)

    def _extract_metric_values(key: str) -> List[float]:
        values: List[float] = []
        for item in nonempty_metadata:
            value = _coerce_scalar_reward(item.get(key))
            if value is not None:
                values.append(float(value))
        return values

    reward_y_rew = _extract_metric_values("reward_y_rew")
    if reward_y_rew:
        metrics["train_signal/reward_y_rew_rate"] = sum(reward_y_rew) / len(
            reward_y_rew
        )

    reward_y_orig = _extract_metric_values("reward_y_orig")
    if reward_y_orig:
        metrics["train_signal/reward_y_orig_rate"] = sum(reward_y_orig) / len(
            reward_y_orig
        )

    reward_delta = _extract_metric_values("reward_delta")
    if reward_delta:
        metrics["train_signal/reward_delta_mean"] = sum(reward_delta) / len(
            reward_delta
        )

    reward_final = _extract_metric_values("reward_final_reward")
    if reward_final:
        metrics["train_signal/metadata_final_reward_mean"] = sum(reward_final) / len(
            reward_final
        )

    nli_applied = _extract_metric_values("nli_applied")
    if nli_applied:
        metrics["train_signal/nli_applied_frac"] = sum(nli_applied) / len(nli_applied)

    nli_request_failed = _extract_metric_values("nli_request_failed")
    if nli_request_failed:
        metrics["train_signal/nli_request_failed_frac"] = sum(nli_request_failed) / len(
            nli_request_failed
        )

    nli_sentence_min_score = _extract_metric_values("reward_nli_sentence_min_score")
    if nli_sentence_min_score:
        metrics["train_signal/nli_sentence_min_score_mean"] = sum(
            nli_sentence_min_score
        ) / len(nli_sentence_min_score)

    nli_sentence_level_enabled = _extract_metric_values(
        "reward_nli_sentence_level_enabled"
    )
    if nli_sentence_level_enabled:
        metrics["train_signal/nli_sentence_level_enabled_frac"] = sum(
            nli_sentence_level_enabled
        ) / len(nli_sentence_level_enabled)

    bleu_score = _extract_metric_values("reward_bleu_score")
    if bleu_score:
        metrics["train_signal/bleu_score_mean"] = sum(bleu_score) / len(bleu_score)

    bleu_bonus = _extract_metric_values("reward_bleu_bonus")
    if bleu_bonus:
        metrics["train_signal/bleu_bonus_mean"] = sum(bleu_bonus) / len(bleu_bonus)

    bleu_applied = _extract_metric_values("bleu_applied")
    if bleu_applied:
        metrics["train_signal/bleu_applied_frac"] = sum(bleu_applied) / len(
            bleu_applied
        )

    if nonempty_metadata:
        parse_failed = 0.0
        fallback_used = 0.0
        for item in nonempty_metadata:
            parse_flags = item.get("parse_failure_flags")
            if isinstance(parse_flags, Mapping) and any(
                bool(value) for value in parse_flags.values()
            ):
                parse_failed += 1.0
            fallback_flags = item.get("fallback_flags")
            if isinstance(fallback_flags, Mapping) and any(
                bool(value) for value in fallback_flags.values()
            ):
                fallback_used += 1.0
        metrics["train_signal/parse_failure_frac"] = parse_failed / len(
            nonempty_metadata
        )
        metrics["train_signal/fallback_frac"] = fallback_used / len(nonempty_metadata)

    return metrics


def _add_rewrite_eval_metric_aliases(metrics: Dict[str, Any]) -> Dict[str, float]:
    """Expose raw chooser and NLI-gate eval metrics under direct names."""
    aliases: Dict[str, float] = {}
    suffix_aliases = {
        "/avg_base_reward": "/base_score",
        "/avg_final_reward": "/final_score",
        "/nli_sentence_min_score": "/nli_sentence_min_score",
        "/nli_pass_rate": "/nli_pass_rate",
        "/nli_kill_rate": "/nli_kill_rate",
    }
    for key, value in metrics.items():
        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            continue
        for suffix, alias_suffix in suffix_aliases.items():
            if key.endswith(suffix):
                aliases[f"{key[: -len(suffix)]}{alias_suffix}"] = numeric_value
                break
    return aliases


def _rollout_step_shard_path(base_path: str, global_step: int) -> Path:
    """Derive a per-step rollout shard path from the configured base JSONL path."""
    target = Path(base_path)
    suffix = "".join(target.suffixes) or ".jsonl"
    stem = target.stem or "rollouts"
    return target.parent / f"{stem}_step_{int(global_step):06d}{suffix}"


class RewritePPOTrainer(RayPPOTrainer):
    """Trainer that keeps only the latest step checkpoint plus a best-eval snapshot."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        checkpoint_settings = self._resolve_checkpoint_settings()
        settings = resolve_best_eval_settings(checkpoint_settings)
        self.best_eval_saving_enabled = bool(settings["enabled"])
        self.best_eval_metric_name = str(settings["metric_name"])
        self.best_eval_mode = str(settings["mode"])
        self.latest_eval_global_step: Optional[int] = None
        self.latest_eval_metrics: Dict[str, float] = {}
        self.best_eval_metadata: Dict[str, Any] = {}
        self.best_eval_metric_value: Optional[float] = None
        self.early_stopping_enabled = False
        self.early_stopping_metric_name = self.best_eval_metric_name
        self.early_stopping_mode = self.best_eval_mode
        self.early_stopping_patience = 0
        self.early_stopping_num_bad_evals = 0
        self.early_stopping_best_metric_value: Optional[float] = None
        self.early_stopping_best_global_step: Optional[int] = None
        self.stop_training_early = False
        self.early_stop_reason: Optional[str] = None

        existing_metadata = load_best_eval_metadata(self.cfg.trainer.ckpt_path)
        if existing_metadata:
            existing_metric_name = str(existing_metadata.get("metric_name", "")).strip()
            existing_metric_mode = str(existing_metadata.get("mode", "")).strip()
            if (
                existing_metric_name == self.best_eval_metric_name
                and existing_metric_mode == self.best_eval_mode
            ):
                self.best_eval_metadata = dict(existing_metadata)
                self.best_eval_metric_value = coerce_metric_value(
                    existing_metadata.get("metric_value")
                )
        self._initialize_early_stopping_state(existing_metadata)

    def _resolve_checkpoint_settings(self) -> Optional[Dict[str, Any]]:
        settings = getattr(self.cfg, "rewrite_checkpointing", None)
        if settings is None:
            return None
        if isinstance(settings, DictConfig):
            container = OmegaConf.to_container(settings, resolve=True)
            if isinstance(container, dict):
                return dict(container)
            return None
        if isinstance(settings, dict):
            return dict(settings)
        if is_dataclass(settings):
            return asdict(settings)
        return None

    def _resolve_early_stopping_settings(self) -> Optional[Dict[str, Any]]:
        settings = getattr(self.cfg, "rewrite_early_stopping", None)
        if settings is None:
            return None
        if isinstance(settings, DictConfig):
            container = OmegaConf.to_container(settings, resolve=True)
            if isinstance(container, dict):
                return dict(container)
            return None
        if isinstance(settings, dict):
            return dict(settings)
        if is_dataclass(settings):
            return asdict(settings)
        return None

    def _initialize_early_stopping_state(
        self, existing_metadata: Optional[Dict[str, Any]]
    ) -> None:
        settings = resolve_early_stopping_settings(
            self._resolve_early_stopping_settings(),
            default_metric_name=self.best_eval_metric_name,
            default_mode=self.best_eval_mode,
        )
        self.early_stopping_enabled = bool(settings["enabled"])
        self.early_stopping_metric_name = str(settings["metric_name"])
        self.early_stopping_mode = str(settings["mode"])
        self.early_stopping_patience = int(settings["patience"])

        if not existing_metadata:
            return

        existing_metric_name = str(existing_metadata.get("metric_name", "")).strip()
        existing_metric_mode = str(existing_metadata.get("mode", "")).strip()
        if (
            existing_metric_name == self.early_stopping_metric_name
            and existing_metric_mode == self.early_stopping_mode
        ):
            self.early_stopping_best_metric_value = coerce_metric_value(
                existing_metadata.get("metric_value")
            )
            global_step = existing_metadata.get("global_step")
            try:
                self.early_stopping_best_global_step = int(global_step)
            except (TypeError, ValueError):
                self.early_stopping_best_global_step = None

    def _log_train_trajectories_if_supported(self, generator_output, uids) -> None:
        """Call the pinned SkyRL trajectory logger when the base trainer exposes it."""
        maybe_logger = getattr(super(), "log_train_trajectories", None)
        if callable(maybe_logger):
            maybe_logger(generator_output, uids)
        rows = self._build_rollout_rows(generator_output, uids)
        if not self._log_rollout_rows_to_tracker(rows):
            self._write_rollout_step_shard(rows)

    def _build_rollout_rows(
        self, generator_output: Any, uids: List[str]
    ) -> List[Dict[str, Any]]:
        """Build compact per-trajectory rows for local shards and optional W&B tables."""
        trajectory_metadata = generator_output.get("trajectory_metadata") or []
        rewards = generator_output.get("rewards") or []
        rows: List[Dict[str, Any]] = []

        for index, uid in enumerate(uids):
            payload: Dict[str, Any] = {
                "global_step": int(self.global_step),
                "uid": str(uid),
            }

            if index < len(rewards):
                scalar_reward = _coerce_scalar_reward(rewards[index])
                if scalar_reward is not None:
                    payload["reward"] = scalar_reward

            metadata = (
                trajectory_metadata[index] if index < len(trajectory_metadata) else None
            )
            if isinstance(metadata, Mapping):
                payload.update(_json_safe(_normalize_rollout_metadata(metadata)))
            elif metadata is not None:
                payload["trajectory_metadata"] = _json_safe(metadata)

            rows.append(payload)

        return rows

    def _write_rollout_step_shard(self, rows: List[Dict[str, Any]]) -> None:
        """Persist compact rollout records into a step-specific JSONL shard."""
        rollout_jsonl = os.environ.get("REWRITE_ROLLOUT_JSONL", "").strip()
        if not rollout_jsonl or not rows:
            return

        shard_path = _rollout_step_shard_path(rollout_jsonl, self.global_step)
        shard_path.parent.mkdir(parents=True, exist_ok=True)

        with open(shard_path, "a", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=True, sort_keys=True) + "\n")

    def _log_rollout_rows_to_tracker(self, rows: List[Dict[str, Any]]) -> bool:
        """Log compact rollout records to the active tracker when supported."""
        maybe_logger = getattr(self.tracker, "log_rewrite_trajectories", None)
        if callable(maybe_logger):
            maybe_logger(
                [_compact_rollout_row_for_tracker(row) for row in rows],
                step=int(self.global_step),
            )
            return True
        return False

    def postprocess_generator_output(
        self,
        generator_output: GeneratorOutput,
        uids: List[str],
        metrics_generator_output: Optional[GeneratorOutput] = None,
        metrics_uids: Optional[List[str]] = None,
    ) -> Tuple[GeneratorOutput, List[str]]:
        """Record rewrite diagnostics, then delegate PPO reward processing upstream."""
        metrics_output = metrics_generator_output or generator_output
        metrics_output_uids = metrics_uids or uids
        trajectory_metadata = metrics_output.get("trajectory_metadata") or []
        if _should_debug_trajectory_metadata():
            logger.info(
                "trajectory_metadata_debug: {}",
                _summarize_trajectory_metadata(trajectory_metadata),
            )
        self.all_metrics.update(
            _compute_rollout_signal_metrics(metrics_output, metrics_output_uids)
        )
        self._log_train_trajectories_if_supported(generator_output, uids)
        return super().postprocess_generator_output(
            generator_output,
            uids,
            metrics_generator_output=metrics_generator_output,
            metrics_uids=metrics_uids,
        )

    async def eval(self, vllm_metrics_scraper=None) -> Dict[str, float]:
        metrics = await super().eval(vllm_metrics_scraper=vllm_metrics_scraper)
        metrics.update(_add_rewrite_eval_metric_aliases(metrics))
        self.latest_eval_global_step = self.global_step
        metrics.update(self._update_early_stopping_state(metrics))
        self.latest_eval_metrics = dict(metrics)

        if self.stop_training_early:
            current_limit = self.cfg.trainer.max_training_steps
            if current_limit is None or self.global_step < current_limit:
                self.cfg.trainer.max_training_steps = self.global_step

        best_metric_value = coerce_metric_value(metrics.get(self.best_eval_metric_name))
        if (
            self.global_step > 0
            and self.best_eval_saving_enabled
            and best_metric_value is not None
            and is_metric_improved(
                best_metric_value,
                self.best_eval_metric_value,
                self.best_eval_mode,
            )
        ):
            self.save_checkpoints()
        return metrics

    def _update_early_stopping_state(self, metrics: Dict[str, Any]) -> Dict[str, float]:
        if not self.early_stopping_enabled:
            return {}

        metric_value = coerce_metric_value(metrics.get(self.early_stopping_metric_name))
        improved = False
        if metric_value is None:
            logger.warning(
                "Skipping early stopping update because metric '{}' is missing or invalid at global_step {}",
                self.early_stopping_metric_name,
                self.global_step,
            )
        else:
            next_state = update_early_stopping_state(
                metric_value,
                self.early_stopping_best_metric_value,
                self.early_stopping_mode,
                self.early_stopping_num_bad_evals,
                self.early_stopping_patience,
            )
            improved = bool(next_state["improved"])
            self.early_stopping_best_metric_value = next_state["best_metric_value"]
            self.early_stopping_num_bad_evals = int(next_state["num_bad_evals"])
            if improved:
                self.early_stopping_best_global_step = self.global_step
                self.stop_training_early = False
                self.early_stop_reason = None
            else:
                if bool(next_state["triggered"]):
                    self.stop_training_early = True
                    self.early_stop_reason = (
                        f"Metric '{self.early_stopping_metric_name}' did not improve for "
                        f"{self.early_stopping_num_bad_evals} consecutive evals "
                        f"(patience={self.early_stopping_patience})."
                    )
                    logger.info("Early stopping triggered: {}", self.early_stop_reason)

        state_metrics = {
            "early_stopping/enabled": 1.0,
            "early_stopping/patience": float(self.early_stopping_patience),
            "early_stopping/consecutive_bad_evals": float(
                self.early_stopping_num_bad_evals
            ),
            "early_stopping/triggered": 1.0 if self.stop_training_early else 0.0,
        }
        if metric_value is not None:
            state_metrics["early_stopping/metric_value"] = float(metric_value)
            state_metrics["early_stopping/improved"] = 1.0 if improved else 0.0
        if self.early_stopping_best_metric_value is not None:
            state_metrics["early_stopping/best_metric_value"] = float(
                self.early_stopping_best_metric_value
            )
        if self.early_stopping_best_global_step is not None:
            state_metrics["early_stopping/best_global_step"] = float(
                self.early_stopping_best_global_step
            )
        return state_metrics

    def save_checkpoints(self) -> str:
        """Use the pinned trainer's checkpoint format and preserve its return value."""
        checkpoint_path = super().save_checkpoints()
        self._after_checkpoint_saved(checkpoint_path)
        return checkpoint_path

    def _after_checkpoint_saved(self, checkpoint_path: str) -> None:
        """Hook for sidecars; the base rewrite trainer only updates best-eval."""
        del checkpoint_path
        self._maybe_save_best_eval_checkpoint()

    def _maybe_save_best_eval_checkpoint(self) -> None:
        if not self.best_eval_saving_enabled:
            return
        if self.latest_eval_global_step != self.global_step:
            return

        metric_value = coerce_metric_value(
            self.latest_eval_metrics.get(self.best_eval_metric_name)
        )
        if metric_value is None:
            logger.warning(
                "Skipping best-eval checkpoint update because metric '{}' is missing or invalid at global_step {}",
                self.best_eval_metric_name,
                self.global_step,
            )
            return

        if not is_metric_improved(
            metric_value,
            self.best_eval_metric_value,
            self.best_eval_mode,
        ):
            return

        current_checkpoint_dir = (
            Path(self.cfg.trainer.ckpt_path) / f"global_step_{self.global_step}"
        )
        metadata = {
            "global_step": self.global_step,
            "metric_name": self.best_eval_metric_name,
            "metric_value": metric_value,
            "mode": self.best_eval_mode,
            "source_checkpoint_dir": str(current_checkpoint_dir),
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "latest_eval_metrics": dict(self.latest_eval_metrics),
        }
        replace_best_eval_checkpoint(
            current_checkpoint_dir=current_checkpoint_dir,
            ckpt_root=self.cfg.trainer.ckpt_path,
            metadata=metadata,
        )
        self.best_eval_metadata = metadata
        self.best_eval_metric_value = metric_value
        logger.info(
            "Updated best-eval checkpoint at '{}' using metric {}={} (mode={})",
            Path(self.cfg.trainer.ckpt_path) / "best_eval",
            self.best_eval_metric_name,
            metric_value,
            self.best_eval_mode,
        )
