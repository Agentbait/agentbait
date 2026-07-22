"""Rewrite-specific checkpoint retention helpers."""

from __future__ import annotations

import json
import math
import os
import shutil
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

BEST_EVAL_DIRNAME = "best_eval"
BEST_EVAL_METADATA_FILENAME = "best_eval_metadata.json"
DEFAULT_BEST_EVAL_METRIC = "eval/all/avg_score"
DEFAULT_BEST_EVAL_MODE = "max"
DEFAULT_EARLY_STOP_PATIENCE = 3


def coerce_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off", ""}:
        return False
    return default


def coerce_non_negative_int(value: Any, default: int = 0) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return max(parsed, 0)


def normalize_metric_mode(mode: str) -> str:
    normalized = str(mode).strip().lower()
    if normalized not in {"max", "min"}:
        raise ValueError(f"unsupported metric mode: {mode}")
    return normalized


def coerce_metric_value(value: Any) -> Optional[float]:
    try:
        metric_value = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(metric_value):
        return None
    return metric_value


def is_metric_improved(
    candidate: Optional[float], current_best: Optional[float], mode: str
) -> bool:
    if candidate is None:
        return False
    normalized_mode = normalize_metric_mode(mode)
    if current_best is None:
        return True
    if normalized_mode == "max":
        return candidate > current_best
    return candidate < current_best


def resolve_best_eval_settings(
    settings: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    settings = dict(settings or {})
    metric_name = str(
        settings.get(
            "metric_name",
            os.environ.get("REWRITE_BEST_EVAL_METRIC", DEFAULT_BEST_EVAL_METRIC),
        )
    ).strip()
    if not metric_name:
        metric_name = DEFAULT_BEST_EVAL_METRIC
    mode = normalize_metric_mode(
        settings.get(
            "mode",
            os.environ.get("REWRITE_BEST_EVAL_MODE", DEFAULT_BEST_EVAL_MODE),
        )
    )
    enabled = coerce_bool(
        settings.get(
            "enabled",
            os.environ.get("REWRITE_SAVE_BEST_EVAL", "true"),
        ),
        default=True,
    )
    return {
        "enabled": enabled,
        "metric_name": metric_name,
        "mode": mode,
    }


def resolve_early_stopping_settings(
    settings: Optional[Mapping[str, Any]] = None,
    *,
    default_metric_name: str = DEFAULT_BEST_EVAL_METRIC,
    default_mode: str = DEFAULT_BEST_EVAL_MODE,
) -> Dict[str, Any]:
    settings = dict(settings or {})
    metric_name = str(
        settings.get(
            "metric_name",
            os.environ.get("REWRITE_EARLY_STOP_METRIC", default_metric_name),
        )
    ).strip()
    if not metric_name:
        metric_name = default_metric_name
    mode = normalize_metric_mode(
        settings.get(
            "mode",
            os.environ.get("REWRITE_EARLY_STOP_MODE", default_mode),
        )
    )
    enabled = coerce_bool(
        settings.get(
            "enabled",
            os.environ.get("REWRITE_EARLY_STOP_ENABLED", "false"),
        ),
        default=False,
    )
    patience = coerce_non_negative_int(
        settings.get(
            "patience",
            os.environ.get("REWRITE_EARLY_STOP_PATIENCE", DEFAULT_EARLY_STOP_PATIENCE),
        ),
        default=DEFAULT_EARLY_STOP_PATIENCE,
    )
    return {
        "enabled": enabled,
        "metric_name": metric_name,
        "mode": mode,
        "patience": patience,
    }


def update_early_stopping_state(
    candidate: float,
    current_best: Optional[float],
    mode: str,
    num_bad_evals: int,
    patience: int,
) -> Dict[str, Any]:
    improved = is_metric_improved(candidate, current_best, mode)
    if improved:
        return {
            "improved": True,
            "best_metric_value": candidate,
            "num_bad_evals": 0,
            "triggered": False,
        }

    next_num_bad_evals = max(int(num_bad_evals), 0) + 1
    return {
        "improved": False,
        "best_metric_value": current_best,
        "num_bad_evals": next_num_bad_evals,
        "triggered": next_num_bad_evals >= max(int(patience), 0),
    }


def best_eval_dir(ckpt_root: str | Path) -> Path:
    return Path(ckpt_root) / BEST_EVAL_DIRNAME


def best_eval_metadata_path(ckpt_root: str | Path) -> Path:
    return Path(ckpt_root) / BEST_EVAL_METADATA_FILENAME


def load_best_eval_metadata(ckpt_root: str | Path) -> Optional[Dict[str, Any]]:
    metadata_path = best_eval_metadata_path(ckpt_root)
    if not metadata_path.exists():
        return None
    try:
        with open(metadata_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    return payload


def replace_best_eval_checkpoint(
    current_checkpoint_dir: str | Path,
    ckpt_root: str | Path,
    metadata: Dict[str, Any],
) -> None:
    source_dir = Path(current_checkpoint_dir)
    if not source_dir.exists():
        raise FileNotFoundError(f"checkpoint directory does not exist: {source_dir}")

    target_dir = best_eval_dir(ckpt_root)
    target_tmp_dir = Path(f"{target_dir}.tmp")
    metadata_path = best_eval_metadata_path(ckpt_root)
    metadata_tmp_path = Path(f"{metadata_path}.tmp")

    if target_tmp_dir.exists():
        shutil.rmtree(target_tmp_dir)
    shutil.copytree(source_dir, target_tmp_dir)

    with open(metadata_tmp_path, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=True, indent=2)

    if target_dir.exists():
        shutil.rmtree(target_dir)
    os.replace(target_tmp_dir, target_dir)
    os.replace(metadata_tmp_path, metadata_path)
