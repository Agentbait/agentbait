"""Helpers for durable per-trajectory debug logging outside SkyRL metadata plumbing."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

_RUNTIME_IDENTITY_KEYS = (
    "uid",
    "instance_id",
    "trajectory_id",
    "global_step",
    "step",
    "prompt_index",
    "sample_index",
)


def _json_safe(value: Any) -> Any:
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


def resolve_env_trajectory_jsonl_path() -> Optional[Path]:
    """Return the local env-side trajectory log path when configured."""
    explicit = os.environ.get("REWRITE_ENV_TRAJECTORY_JSONL", "").strip()
    if explicit:
        return Path(explicit)

    rollout_path = os.environ.get("REWRITE_ROLLOUT_JSONL", "").strip()
    if not rollout_path:
        return None

    target = Path(rollout_path)
    suffix = "".join(target.suffixes) or ".jsonl"
    stem = target.stem or "rollouts"
    return target.parent / f"{stem}_env{suffix}"


def extract_runtime_identity(extras: Mapping[str, Any] | None) -> Dict[str, Any]:
    """Capture any rollout/runtime identifiers that may be injected upstream."""
    if not isinstance(extras, Mapping):
        return {}

    identity: Dict[str, Any] = {}
    for key in _RUNTIME_IDENTITY_KEYS:
        if key in extras:
            identity[key] = _json_safe(extras[key])
    return identity


def build_env_trajectory_row(
    *,
    trajectory_record: Mapping[str, Any],
    extras: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    """Build a durable env-side trajectory payload for local inspection."""
    row: Dict[str, Any] = {
        "logged_at_utc": datetime.now(timezone.utc).isoformat(),
        "pid": os.getpid(),
    }
    row.update(extract_runtime_identity(extras))
    if isinstance(metadata, Mapping):
        row.update({str(key): _json_safe(value) for key, value in metadata.items()})
    row.update(
        {str(key): _json_safe(value) for key, value in trajectory_record.items()}
    )
    return row


def append_env_trajectory_row(
    *,
    trajectory_record: Mapping[str, Any],
    extras: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> Optional[Path]:
    """Append one env-side trajectory row to the configured JSONL log."""
    path = resolve_env_trajectory_jsonl_path()
    if path is None:
        return None

    row = build_env_trajectory_row(
        trajectory_record=trajectory_record,
        extras=extras,
        metadata=metadata,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=True, sort_keys=True) + "\n")
    return path
