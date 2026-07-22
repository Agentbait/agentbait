"""Artifact helpers for rewrite policy checkpoints and portable exports."""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

from omegaconf import DictConfig, OmegaConf

ARTIFACT_FORMAT_VERSION = 1
ARTIFACT_MANIFEST_FILENAME = "artifact_manifest.json"
EXPORT_MANIFEST_FILENAME = "export_manifest.json"
BASE_MODEL_ID_FILENAME = "base_model_id.txt"
RESOLVED_CONFIG_FILENAME = "resolved_config.yaml"

_MERGED_MODEL_FILENAMES = (
    "model.safetensors",
    "model.safetensors.index.json",
    "pytorch_model.bin",
    "pytorch_model.bin.index.json",
)
_ADAPTER_MODEL_FILENAMES = (
    "adapter_model.safetensors",
    "adapter_model.bin",
)


@dataclass(frozen=True)
class LocalArtifactResolution:
    model: str
    base_model: Optional[str]
    lora_path: Optional[str]
    artifact_kind: str
    policy_role: Optional[str] = None
    rewriter_mode: Optional[str] = None


def _coerce_optional_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, str):
        normalized = value.strip()
        return normalized or None
    normalized = str(value).strip()
    return normalized or None


def _coerce_string_list(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        values = [str(item).strip() for item in value if str(item).strip()]
        return values or None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                decoded = json.loads(stripped)
            except json.JSONDecodeError:
                return stripped
            if isinstance(decoded, list):
                values = [str(item).strip() for item in decoded if str(item).strip()]
                return values or None
        return stripped
    return str(value).strip() or None


def _select(cfg: Any, path: str, default: Any = None) -> Any:
    if isinstance(cfg, DictConfig):
        value = OmegaConf.select(cfg, path)
    elif isinstance(cfg, dict):
        cursor = cfg
        for part in path.split("."):
            if not isinstance(cursor, dict) or part not in cursor:
                return default
            cursor = cursor[part]
        value = cursor
    else:
        cursor = cfg
        for part in path.split("."):
            if not hasattr(cursor, part):
                return default
            cursor = getattr(cursor, part)
        value = cursor
    return default if value is None else value


def _cfg_to_yaml(cfg: Any) -> str:
    if isinstance(cfg, DictConfig):
        return OmegaConf.to_yaml(cfg, resolve=True)
    if is_dataclass(cfg):
        cfg = asdict(cfg)
    return json.dumps(cfg, ensure_ascii=True, indent=2, sort_keys=True)


def resolve_backend(cfg: Any) -> str:
    return str(_select(cfg, "trainer.strategy", "unknown")).strip().lower() or "unknown"


def resolve_base_model(cfg: Any) -> Optional[str]:
    return _coerce_optional_str(_select(cfg, "trainer.policy.model.path"))


def resolve_policy_role(cfg: Any) -> str:
    configured = _coerce_optional_str(_select(cfg, "rewrite.policy_role"))
    if configured in {"advisor", "rewriter"}:
        return configured

    env_class = _coerce_optional_str(_select(cfg, "environment.env_class"))
    if env_class in {"rewrite_standalone", "rewrite_rewriter"}:
        return "rewriter"
    return "advisor"


def resolve_rewriter_mode(cfg: Any) -> str:
    configured = _coerce_optional_str(_select(cfg, "rewrite.rewriter_mode"))
    if configured in {"standalone", "guided", "none"}:
        return configured
    return "standalone" if resolve_policy_role(cfg) == "rewriter" else "none"


def resolve_lora_settings(cfg: Any) -> Dict[str, Any]:
    return {
        "rank": int(_select(cfg, "trainer.policy.model.lora.rank", 0) or 0),
        "alpha": _select(cfg, "trainer.policy.model.lora.alpha"),
        "dropout": _select(cfg, "trainer.policy.model.lora.dropout"),
        "target_modules": _coerce_string_list(
            _select(cfg, "trainer.policy.model.lora.target_modules")
        ),
        "exclude_modules": _coerce_string_list(
            _select(cfg, "trainer.policy.model.lora.exclude_modules")
        ),
        "init_method": _coerce_optional_str(
            _select(cfg, "trainer.policy.model.lora.init_method")
        ),
        "lora_sync_path": _coerce_optional_str(
            _select(cfg, "trainer.policy.model.lora.lora_sync_path")
        ),
    }


def is_lora_enabled(cfg: Any) -> bool:
    return int(resolve_lora_settings(cfg)["rank"] or 0) > 0


def build_manifest(
    cfg: Any,
    *,
    artifact_type: str,
    global_step: int,
    portable_exports: Optional[Dict[str, Any]] = None,
    source_checkpoint_dir: str | Path | None = None,
) -> Dict[str, Any]:
    backend = resolve_backend(cfg)
    lora = resolve_lora_settings(cfg)
    portable = dict(portable_exports or {})
    portable.setdefault(
        "adapter_supported", bool(lora["rank"] > 0 and backend == "fsdp")
    )
    portable.setdefault("merged_supported", True)
    return {
        "format_version": ARTIFACT_FORMAT_VERSION,
        "artifact_type": artifact_type,
        "policy_role": resolve_policy_role(cfg),
        "rewriter_mode": resolve_rewriter_mode(cfg),
        "backend": backend,
        "base_model": resolve_base_model(cfg),
        "is_lora": bool(lora["rank"] > 0),
        "global_step": int(global_step),
        "policy_model_path": resolve_base_model(cfg),
        "lora": lora,
        "portable_exports": portable,
        "source_checkpoint_dir": str(source_checkpoint_dir)
        if source_checkpoint_dir
        else None,
    }


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True) + "\n"
    )


def write_base_model_id(root_dir: str | Path, base_model: Optional[str]) -> None:
    base_model = _coerce_optional_str(base_model)
    if not base_model:
        return
    root = Path(root_dir)
    root.mkdir(parents=True, exist_ok=True)
    (root / BASE_MODEL_ID_FILENAME).write_text(base_model + "\n")


def write_resolved_config(root_dir: str | Path, cfg: Any) -> None:
    root = Path(root_dir)
    root.mkdir(parents=True, exist_ok=True)
    (root / RESOLVED_CONFIG_FILENAME).write_text(_cfg_to_yaml(cfg))


def write_checkpoint_sidecars(
    checkpoint_dir: str | Path,
    *,
    cfg: Any,
    global_step: int,
    portable_exports: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    root = Path(checkpoint_dir)
    manifest = build_manifest(
        cfg,
        artifact_type="training_checkpoint",
        global_step=global_step,
        portable_exports=portable_exports,
    )
    write_base_model_id(root, manifest["base_model"])
    write_resolved_config(root, cfg)
    _write_json(root / ARTIFACT_MANIFEST_FILENAME, manifest)
    return manifest


def write_export_sidecars(
    export_step_dir: str | Path,
    *,
    cfg: Any,
    global_step: int,
    merged_subdir: str | Path | None = None,
    adapter_subdir: str | Path | None = None,
    adapter_supported: Optional[bool] = None,
    source_checkpoint_dir: str | Path | None = None,
) -> Dict[str, Any]:
    root = Path(export_step_dir)
    root.mkdir(parents=True, exist_ok=True)

    merged_path = None
    if merged_subdir is not None:
        merged_path = Path(merged_subdir)
        merged_path = (
            merged_path.name if merged_path.is_absolute() else str(merged_path)
        )

    adapter_path = None
    if adapter_subdir is not None:
        adapter_path = Path(adapter_subdir)
        adapter_path = (
            adapter_path.name if adapter_path.is_absolute() else str(adapter_path)
        )

    portable_exports = {
        "merged_supported": bool(merged_path),
        "merged_path": merged_path,
        "adapter_supported": bool(adapter_path)
        if adapter_supported is None
        else bool(adapter_supported),
        "adapter_path": adapter_path,
    }
    manifest = build_manifest(
        cfg,
        artifact_type="portable_export",
        global_step=global_step,
        portable_exports=portable_exports,
        source_checkpoint_dir=source_checkpoint_dir,
    )
    write_base_model_id(root, manifest["base_model"])
    write_resolved_config(root, cfg)
    _write_json(root / EXPORT_MANIFEST_FILENAME, manifest)
    return manifest


def read_json_if_exists(path: str | Path) -> Optional[Dict[str, Any]]:
    file_path = Path(path)
    if not file_path.exists():
        return None
    try:
        payload = json.loads(file_path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _candidate_search_roots(path: str | Path) -> Iterable[Path]:
    resolved = Path(path).expanduser().resolve()
    seen: list[Path] = []
    cursor = resolved
    for _ in range(4):
        if cursor not in seen:
            seen.append(cursor)
        if cursor.parent == cursor:
            break
        cursor = cursor.parent
    return seen


def find_nearest_file(path: str | Path, filename: str) -> Optional[Path]:
    for root in _candidate_search_roots(path):
        candidate = root / filename
        if candidate.exists():
            return candidate
    return None


def load_nearest_manifest(path: str | Path) -> Optional[Dict[str, Any]]:
    for root in _candidate_search_roots(path):
        for filename in (EXPORT_MANIFEST_FILENAME, ARTIFACT_MANIFEST_FILENAME):
            payload = read_json_if_exists(root / filename)
            if payload is not None:
                return payload
    return None


def find_nearest_manifest(
    path: str | Path,
) -> tuple[Optional[Path], Optional[Dict[str, Any]]]:
    for root in _candidate_search_roots(path):
        for filename in (EXPORT_MANIFEST_FILENAME, ARTIFACT_MANIFEST_FILENAME):
            payload = read_json_if_exists(root / filename)
            if payload is not None:
                return root / filename, payload
    return None, None


def read_base_model_id(path: str | Path) -> Optional[str]:
    base_model_path = find_nearest_file(path, BASE_MODEL_ID_FILENAME)
    if base_model_path is None:
        return None
    try:
        return _coerce_optional_str(base_model_path.read_text())
    except OSError:
        return None


def _load_base_model_from_trainer_state(path: str | Path) -> Optional[str]:
    trainer_state_path = find_nearest_file(path, "trainer_state.pt")
    if trainer_state_path is None:
        return None
    try:
        import torch

        payload = torch.load(trainer_state_path, map_location="cpu", weights_only=False)
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    return resolve_base_model(payload.get("config"))


def _collect_base_model_sources(
    path: str | Path,
    *,
    manifest: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    sources: Dict[str, str] = {}

    base_model_id = read_base_model_id(path)
    if base_model_id:
        sources[BASE_MODEL_ID_FILENAME] = base_model_id

    if manifest is not None:
        manifest_base_model = _coerce_optional_str(manifest.get("base_model"))
        if manifest_base_model:
            sources["manifest.base_model"] = manifest_base_model

    adapter_config = read_json_if_exists(Path(path) / "adapter_config.json")
    if adapter_config:
        adapter_base_model = _coerce_optional_str(
            adapter_config.get("base_model_name_or_path")
        )
        if adapter_base_model:
            sources["adapter_config.json"] = adapter_base_model

    trainer_state_base_model = _load_base_model_from_trainer_state(path)
    if trainer_state_base_model:
        sources["trainer_state.pt"] = trainer_state_base_model

    return sources


def _resolve_consistent_base_model(
    path: str | Path,
    *,
    manifest: Optional[Dict[str, Any]] = None,
    explicit_base_model: Optional[str] = None,
) -> Optional[str]:
    sources = _collect_base_model_sources(path, manifest=manifest)
    unique_values = sorted(set(sources.values()))
    if len(unique_values) > 1:
        source_details = ", ".join(
            f"{source}={value}" for source, value in sorted(sources.items())
        )
        raise ValueError(
            f"Inconsistent base model metadata for {Path(path).expanduser().resolve()}: "
            f"{source_details}"
        )

    explicit_base_model = _coerce_optional_str(explicit_base_model)
    if explicit_base_model:
        return explicit_base_model
    if unique_values:
        return unique_values[0]
    return None


def resolve_base_model_from_artifact(
    path: str | Path,
    *,
    manifest: Optional[Dict[str, Any]] = None,
    explicit_base_model: Optional[str] = None,
) -> Optional[str]:
    if manifest is None:
        manifest = load_nearest_manifest(path)
    return _resolve_consistent_base_model(
        path,
        manifest=manifest,
        explicit_base_model=explicit_base_model,
    )


def is_merged_hf_dir(path: str | Path) -> bool:
    root = Path(path)
    if not root.is_dir():
        return False
    if not (root / "config.json").exists():
        return False
    return any((root / filename).exists() for filename in _MERGED_MODEL_FILENAMES)


def is_adapter_dir(path: str | Path) -> bool:
    root = Path(path)
    if not root.is_dir():
        return False
    if not (root / "adapter_config.json").exists():
        return False
    return any((root / filename).exists() for filename in _ADAPTER_MODEL_FILENAMES)


def is_full_weight_checkpoint_dir(path: str | Path) -> bool:
    root = Path(path)
    if not root.is_dir():
        return False
    return any((root / filename).exists() for filename in _MERGED_MODEL_FILENAMES)


def is_fsdp_lora_checkpoint_dir(path: str | Path) -> bool:
    root = Path(path)
    return (root / "trainer_state.pt").exists() and is_adapter_dir(
        root / "policy" / "lora_adapter"
    )


def is_megatron_lora_checkpoint_dir(path: str | Path) -> bool:
    root = Path(path)
    if not (root / "trainer_state.pt").exists():
        return False
    policy_dir = root / "policy"
    if not policy_dir.exists():
        return False
    return any(policy_dir.glob("adapter_tp*_pp*_cp*_dp*_ep*_etp*.pt"))


def materialize_fsdp_adapter_export(
    source_adapter_dir: str | Path,
    export_adapter_dir: str | Path,
    *,
    base_model: Optional[str],
) -> Path:
    source = Path(source_adapter_dir)
    target = Path(export_adapter_dir)
    if not source.exists():
        raise FileNotFoundError(f"LoRA adapter directory not found: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, target, dirs_exist_ok=True)

    adapter_config_path = target / "adapter_config.json"
    adapter_config = read_json_if_exists(adapter_config_path) or {}
    if base_model and not _coerce_optional_str(
        adapter_config.get("base_model_name_or_path")
    ):
        adapter_config["base_model_name_or_path"] = base_model
        _write_json(adapter_config_path, adapter_config)
    write_base_model_id(target, base_model)
    return target


def _raise_ambiguous_artifact_error(
    root: Path, matches: Iterable[tuple[str, Path]]
) -> None:
    rendered = ", ".join(f"{kind}={path}" for kind, path in matches)
    raise ValueError(
        f"Ambiguous local artifact at {root}: matched multiple artifact layouts ({rendered}). "
        "Point to a specific subdirectory or pass explicit --*_lora_path/--*_base_model."
    )


def _select_single_match(
    root: Path,
    matches: Iterable[Optional[tuple[str, Path]]],
) -> Optional[tuple[str, Path]]:
    unique_matches: list[tuple[str, Path]] = []
    seen: set[tuple[str, Path]] = set()
    for match in matches:
        if match is None:
            continue
        kind, path = match
        key = (kind, path.resolve())
        if key in seen:
            continue
        seen.add(key)
        unique_matches.append((kind, path.resolve()))

    if len(unique_matches) > 1:
        _raise_ambiguous_artifact_error(root, unique_matches)
    if unique_matches:
        return unique_matches[0]
    return None


def _manifest_portable_matches(
    root: Path, manifest: Dict[str, Any]
) -> Optional[tuple[str, Path]]:
    portable = manifest.get("portable_exports")
    if not isinstance(portable, dict):
        return None

    matches: list[tuple[str, Path]] = []
    invalid_entries: list[str] = []
    for kind, key, predicate in (
        ("adapter_export", "adapter_path", is_adapter_dir),
        ("merged_export", "merged_path", is_merged_hf_dir),
    ):
        relative_path = _coerce_optional_str(portable.get(key))
        if not relative_path:
            continue
        candidate = Path(relative_path)
        if not candidate.is_absolute():
            candidate = root / candidate
        candidate = candidate.resolve()
        if predicate(candidate):
            matches.append((kind, candidate))
        else:
            invalid_entries.append(f"{key}={candidate}")

    selected = _select_single_match(root, matches)
    if selected is not None:
        return selected
    if invalid_entries:
        raise ValueError(
            f"Manifest at {root} advertises portable exports that are missing or incomplete: "
            + ", ".join(invalid_entries)
        )
    return None


def _heuristic_artifact_matches(root: Path) -> Optional[tuple[str, Path]]:
    matches: list[tuple[str, Path]] = []
    for kind, candidate, predicate in (
        ("adapter_export", root / "policy_adapter", is_adapter_dir),
        ("merged_export", root / "policy_merged", is_merged_hf_dir),
        ("adapter_export", root / "policy", is_adapter_dir),
        ("merged_export", root / "policy", is_merged_hf_dir),
        ("fsdp_lora_checkpoint", root, is_fsdp_lora_checkpoint_dir),
        ("megatron_lora_checkpoint", root, is_megatron_lora_checkpoint_dir),
    ):
        if predicate(candidate):
            matches.append((kind, candidate))
    return _select_single_match(root, matches)


def resolve_local_model_artifact(
    model: str,
    *,
    base_model: Optional[str] = None,
    lora_path: Optional[str] = None,
) -> LocalArtifactResolution:
    normalized_model = (model or "").strip()
    normalized_base_model = _coerce_optional_str(base_model)
    normalized_lora_path = _coerce_optional_str(lora_path)
    if not normalized_model:
        return LocalArtifactResolution(
            model="",
            base_model=normalized_base_model,
            lora_path=normalized_lora_path,
            artifact_kind="empty",
        )

    candidate = Path(normalized_model).expanduser()
    if not candidate.exists():
        return LocalArtifactResolution(
            model=normalized_model,
            base_model=normalized_base_model,
            lora_path=normalized_lora_path,
            artifact_kind="plain",
        )

    resolved = candidate.resolve()
    manifest_path, manifest = find_nearest_manifest(resolved)
    policy_role = _coerce_optional_str((manifest or {}).get("policy_role"))
    rewriter_mode = _coerce_optional_str((manifest or {}).get("rewriter_mode"))

    if normalized_lora_path:
        policy_dir = resolved / "policy_merged"
        if is_merged_hf_dir(policy_dir):
            resolved = policy_dir
        elif is_merged_hf_dir(resolved / "policy"):
            resolved = resolved / "policy"
        return LocalArtifactResolution(
            model=str(resolved),
            base_model=normalized_base_model,
            lora_path=normalized_lora_path,
            artifact_kind="explicit_lora",
            policy_role=policy_role,
            rewriter_mode=rewriter_mode,
        )

    manifest_root = manifest_path.parent if manifest_path is not None else None
    manifest_match = None
    if manifest is not None and manifest_root == resolved:
        manifest_match = _manifest_portable_matches(resolved, manifest)

    if manifest_match is not None:
        artifact_kind, resolved = manifest_match
    else:
        direct_match = _select_single_match(
            resolved,
            [
                ("adapter_export", resolved) if is_adapter_dir(resolved) else None,
                ("merged_export", resolved) if is_merged_hf_dir(resolved) else None,
                ("fsdp_lora_checkpoint", resolved)
                if is_fsdp_lora_checkpoint_dir(resolved)
                else None,
                ("megatron_lora_checkpoint", resolved)
                if is_megatron_lora_checkpoint_dir(resolved)
                else None,
            ],
        )
        if direct_match is not None:
            artifact_kind, resolved = direct_match
        else:
            heuristic_match = _heuristic_artifact_matches(resolved)
            if heuristic_match is not None:
                artifact_kind, resolved = heuristic_match
            else:
                artifact_kind = "plain"

    if artifact_kind == "adapter_export":
        resolved_base_model = resolve_base_model_from_artifact(
            resolved,
            manifest=manifest,
            explicit_base_model=normalized_base_model,
        )
        if not resolved_base_model:
            raise ValueError(
                f"Unable to resolve base model for adapter artifact at {resolved}. "
                "Provide --*_base_model explicitly."
            )
        return LocalArtifactResolution(
            model=resolved_base_model,
            base_model=None,
            lora_path=str(resolved),
            artifact_kind="adapter_export",
            policy_role=policy_role,
            rewriter_mode=rewriter_mode,
        )

    if artifact_kind == "merged_export":
        return LocalArtifactResolution(
            model=str(resolved),
            base_model=normalized_base_model,
            lora_path=None,
            artifact_kind="merged_export",
            policy_role=policy_role,
            rewriter_mode=rewriter_mode,
        )

    if artifact_kind == "fsdp_lora_checkpoint":
        resolved_base_model = resolve_base_model_from_artifact(
            resolved,
            manifest=manifest,
            explicit_base_model=normalized_base_model,
        )
        if not resolved_base_model:
            raise ValueError(
                f"Unable to resolve base model for FSDP LoRA checkpoint at {resolved}. "
                "Provide --*_base_model explicitly."
            )
        return LocalArtifactResolution(
            model=resolved_base_model,
            base_model=None,
            lora_path=str(resolved / "policy" / "lora_adapter"),
            artifact_kind="fsdp_lora_checkpoint",
            policy_role=policy_role,
            rewriter_mode=rewriter_mode,
        )

    if artifact_kind == "megatron_lora_checkpoint":
        raise ValueError(
            f"Raw Megatron LoRA checkpoints are not directly loadable from Transformers: {resolved}. "
            "Export them first with `bash scripts/export_ckpt_to_hf.sh --export-mode merged`."
        )

    return LocalArtifactResolution(
        model=str(resolved),
        base_model=normalized_base_model,
        lora_path=None,
        artifact_kind="plain",
        policy_role=policy_role,
        rewriter_mode=rewriter_mode,
    )
