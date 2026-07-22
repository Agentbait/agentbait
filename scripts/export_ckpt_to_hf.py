#!/usr/bin/env python3
"""Export an FSDP policy checkpoint to HuggingFace safetensors format.

Run this implementation through the pinned-runtime wrapper:
    bash scripts/export_ckpt_to_hf.sh \
      --checkpoint-dir /path/to/ckpts/run/global_step_100 \
      --export-root /path/to/exports/run
"""

from __future__ import annotations

import argparse
import copy
import os
import re
import sys
from pathlib import Path
from typing import Any, Optional, Tuple

from omegaconf import DictConfig, OmegaConf

GLOBAL_STEP_RE = re.compile(r"^global_step_(\d+)$")
MODEL_SHARD_RE = re.compile(r"^model_world_size_(\d+)_rank_(\d+)\.pt$")
SKYRL_PINNED_COMMIT = "4033b9703b06c58067f2ea1d3d2b0ca73c4d227d"


def _require_verified_skyrl_runtime() -> None:
    verified_commit = os.environ.get("ADVISOR_SKYRL_RUNTIME_VERIFIED", "")
    if verified_commit != SKYRL_PINNED_COMMIT:
        raise RuntimeError(
            "Checkpoint export requires the verified release-pinned SkyRL runtime. "
            "Run `bash scripts/export_ckpt_to_hf.sh ...`; do not invoke the "
            "Python implementation directly."
        )


def _ensure_local_import_paths() -> None:
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent
    skyrl_root = Path(os.environ.get("SKYRL_ROOT", repo_root / "SkyRL"))

    extra_paths = [repo_root, skyrl_root]
    for path in extra_paths:
        path_str = str(path)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)

    current_pythonpath = os.environ.get("PYTHONPATH", "")
    pythonpath_entries = [str(path) for path in extra_paths]
    if current_pythonpath:
        pythonpath_entries.append(current_pythonpath)
    os.environ["PYTHONPATH"] = os.pathsep.join(pythonpath_entries)


_ensure_local_import_paths()

from advisor_models.rewrite.artifacts import (  # noqa: E402
    materialize_fsdp_adapter_export,
    write_checkpoint_sidecars,
    write_export_sidecars,
)


def _compat_helpers():
    from advisor_models.skyrl_compat import (
        get_export_runtime_helpers,
        get_policy_worker_cls,
        get_ppo_ray_actor_group_cls,
    )

    return (
        get_export_runtime_helpers,
        get_policy_worker_cls,
        get_ppo_ray_actor_group_cls,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export a saved FSDP checkpoint to HuggingFace safetensors format.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        required=True,
        type=Path,
        help="Path to a checkpoint directory like ckpt_path/global_step_N",
    )
    parser.add_argument(
        "--export-root",
        required=True,
        type=Path,
        help="Root export directory. Output will be {export_root}/global_step_N/{policy_merged,policy_adapter}",
    )
    parser.add_argument(
        "--model-path",
        default=None,
        help="Optional override for trainer.policy.model.path if trainer_state.pt is missing it",
    )
    parser.add_argument(
        "--save-tokenizer",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether to export tokenizer files alongside the model",
    )
    parser.add_argument(
        "--export-mode",
        choices=["merged", "adapter", "both"],
        default="both",
        help="Export merged/full weights, adapter-only weights, or both portable artifacts.",
    )
    return parser.parse_args(argv)


def _clone_cfg(raw_cfg: Any) -> DictConfig:
    if isinstance(raw_cfg, DictConfig):
        return OmegaConf.create(OmegaConf.to_container(raw_cfg, resolve=False))
    if isinstance(raw_cfg, dict):
        return OmegaConf.create(copy.deepcopy(raw_cfg))
    raise TypeError(f"Unsupported checkpoint config type: {type(raw_cfg)!r}")


def load_trainer_state(checkpoint_dir: Path) -> Tuple[DictConfig, int]:
    import torch

    trainer_state_path = checkpoint_dir / "trainer_state.pt"
    if not trainer_state_path.exists():
        raise FileNotFoundError(f"Trainer state file not found: {trainer_state_path}")

    trainer_state = torch.load(
        trainer_state_path, map_location="cpu", weights_only=False
    )
    if not isinstance(trainer_state, dict):
        raise ValueError(f"Trainer state must be a dict, got {type(trainer_state)!r}")

    if "config" not in trainer_state:
        raise ValueError(f"Trainer state missing 'config': {trainer_state_path}")
    if "global_step" not in trainer_state:
        raise ValueError(f"Trainer state missing 'global_step': {trainer_state_path}")

    cfg = _clone_cfg(trainer_state["config"])
    global_step = int(trainer_state["global_step"])
    return cfg, global_step


def resolve_model_path(cfg: DictConfig, model_path_override: str | None) -> str:
    if model_path_override:
        return str(model_path_override)

    model_path = OmegaConf.select(cfg, "trainer.policy.model.path")
    if isinstance(model_path, str) and model_path.strip():
        return model_path.strip()

    raise ValueError(
        "Unable to resolve trainer.policy.model.path from trainer_state.pt. "
        "Pass --model-path explicitly."
    )


def _parse_step_from_checkpoint_dir(checkpoint_dir: Path) -> int | None:
    match = GLOBAL_STEP_RE.match(checkpoint_dir.name)
    if not match:
        return None
    return int(match.group(1))


def resolve_checkpoint_step(checkpoint_dir: Path, trainer_state_step: int) -> int:
    parsed_step = _parse_step_from_checkpoint_dir(checkpoint_dir)
    if parsed_step is None:
        return trainer_state_step
    if parsed_step != trainer_state_step:
        raise ValueError(
            f"Checkpoint step mismatch: directory says global_step_{parsed_step}, "
            f"trainer_state.pt says global_step_{trainer_state_step}"
        )
    return parsed_step


def _policy_checkpoint_dir(checkpoint_dir: Path) -> Path:
    policy_dir = checkpoint_dir / "policy"
    if not policy_dir.exists():
        raise FileNotFoundError(f"Policy checkpoint directory not found: {policy_dir}")
    return policy_dir


def discover_policy_world_size(checkpoint_dir: Path, cfg: DictConfig) -> int:
    policy_dir = _policy_checkpoint_dir(checkpoint_dir)
    model_ranks_by_world_size: dict[int, set[int]] = {}

    for child in policy_dir.iterdir():
        match = MODEL_SHARD_RE.match(child.name)
        if not match:
            continue
        world_size = int(match.group(1))
        rank = int(match.group(2))
        model_ranks_by_world_size.setdefault(world_size, set()).add(rank)

    if model_ranks_by_world_size:
        if len(model_ranks_by_world_size) != 1:
            raise ValueError(
                f"Found inconsistent policy shard world sizes in {policy_dir}: "
                f"{sorted(model_ranks_by_world_size)}"
            )
        world_size, ranks = next(iter(model_ranks_by_world_size.items()))
        expected_ranks = set(range(world_size))
        if ranks != expected_ranks:
            missing = sorted(expected_ranks - ranks)
            extra = sorted(ranks - expected_ranks)
            raise ValueError(
                f"Incomplete policy checkpoint shards in {policy_dir}. "
                f"Missing ranks={missing} extra ranks={extra}"
            )
        return world_size

    num_nodes = _coerce_positive_int(
        OmegaConf.select(cfg, "trainer.placement.policy_num_nodes")
    )
    num_gpus_per_node = _coerce_positive_int(
        OmegaConf.select(cfg, "trainer.placement.policy_num_gpus_per_node")
    )
    if num_nodes and num_gpus_per_node:
        return num_nodes * num_gpus_per_node

    raise ValueError(
        f"Could not infer policy world size from {policy_dir}. "
        "Expected model_world_size_*_rank_*.pt shards or valid trainer.placement settings."
    )


def _coerce_positive_int(value: Any) -> int | None:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _get_visible_gpu_count() -> int:
    import torch

    return int(torch.cuda.device_count())


def validate_visible_gpu_count(expected_world_size: int) -> None:
    visible_gpu_count = _get_visible_gpu_count()
    if visible_gpu_count != expected_world_size:
        raise RuntimeError(
            f"Visible GPU count mismatch: checkpoint requires world_size={expected_world_size}, "
            f"but torch sees {visible_gpu_count} GPU(s). "
            "Set CUDA_VISIBLE_DEVICES to exactly the checkpoint shard count."
        )


def resolve_policy_layout(cfg: DictConfig, world_size: int) -> tuple[int, int]:
    num_nodes = _coerce_positive_int(
        OmegaConf.select(cfg, "trainer.placement.policy_num_nodes")
    )
    num_gpus_per_node = _coerce_positive_int(
        OmegaConf.select(cfg, "trainer.placement.policy_num_gpus_per_node")
    )

    if num_nodes and num_gpus_per_node and num_nodes * num_gpus_per_node == world_size:
        return num_nodes, num_gpus_per_node
    return 1, world_size


def build_export_cfg(
    cfg: DictConfig,
    *,
    checkpoint_dir: Path,
    export_root: Path,
    model_path: str,
    policy_num_nodes: int,
    policy_num_gpus_per_node: int,
) -> DictConfig:
    export_cfg = _clone_cfg(cfg)

    export_cfg.trainer.policy.model.path = model_path
    export_cfg.trainer.ckpt_path = str(checkpoint_dir.parent)
    export_cfg.trainer.export_path = str(export_root)
    export_cfg.trainer.logger = "console"
    export_cfg.trainer.resume_mode = "none"
    export_cfg.trainer.placement.colocate_all = False
    export_cfg.trainer.placement.colocate_policy_ref = False
    export_cfg.trainer.placement.colocate_critic_reward = False
    export_cfg.trainer.placement.policy_num_nodes = policy_num_nodes
    export_cfg.trainer.placement.policy_num_gpus_per_node = policy_num_gpus_per_node
    export_cfg.trainer.critic.model.path = None
    if OmegaConf.select(export_cfg, "trainer.reward.model") is not None:
        export_cfg.trainer.reward.model.path = None

    return export_cfg


def _load_tokenizer(model_path: str, cfg: DictConfig):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        use_fast=not bool(OmegaConf.select(cfg, "trainer.disable_fast_tokenizer")),
    )
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    return tokenizer


def _initialize_ray_for_export(cfg: DictConfig) -> None:
    import ray

    get_export_runtime_helpers, _, _ = _compat_helpers()
    sync_registries, prepare_runtime_environment = get_export_runtime_helpers()

    if ray.is_initialized():
        return

    env_vars = prepare_runtime_environment(cfg)
    pythonpath = os.environ.get("PYTHONPATH", "").strip()
    if pythonpath:
        env_vars["PYTHONPATH"] = pythonpath

    ray.init(runtime_env={"env_vars": env_vars})
    sync_registries()


def _get_policy_worker(strategy: str):
    if strategy != "fsdp":
        raise NotImplementedError(
            f"Unsupported trainer.strategy={strategy!r}. This export script currently supports only FSDP checkpoints."
        )

    _, get_policy_worker_cls, _ = _compat_helpers()
    return get_policy_worker_cls()


def _resolve_strategy(cfg: DictConfig) -> str:
    strategy = str(OmegaConf.select(cfg, "trainer.strategy") or "").strip().lower()
    if not strategy:
        raise ValueError("trainer.strategy is missing from trainer_state.pt")
    return strategy


def _export_fsdp_adapter(
    checkpoint_dir: Path,
    export_step_dir: Path,
    *,
    base_model: Optional[str],
) -> Path:
    source_adapter_dir = checkpoint_dir / "policy" / "lora_adapter"
    return materialize_fsdp_adapter_export(
        source_adapter_dir,
        export_step_dir / "policy_adapter",
        base_model=base_model,
    )


def export_checkpoint(
    checkpoint_dir: Path,
    export_root: Path,
    *,
    model_path_override: str | None = None,
    save_tokenizer: bool = True,
    export_mode: str = "both",
) -> Path:
    checkpoint_dir = checkpoint_dir.resolve()
    export_root = export_root.resolve()

    cfg, trainer_state_step = load_trainer_state(checkpoint_dir)
    global_step = resolve_checkpoint_step(checkpoint_dir, trainer_state_step)
    model_path = resolve_model_path(cfg, model_path_override)
    strategy = _resolve_strategy(cfg)
    lora_enabled = int(OmegaConf.select(cfg, "trainer.policy.model.lora.rank") or 0) > 0
    export_step_dir = export_root / f"global_step_{global_step}"
    export_step_dir.mkdir(parents=True, exist_ok=True)

    write_checkpoint_sidecars(
        checkpoint_dir,
        cfg=cfg,
        global_step=global_step,
        portable_exports={
            "merged_supported": True,
            "adapter_supported": bool(lora_enabled and strategy == "fsdp"),
        },
    )

    merged_requested = export_mode in {"merged", "both"}
    adapter_requested = export_mode in {"adapter", "both"}
    merged_dir = export_step_dir / "policy_merged"
    adapter_dir: Optional[Path] = None
    adapter_supported = bool(lora_enabled and strategy == "fsdp")

    if adapter_requested:
        if not lora_enabled:
            if export_mode == "adapter":
                raise ValueError(f"Checkpoint does not enable LoRA: {checkpoint_dir}")
        elif strategy == "fsdp":
            adapter_dir = _export_fsdp_adapter(
                checkpoint_dir,
                export_step_dir,
                base_model=model_path,
            )
        elif export_mode == "adapter":
            raise NotImplementedError(
                "Megatron adapter-only HF export is not yet standardized. "
                "Use --export-mode merged or --export-mode both."
            )

    if merged_requested:
        import ray

        _, _, get_ppo_ray_actor_group_cls = _compat_helpers()
        PPORayActorGroup = get_ppo_ray_actor_group_cls()

        world_size = discover_policy_world_size(checkpoint_dir, cfg)
        validate_visible_gpu_count(world_size)
        policy_num_nodes, policy_num_gpus_per_node = resolve_policy_layout(
            cfg, world_size
        )
        export_cfg = build_export_cfg(
            cfg,
            checkpoint_dir=checkpoint_dir,
            export_root=export_root,
            model_path=model_path,
            policy_num_nodes=policy_num_nodes,
            policy_num_gpus_per_node=policy_num_gpus_per_node,
        )
        merged_dir.mkdir(parents=True, exist_ok=True)
        _initialize_ray_for_export(export_cfg)
        policy_worker = _get_policy_worker(strategy)
        policy_model = None

        try:
            policy_model = PPORayActorGroup(
                export_cfg.trainer,
                num_nodes=policy_num_nodes,
                num_gpus_per_node=policy_num_gpus_per_node,
                ray_actor_type=policy_worker,
                pg=None,
                num_gpus_per_actor=1.0,
                colocate_all=False,
                sequence_parallel_size=export_cfg.trainer.policy.sequence_parallel_size,
                record_memory=bool(export_cfg.trainer.policy.record_memory),
            )
            ray.get(policy_model.async_init_model(model_path))
            ray.get(
                policy_model.async_run_ray_method(
                    "pass_through",
                    "load_checkpoint",
                    ckpt_dir=str(_policy_checkpoint_dir(checkpoint_dir)),
                    load_optimizer_states=False,
                    load_lr_scheduler_states=False,
                )
            )
            ray.get(
                policy_model.async_run_ray_method(
                    "pass_through",
                    "save_hf_model",
                    export_dir=str(merged_dir),
                    tokenizer=None,
                )
            )

            if save_tokenizer:
                tokenizer = _load_tokenizer(model_path, export_cfg)
                tokenizer.save_pretrained(merged_dir)
        finally:
            ray.shutdown()

    write_export_sidecars(
        export_step_dir,
        cfg=cfg,
        global_step=global_step,
        merged_subdir=merged_dir if merged_dir.exists() else None,
        adapter_subdir=adapter_dir if adapter_dir and adapter_dir.exists() else None,
        adapter_supported=adapter_supported,
        source_checkpoint_dir=checkpoint_dir,
    )
    return export_step_dir


def main(argv: list[str] | None = None) -> int:
    _require_verified_skyrl_runtime()
    args = parse_args(argv)
    export_policy_dir = export_checkpoint(
        args.checkpoint_dir,
        args.export_root,
        model_path_override=args.model_path,
        save_tokenizer=bool(args.save_tokenizer),
        export_mode=args.export_mode,
    )
    print(f"Exported policy artifacts to {export_policy_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
