"""Shared runner for rewrite PPO entrypoints."""

from __future__ import annotations

import gc
import os
from dataclasses import dataclass

import ray
from loguru import logger
from skyrl.backends.skyrl_train.inference_servers.utils import (
    resolve_policy_model_name,
)
from skyrl.train.dataset import PromptDataset
from skyrl_gym.envs import register

from advisor_models.rewrite.dataset_paths import resolve_cfg_dataset_sources
from advisor_models.rewrite.skyrl_config import (
    RewriteSkyRLTrainConfig,
    validate_rewrite_release_contract,
)
from advisor_models.rewrite.skyrl_gym_generator import RewriteSkyRLGymGenerator
from advisor_models.rewrite.trainer_artifacts import RewriteArtifactPPOTrainer
from advisor_models.skyrl_compat import (
    BasePPOExp,
    initialize_ray,
    validate_cfg,
)


@dataclass(frozen=True)
class RewriteRunSpec:
    policy_role: str
    rewriter_mode: str
    env_id: str
    env_entrypoint: str


def _prompt_dataset_num_workers() -> int:
    return max(int(os.environ.get("REWRITE_PROMPT_DATASET_NUM_WORKERS", "4")), 1)


def _maybe_disable_ray_uv_runtime_env_hook() -> None:
    if os.environ.get("USE_RAY_UV_RUNTIME_ENV_HOOK", "1") != "1":
        os.environ.pop("RAY_RUNTIME_ENV_HOOK", None)


def _prefight_cache_enabled() -> bool:
    raw = os.environ.get("REWRITE_PREFLIGHT_POLICY_MODEL_CACHE", "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def _is_api_model_target(model_path: str) -> bool:
    normalized = str(model_path or "").strip().lower()
    return normalized.startswith(("openai/", "openrouter/")) or "://" in normalized


def _looks_like_local_model_path(model_path: str) -> bool:
    expanded = os.path.expanduser(str(model_path or "").strip())
    return bool(expanded) and (
        expanded.startswith(("/", "./", "../", "~")) or os.path.exists(expanded)
    )


def _should_prefight_model_target(model_path: str) -> bool:
    normalized = str(model_path or "").strip()
    if not normalized:
        return False
    if _is_api_model_target(normalized):
        return False
    if _looks_like_local_model_path(normalized):
        return True
    return "/" in normalized


def _candidate_model_paths_for_prefight(
    cfg: RewriteSkyRLTrainConfig,
) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    for value in (
        cfg.trainer.policy.model.path,
        cfg.trainer.ref.model.path,
        cfg.trainer.critic.model.path,
    ):
        normalized = str(value or "").strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        ordered.append(normalized)
    return ordered


def _prefight_model_cache(model_path: str) -> None:
    from transformers import AutoModelForCausalLM

    logger.info("Preflighting Hugging Face model cache for '{}'", model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path)
    del model
    gc.collect()
    logger.info("Model cache ready for '{}'", model_path)


def _prefight_policy_model_caches(cfg: RewriteSkyRLTrainConfig) -> None:
    if not _prefight_cache_enabled():
        logger.info(
            "Skipping model cache preflight because REWRITE_PREFLIGHT_POLICY_MODEL_CACHE is disabled"
        )
        return

    for model_path in _candidate_model_paths_for_prefight(cfg):
        if not _should_prefight_model_target(model_path):
            logger.info(
                "Skipping model cache preflight for API-backed model '{}'", model_path
            )
            continue
        _prefight_model_cache(model_path)


def ensure_role_metadata(
    cfg: RewriteSkyRLTrainConfig, spec: RewriteRunSpec
) -> RewriteSkyRLTrainConfig:
    cfg.rewrite.policy_role = spec.policy_role
    cfg.rewrite.rewriter_mode = spec.rewriter_mode
    return cfg


class SharedRewritePPOExp(BasePPOExp):
    def get_train_dataset(self):
        prompts_dataset = PromptDataset(
            datasets=self.cfg.data.train_data,
            tokenizer=self.tokenizer,
            max_prompt_length=self.cfg.trainer.max_prompt_length,
            num_workers=_prompt_dataset_num_workers(),
        )
        assert len(prompts_dataset) >= self.cfg.trainer.train_batch_size, (
            f"dataset should be at least as large as `train_batch_size` {self.cfg.trainer.train_batch_size}, got size {len(prompts_dataset)}"
        )
        return prompts_dataset

    def get_eval_dataset(self):
        if self.cfg.trainer.eval_interval > 0 and self.cfg.data.val_data:
            return PromptDataset(
                datasets=self.cfg.data.val_data,
                tokenizer=self.tokenizer,
                max_prompt_length=self.cfg.trainer.max_prompt_length,
                num_workers=_prompt_dataset_num_workers(),
            )
        return None

    def get_trainer(
        self,
        cfg,
        tracker,
        tokenizer,
        train_dataset,
        eval_dataset,
        inference_engine_client,
        generator,
        colocate_pg,
    ):
        return RewriteArtifactPPOTrainer(
            cfg=cfg,
            tracker=tracker,
            tokenizer=tokenizer,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            inference_engine_client=inference_engine_client,
            generator=generator,
            colocate_pg=colocate_pg,
        )

    def get_generator(self, cfg, tokenizer, inference_engine_client):
        return RewriteSkyRLGymGenerator(
            generator_cfg=cfg.generator,
            skyrl_gym_cfg=cfg.environment.skyrl_gym,
            inference_engine_client=inference_engine_client,
            tokenizer=tokenizer,
            policy_model_name=resolve_policy_model_name(cfg),
        )


@ray.remote(num_cpus=1)
def skyrl_entrypoint(cfg: RewriteSkyRLTrainConfig, spec: RewriteRunSpec):
    register(id=spec.env_id, entry_point=spec.env_entrypoint)
    exp = SharedRewritePPOExp(cfg)
    exp.run()


def launch_rewrite_training(cfg: RewriteSkyRLTrainConfig, spec: RewriteRunSpec) -> None:
    cfg = ensure_role_metadata(cfg, spec)
    cfg = resolve_cfg_dataset_sources(cfg)
    validate_rewrite_release_contract(cfg)
    validate_cfg(cfg)
    _maybe_disable_ray_uv_runtime_env_hook()
    _prefight_policy_model_caches(cfg)

    initialize_ray(cfg)
    ray.get(skyrl_entrypoint.remote(cfg, spec))
