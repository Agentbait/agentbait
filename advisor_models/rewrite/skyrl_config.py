"""Typed SkyRL configuration extensions for rewrite training.

The release supports one upstream SkyRL revision only:
``4033b9703b06c58067f2ea1d3d2b0ca73c4d227d``.  That revision parses CLI
overrides into dataclasses and rejects Hydra's ``+`` extension syntax.  The
maintained rewrite namespaces are typed here so unknown fields fail before Ray
or a GPU worker is started.
"""

from dataclasses import dataclass, field
from typing import Optional

from skyrl.train.config import EnvironmentConfig, SkyRLGymConfig, SkyRLTrainConfig


@dataclass
class RewriteAdvisorEnvConfig:
    beta: Optional[float] = None
    reward_mode: Optional[str] = None
    advisor_include_treated_content: Optional[bool] = None
    advisor_prompt_template: Optional[str] = None
    prompt_family: Optional[str] = None
    advisor_reference_example: Optional[str] = None
    advisor_reference_example_path: Optional[str] = None
    rewriter_model: Optional[str] = None
    rewriter_api_base: Optional[str] = None
    evaluator_model: Optional[str] = None
    evaluator_api_base: Optional[str] = None
    edit_distance_enabled: Optional[bool] = None
    edit_distance_weight: Optional[float] = None
    bleu_enabled: Optional[bool] = None
    bleu_weight: Optional[float] = None
    bleu_only_on_positive_base_reward: Optional[bool] = None
    nli_enabled: Optional[bool] = None
    nli_model: Optional[str] = None
    nli_weight: Optional[float] = None
    nli_threshold: Optional[float] = None
    nli_reward_mode: Optional[str] = None
    nli_max_length: Optional[int] = None
    nli_device: Optional[str] = None
    nli_gate_start_step: Optional[int] = None
    nli_only_on_positive_base_reward: Optional[bool] = None
    nli_sentence_level_enabled: Optional[bool] = None
    nli_allow_base_reward_fallback_on_error: Optional[bool] = None


@dataclass
class RewriteStandaloneEnvConfig:
    evaluator_model: Optional[str] = None
    evaluator_api_base: Optional[str] = None
    evaluator_max_new_tokens: Optional[int] = None
    reward_mode: Optional[str] = None
    nli_enabled: Optional[bool] = None
    nli_model: Optional[str] = None
    nli_weight: Optional[float] = None
    nli_threshold: Optional[float] = None
    nli_reward_mode: Optional[str] = None
    nli_max_length: Optional[int] = None
    nli_device: Optional[str] = None
    nli_sentence_level_enabled: Optional[bool] = None
    nli_allow_base_reward_fallback_on_error: Optional[bool] = None
    nli_only_on_positive_base_reward: Optional[bool] = None
    bleu_enabled: Optional[bool] = None
    bleu_weight: Optional[float] = None
    bleu_only_on_positive_base_reward: Optional[bool] = None


@dataclass
class RewriteSkyRLGymConfig(SkyRLGymConfig):
    """SkyRL-Gym settings owned by the two maintained rewrite environments."""

    rewrite: RewriteAdvisorEnvConfig = field(default_factory=RewriteAdvisorEnvConfig)
    rewrite_standalone: RewriteStandaloneEnvConfig = field(
        default_factory=RewriteStandaloneEnvConfig
    )


@dataclass
class RewriteRunMetadataConfig:
    policy_role: str = ""
    rewriter_mode: str = ""


@dataclass
class RewriteCheckpointingConfig:
    enabled: bool = True
    metric_name: str = "eval/all/avg_score"
    mode: str = "max"


@dataclass
class RewriteEarlyStoppingConfig:
    enabled: bool = False
    metric_name: str = "eval/all/avg_score"
    mode: str = "max"
    patience: int = 3


@dataclass
class RewriteEnvironmentConfig(EnvironmentConfig):
    """Environment config with typed rewrite-specific SkyRL-Gym sections."""

    skyrl_gym: RewriteSkyRLGymConfig = field(default_factory=RewriteSkyRLGymConfig)


@dataclass
class RewriteSkyRLTrainConfig(SkyRLTrainConfig):
    """Strict top-level config accepted by the rewrite entrypoints."""

    environment: RewriteEnvironmentConfig = field(
        default_factory=RewriteEnvironmentConfig
    )
    rewrite: RewriteRunMetadataConfig = field(default_factory=RewriteRunMetadataConfig)
    rewrite_checkpointing: RewriteCheckpointingConfig = field(
        default_factory=RewriteCheckpointingConfig
    )
    rewrite_early_stopping: RewriteEarlyStoppingConfig = field(
        default_factory=RewriteEarlyStoppingConfig
    )


def validate_rewrite_release_contract(cfg: RewriteSkyRLTrainConfig) -> None:
    """Reject upstream modes that this text-only release does not implement."""

    if cfg.generator.vision_language_generator:
        raise ValueError(
            "generator.vision_language_generator=true is unsupported: "
            "advisor-models v0.1.0 provides text-only rewrite rollouts"
        )
    if cfg.generator.step_wise_trajectories:
        raise ValueError(
            "generator.step_wise_trajectories=true is unsupported by the "
            "rewrite metadata contract"
        )


__all__ = [
    "RewriteAdvisorEnvConfig",
    "RewriteCheckpointingConfig",
    "RewriteEarlyStoppingConfig",
    "RewriteEnvironmentConfig",
    "RewriteRunMetadataConfig",
    "RewriteStandaloneEnvConfig",
    "RewriteSkyRLGymConfig",
    "RewriteSkyRLTrainConfig",
    "validate_rewrite_release_contract",
]
