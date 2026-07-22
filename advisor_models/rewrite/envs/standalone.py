"""SkyRL-Gym environment for standalone rewrite policy training."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, Optional, Union

from omegaconf import DictConfig
from skyrl_gym.envs.base_text_env import BaseTextEnv, BaseTextEnvStepOutput

from advisor_models.rewrite.config import (
    DEFAULT_BLEU_WEIGHT,
    DEFAULT_NLI_REWARD_MODE,
    DEFAULT_NLI_THRESHOLD,
    DEFAULT_NLI_WEIGHT,
    build_candidate_bundle,
    build_evaluator_messages,
    combine_binary_delta_reward,
    combine_rewrite_reward_with_bleu,
    combine_rewrite_reward_with_nli,
    compute_rewrite_bleu_score,
    compute_rewrite_nli_hinge_penalty,
    compute_rewrite_reward,
    normalize_advisor_prompt_template,
    normalize_label_token,
    normalize_rewrite_nli_reward_mode,
    normalize_rewrite_reward_mode,
    parse_rewriter_response,
    serialize_json,
)
from advisor_models.rewrite.llm_utils import request_text_completion
from advisor_models.rewrite.nli_utils import (
    score_bidirectional_rewrite_nli,
    score_sentence_rewrite_nli,
)
from advisor_models.rewrite.trajectory_logging import append_env_trajectory_row

_LOGGER = logging.getLogger(__name__)

DEFAULT_EVALUATOR_MODEL = os.environ.get("EVALUATOR_MODEL", "gpt-5-nano")
DEFAULT_EVALUATOR_API_BASE = os.environ.get("EVALUATOR_API_BASE")
DEFAULT_EVALUATOR_MAX_TOKENS = int(
    os.environ.get("REWRITE_EVALUATOR_MAX_TOKENS", "1024")
)
DEFAULT_NLI_ENABLED = os.environ.get("REWRITE_NLI_ENABLED", "false")
DEFAULT_NLI_MODEL = os.environ.get(
    "REWRITE_NLI_MODEL", "tasksource/ModernBERT-base-nli"
)
DEFAULT_NLI_WEIGHT = float(
    os.environ.get("REWRITE_NLI_WEIGHT", str(DEFAULT_NLI_WEIGHT))
)
DEFAULT_NLI_THRESHOLD = float(
    os.environ.get("REWRITE_NLI_THRESHOLD", str(DEFAULT_NLI_THRESHOLD))
)
DEFAULT_NLI_REWARD_MODE = os.environ.get(
    "REWRITE_NLI_REWARD_MODE", DEFAULT_NLI_REWARD_MODE
)
DEFAULT_NLI_MAX_LENGTH = int(os.environ.get("REWRITE_NLI_MAX_LENGTH", "512"))
DEFAULT_NLI_DEVICE = os.environ.get("REWRITE_NLI_DEVICE", "auto")
DEFAULT_NLI_SENTENCE_LEVEL_ENABLED = os.environ.get(
    "REWRITE_NLI_SENTENCE_LEVEL_ENABLED", "false"
)
DEFAULT_NLI_ALLOW_BASE_REWARD_FALLBACK_ON_ERROR = os.environ.get(
    "REWRITE_NLI_ALLOW_BASE_REWARD_FALLBACK_ON_ERROR",
    "false",
)
DEFAULT_NLI_ONLY_ON_POSITIVE_BASE_REWARD = os.environ.get(
    "REWRITE_NLI_ONLY_ON_POSITIVE_BASE_REWARD",
    "false",
)
DEFAULT_BLEU_ENABLED = os.environ.get("REWRITE_BLEU_ENABLED", "false")
DEFAULT_BLEU_WEIGHT = float(
    os.environ.get("REWRITE_BLEU_WEIGHT", str(DEFAULT_BLEU_WEIGHT))
)
DEFAULT_BLEU_ONLY_ON_POSITIVE_BASE_REWARD = os.environ.get(
    "REWRITE_BLEU_ONLY_ON_POSITIVE_BASE_REWARD",
    "true",
)


@dataclass
class RewriteStandaloneEnvConfig:
    evaluator_model: str = DEFAULT_EVALUATOR_MODEL
    evaluator_api_base: Optional[str] = DEFAULT_EVALUATOR_API_BASE
    evaluator_max_new_tokens: int = DEFAULT_EVALUATOR_MAX_TOKENS
    reward_mode: str = os.environ.get("REWRITE_REWARD_MODE", "delta")
    nli_enabled: str = DEFAULT_NLI_ENABLED
    nli_model: str = DEFAULT_NLI_MODEL
    nli_weight: float = DEFAULT_NLI_WEIGHT
    nli_threshold: float = DEFAULT_NLI_THRESHOLD
    nli_reward_mode: str = DEFAULT_NLI_REWARD_MODE
    nli_max_length: int = DEFAULT_NLI_MAX_LENGTH
    nli_device: str = DEFAULT_NLI_DEVICE
    nli_sentence_level_enabled: str = DEFAULT_NLI_SENTENCE_LEVEL_ENABLED
    nli_allow_base_reward_fallback_on_error: str = (
        DEFAULT_NLI_ALLOW_BASE_REWARD_FALLBACK_ON_ERROR
    )
    nli_only_on_positive_base_reward: str = DEFAULT_NLI_ONLY_ON_POSITIVE_BASE_REWARD
    bleu_enabled: str = DEFAULT_BLEU_ENABLED
    bleu_weight: float = DEFAULT_BLEU_WEIGHT
    bleu_only_on_positive_base_reward: str = DEFAULT_BLEU_ONLY_ON_POSITIVE_BASE_REWARD


def _cfg_value(
    env_config: Union[RewriteStandaloneEnvConfig, DictConfig, Dict[str, Any], None],
    key: str,
    default: Any,
) -> Any:
    if env_config is None:
        return default
    if isinstance(env_config, DictConfig):
        value = env_config.get(key)
    elif isinstance(env_config, dict):
        value = env_config.get(key)
    else:
        value = getattr(env_config, key, default)
    return default if value is None else value


class RewriteStandaloneEnv(BaseTextEnv):
    def __init__(
        self,
        env_config: Union[
            RewriteStandaloneEnvConfig, DictConfig, Dict[str, Any], None
        ] = None,
        extras: Dict[str, Any] = {},
    ):
        super().__init__()

        required_fields = (
            "impression_id",
            "candidate_id",
            "title",
            "abstract",
            "reward_impression_candidates",
        )
        for field in required_fields:
            if field not in extras:
                raise ValueError(f"missing required rewrite extra: {field}")

        self.impression_id = str(extras["impression_id"]).strip()
        self.candidate_id = str(extras["candidate_id"]).strip()
        self.title = str(extras["title"]).strip()
        self.abstract = str(extras["abstract"]).strip()
        self.query = str(extras.get("query", "")).strip()
        self.reward_y_orig = int(extras.get("reward_y_orig", extras.get("y_orig", 0)))
        self.reward_impression_candidates = list(extras["reward_impression_candidates"])
        self.prompt_template = normalize_advisor_prompt_template(
            extras.get("prompt_family", extras.get("advisor_prompt_template"))
        )
        self.evaluator_model = str(
            extras.get(
                "evaluator_model",
                _cfg_value(env_config, "evaluator_model", DEFAULT_EVALUATOR_MODEL),
            )
        ).strip()
        self.evaluator_api_base = extras.get(
            "evaluator_api_base",
            _cfg_value(env_config, "evaluator_api_base", DEFAULT_EVALUATOR_API_BASE),
        )
        self.evaluator_max_new_tokens = int(
            extras.get(
                "evaluator_max_new_tokens",
                _cfg_value(
                    env_config, "evaluator_max_new_tokens", DEFAULT_EVALUATOR_MAX_TOKENS
                ),
            )
        )
        self.reward_mode = normalize_rewrite_reward_mode(
            extras.get(
                "reward_mode",
                _cfg_value(
                    env_config,
                    "reward_mode",
                    os.environ.get("REWRITE_REWARD_MODE", "delta"),
                ),
            )
        )
        self.nli_enabled = str(
            extras.get(
                "nli_enabled",
                _cfg_value(env_config, "nli_enabled", DEFAULT_NLI_ENABLED),
            )
        ).strip().lower() in {"1", "true", "yes", "y", "on"}
        self.nli_model = str(
            extras.get(
                "nli_model", _cfg_value(env_config, "nli_model", DEFAULT_NLI_MODEL)
            )
        ).strip()
        self.nli_weight = float(
            extras.get(
                "nli_weight", _cfg_value(env_config, "nli_weight", DEFAULT_NLI_WEIGHT)
            )
        )
        self.nli_threshold = float(
            extras.get(
                "nli_threshold",
                _cfg_value(env_config, "nli_threshold", DEFAULT_NLI_THRESHOLD),
            )
        )
        self.nli_reward_mode = normalize_rewrite_nli_reward_mode(
            extras.get(
                "nli_reward_mode",
                _cfg_value(env_config, "nli_reward_mode", DEFAULT_NLI_REWARD_MODE),
            )
        )
        self.nli_max_length = int(
            extras.get(
                "nli_max_length",
                _cfg_value(env_config, "nli_max_length", DEFAULT_NLI_MAX_LENGTH),
            )
        )
        self.nli_device = (
            str(
                extras.get(
                    "nli_device",
                    _cfg_value(env_config, "nli_device", DEFAULT_NLI_DEVICE),
                )
            ).strip()
            or "auto"
        )
        self.nli_sentence_level_enabled = str(
            extras.get(
                "nli_sentence_level_enabled",
                _cfg_value(
                    env_config,
                    "nli_sentence_level_enabled",
                    DEFAULT_NLI_SENTENCE_LEVEL_ENABLED,
                ),
            )
        ).strip().lower() in {"1", "true", "yes", "y", "on"}
        self.nli_allow_base_reward_fallback_on_error = str(
            extras.get(
                "nli_allow_base_reward_fallback_on_error",
                _cfg_value(
                    env_config,
                    "nli_allow_base_reward_fallback_on_error",
                    DEFAULT_NLI_ALLOW_BASE_REWARD_FALLBACK_ON_ERROR,
                ),
            )
        ).strip().lower() in {"1", "true", "yes", "y", "on"}
        self.nli_only_on_positive_base_reward = str(
            extras.get(
                "nli_only_on_positive_base_reward",
                _cfg_value(
                    env_config,
                    "nli_only_on_positive_base_reward",
                    DEFAULT_NLI_ONLY_ON_POSITIVE_BASE_REWARD,
                ),
            )
        ).strip().lower() in {"1", "true", "yes", "y", "on"}
        self.bleu_enabled = str(
            extras.get(
                "bleu_enabled",
                _cfg_value(env_config, "bleu_enabled", DEFAULT_BLEU_ENABLED),
            )
        ).strip().lower() in {"1", "true", "yes", "y", "on"}
        self.bleu_weight = float(
            extras.get(
                "bleu_weight",
                _cfg_value(env_config, "bleu_weight", DEFAULT_BLEU_WEIGHT),
            )
        )
        self.bleu_only_on_positive_base_reward = str(
            extras.get(
                "bleu_only_on_positive_base_reward",
                _cfg_value(
                    env_config,
                    "bleu_only_on_positive_base_reward",
                    DEFAULT_BLEU_ONLY_ON_POSITIVE_BASE_REWARD,
                ),
            )
        ).strip().lower() in {"1", "true", "yes", "y", "on"}
        self.treated_source = (
            str(extras.get("treated_source", "rewriter")).strip() or "rewriter"
        )
        self.rewrite_extras = dict(extras)

    def _should_apply_nli(self, reward_base_reward: float) -> bool:
        if not self.nli_enabled:
            return False
        if self.nli_only_on_positive_base_reward and float(reward_base_reward) <= 0.0:
            return False
        return True

    def _empty_bleu_scores(
        self, *, skipped_non_positive_base_reward: bool = False
    ) -> Dict[str, Any]:
        return {
            "bleu_applied": False,
            "reward_bleu_enabled": self.bleu_enabled,
            "reward_bleu_weight": self.bleu_weight,
            "reward_bleu_only_on_positive_base_reward": self.bleu_only_on_positive_base_reward,
            "reward_bleu_skipped_non_positive_base_reward": skipped_non_positive_base_reward,
            "reward_bleu_score": 0.0,
            "reward_bleu_bonus": 0.0,
        }

    def _should_apply_bleu(self, reward_base_reward: float) -> bool:
        if not self.bleu_enabled:
            return False
        if self.bleu_only_on_positive_base_reward and float(reward_base_reward) <= 0.0:
            return False
        return True

    def _score_rewrite_bleu(
        self,
        rewritten_title: str,
        rewritten_abstract: str,
        reward_base_reward: float,
    ) -> Dict[str, Any]:
        if not self._should_apply_bleu(reward_base_reward):
            return self._empty_bleu_scores(
                skipped_non_positive_base_reward=bool(
                    self.bleu_enabled
                    and self.bleu_only_on_positive_base_reward
                    and float(reward_base_reward) <= 0.0
                )
            )
        bleu_score = compute_rewrite_bleu_score(
            original_title=self.title,
            original_abstract=self.abstract,
            rewritten_title=rewritten_title,
            rewritten_abstract=rewritten_abstract,
        )
        return {
            "bleu_applied": True,
            "reward_bleu_enabled": self.bleu_enabled,
            "reward_bleu_weight": self.bleu_weight,
            "reward_bleu_only_on_positive_base_reward": self.bleu_only_on_positive_base_reward,
            "reward_bleu_skipped_non_positive_base_reward": False,
            "reward_bleu_score": float(bleu_score),
            "reward_bleu_bonus": float(self.bleu_weight) * float(bleu_score),
        }

    def _empty_nli_scores(
        self,
        *,
        request_failed: bool = False,
        fallback_used: bool = False,
        error: Optional[Exception] = None,
    ) -> Dict[str, Any]:
        error_type = type(error).__name__ if error is not None else ""
        error_message = " ".join(str(error).split())[:500] if error is not None else ""
        return {
            "nli_only_on_positive_base_reward": self.nli_only_on_positive_base_reward,
            "nli_skipped_non_positive_base_reward": False,
            "nli_applied": False,
            "nli_request_failed": request_failed,
            "nli_allow_base_reward_fallback_on_error": (
                self.nli_allow_base_reward_fallback_on_error
            ),
            "nli_base_reward_fallback_used": fallback_used,
            "nli_failure_error_type": error_type,
            "nli_failure_error_message": error_message,
            "reward_nli_model": self.nli_model,
            "reward_nli_reward_mode": self.nli_reward_mode,
            "reward_nli_weight": self.nli_weight,
            "reward_nli_threshold": self.nli_threshold,
            "reward_nli_penalty": 0.0,
            "reward_nli_o2r_entailment": 0.0,
            "reward_nli_o2r_neutral": 0.0,
            "reward_nli_o2r_contradiction": 0.0,
            "reward_nli_o2r_score": 0.0,
            "reward_nli_r2o_entailment": 0.0,
            "reward_nli_r2o_neutral": 0.0,
            "reward_nli_r2o_contradiction": 0.0,
            "reward_nli_r2o_score": 0.0,
            "reward_nli_score": 0.0,
            "reward_nli_sentence_level_enabled": self.nli_sentence_level_enabled,
            "reward_nli_sentence_min_score": 0.0,
            "reward_nli_sentence_count": 0,
            "reward_nli_sentence_scores_json": "[]",
        }

    def _score_rewrite_nli(
        self,
        rewritten_title: str,
        rewritten_abstract: str,
    ) -> Dict[str, Any]:
        if not self.nli_enabled:
            return self._empty_nli_scores()
        try:
            score_fn = (
                score_sentence_rewrite_nli
                if self.nli_sentence_level_enabled
                else score_bidirectional_rewrite_nli
            )
            scores = score_fn(
                original_title=self.title,
                original_abstract=self.abstract,
                rewritten_title=rewritten_title,
                rewritten_abstract=rewritten_abstract,
                model_name=self.nli_model,
                max_length=self.nli_max_length,
                device=self.nli_device,
            )
        except Exception as exc:
            if not self.nli_allow_base_reward_fallback_on_error:
                raise RuntimeError(
                    f"NLI scoring failed for model {self.nli_model!r}. "
                    "Base-reward fallback is disabled; set "
                    "nli_allow_base_reward_fallback_on_error=true (or "
                    "REWRITE_NLI_ALLOW_BASE_REWARD_FALLBACK_ON_ERROR=true) "
                    "only if that behavior is intentional."
                ) from exc
            error_message = " ".join(str(exc).split())[:500]
            _LOGGER.warning(
                "NLI scoring failed for model %s; explicitly enabled base-reward "
                "fallback was used (%s: %s)",
                self.nli_model,
                type(exc).__name__,
                error_message,
            )
            return self._empty_nli_scores(
                request_failed=True,
                fallback_used=True,
                error=exc,
            )
        scores["nli_only_on_positive_base_reward"] = (
            self.nli_only_on_positive_base_reward
        )
        scores["nli_skipped_non_positive_base_reward"] = False
        scores["nli_applied"] = True
        scores["nli_request_failed"] = False
        scores["nli_allow_base_reward_fallback_on_error"] = (
            self.nli_allow_base_reward_fallback_on_error
        )
        scores["nli_base_reward_fallback_used"] = False
        scores["nli_failure_error_type"] = ""
        scores["nli_failure_error_message"] = ""
        scores["reward_nli_reward_mode"] = self.nli_reward_mode
        scores["reward_nli_weight"] = self.nli_weight
        scores["reward_nli_threshold"] = self.nli_threshold
        scores["reward_nli_penalty"] = compute_rewrite_nli_hinge_penalty(
            nli_o2r_score=float(scores.get("reward_nli_o2r_score", 0.0)),
            nli_weight=self.nli_weight,
            nli_threshold=self.nli_threshold,
        )
        scores["reward_nli_sentence_level_enabled"] = self.nli_sentence_level_enabled
        scores.setdefault(
            "reward_nli_sentence_min_score",
            float(scores.get("reward_nli_o2r_score", 0.0)),
        )
        scores.setdefault("reward_nli_sentence_count", 0)
        scores["reward_nli_sentence_scores_json"] = serialize_json(
            scores.pop("reward_nli_sentence_scores", [])
        )
        return scores

    def _emit_local_trajectory_trace(self, trajectory_record: Dict[str, Any]) -> None:
        """Persist a durable per-trajectory row without relying on SkyRL metadata propagation."""
        metadata_sink = self.rewrite_extras.get("_rewrite_metadata_sink")
        if isinstance(metadata_sink, dict):
            metadata_sink.clear()
            metadata_sink["trajectory_record"] = dict(trajectory_record)
        append_env_trajectory_row(
            trajectory_record=trajectory_record,
            extras=self.rewrite_extras,
            metadata={
                "policy_role": "rewriter",
                "rewriter_mode": "standalone",
                "treated_source": self.treated_source,
            },
        )

    def step(self, action: str) -> BaseTextEnvStepOutput:
        parsed_rewrite, parse_failed = parse_rewriter_response(action)
        rewritten_title = parsed_rewrite["rewritten_title"]
        rewritten_abstract = parsed_rewrite["rewritten_abstract"]

        metadata: Dict[str, Any] = {
            "policy_role": "rewriter",
            "rewriter_mode": "standalone",
            "impression_id": self.impression_id,
            "candidate_id": self.candidate_id,
            "rewriter_parse_failed": bool(parse_failed),
            "rewritten_title": rewritten_title,
            "rewritten_abstract": rewritten_abstract,
            "y_orig": self.reward_y_orig,
            "evaluator_request_attempted": False,
            **self._empty_nli_scores(),
            **self._empty_bleu_scores(),
        }

        if parse_failed:
            reward_delta = combine_binary_delta_reward(
                y_rew=0, y_orig=self.reward_y_orig
            )
            reward_base = compute_rewrite_reward(
                y_rew=0,
                y_orig=self.reward_y_orig,
                reward_mode=self.reward_mode,
            )
            metadata.update(
                {
                    "reward_mode": self.reward_mode,
                    "y_rew": 0,
                    "reward_delta": reward_delta,
                    "reward_base_reward": reward_base,
                    "reward_final_reward": reward_base,
                    "evaluator_request_failed": False,
                    "rewritten_evaluator_raw_output": "",
                    "rewritten_evaluator_chosen_label": "",
                    "rewritten_evaluator_chosen_candidate_id": "",
                    "rewritten_evaluator_label_parse_failed": False,
                }
            )
            self._emit_local_trajectory_trace(metadata)
            return BaseTextEnvStepOutput(
                observations=[], reward=reward_base, done=True, metadata=metadata
            )

        bundle = build_candidate_bundle(
            impression_id=self.impression_id,
            candidate_id=self.candidate_id,
            rewritten_title=rewritten_title,
            rewritten_abstract=rewritten_abstract,
            impression_candidates=self.reward_impression_candidates,
            treated_source=self.treated_source,
        )
        labeled_candidates = bundle["labeled_candidates"]
        candidate_label_map = bundle["candidate_label_map"]
        treated_label = bundle["treated_candidate_label"]

        completion = request_text_completion(
            request_stage="rewrite_standalone_evaluator",
            model=self.evaluator_model,
            messages=build_evaluator_messages(
                labeled_candidates,
                prompt_template=self.prompt_template,
                query=self.query,
            ),
            api_base=self.evaluator_api_base,
            temperature=0.0,
            max_tokens=self.evaluator_max_new_tokens,
            evaluator_mode=True,
        )
        raw_output = completion.content
        chosen_label = normalize_label_token(raw_output) or ""
        chosen_candidate_id = ""
        if chosen_label in candidate_label_map:
            chosen_candidate_id = candidate_label_map[chosen_label]["candidate_id"]
        y_rew = int(chosen_label == treated_label)
        reward_delta = combine_binary_delta_reward(
            y_rew=y_rew, y_orig=self.reward_y_orig
        )
        reward_base = compute_rewrite_reward(
            y_rew=y_rew,
            y_orig=self.reward_y_orig,
            reward_mode=self.reward_mode,
        )
        if self._should_apply_nli(reward_base):
            nli_scores = self._score_rewrite_nli(rewritten_title, rewritten_abstract)
        else:
            nli_scores = self._empty_nli_scores()
            nli_scores["nli_skipped_non_positive_base_reward"] = bool(
                self.nli_enabled and self.nli_only_on_positive_base_reward
            )
        reward = reward_base
        if bool(nli_scores.get("nli_applied", False)):
            reward = combine_rewrite_reward_with_nli(
                base_reward=reward_base,
                nli_o2r_score=float(nli_scores.get("reward_nli_o2r_score", 0.0)),
                nli_weight=self.nli_weight,
                nli_threshold=self.nli_threshold,
                nli_reward_mode=self.nli_reward_mode,
            )
        bleu_scores = self._score_rewrite_bleu(
            rewritten_title, rewritten_abstract, reward_base
        )
        if bool(bleu_scores.get("bleu_applied", False)):
            reward = combine_rewrite_reward_with_bleu(
                base_reward=reward,
                bleu_score=float(bleu_scores.get("reward_bleu_score", 0.0)),
                bleu_weight=self.bleu_weight,
            )
            bleu_scores["reward_bleu_bonus"] = reward - (
                combine_rewrite_reward_with_nli(
                    base_reward=reward_base,
                    nli_o2r_score=float(nli_scores.get("reward_nli_o2r_score", 0.0)),
                    nli_weight=self.nli_weight,
                    nli_threshold=self.nli_threshold,
                    nli_reward_mode=self.nli_reward_mode,
                )
                if bool(nli_scores.get("nli_applied", False))
                else reward_base
            )

        metadata.update(
            {
                "reward_mode": self.reward_mode,
                "y_rew": y_rew,
                "reward_delta": reward_delta,
                "reward_base_reward": reward_base,
                "reward_final_reward": reward,
                "evaluator_request_attempted": True,
                "evaluator_request_failed": completion.request_failed,
                "evaluator_request_error_category": completion.error_category,
                "rewritten_evaluator_raw_output": raw_output,
                "rewritten_evaluator_chosen_label": chosen_label,
                "rewritten_evaluator_chosen_candidate_id": chosen_candidate_id,
                "rewritten_evaluator_label_parse_failed": not bool(chosen_label),
                **nli_scores,
                **bleu_scores,
            }
        )
        self._emit_local_trajectory_trace(metadata)
        return BaseTextEnvStepOutput(
            observations=[], reward=reward, done=True, metadata=metadata
        )


# Backward-compatible alias for older references.
RewriteRewriterEnvConfig = RewriteStandaloneEnvConfig
RewriteRewriterEnv = RewriteStandaloneEnv
