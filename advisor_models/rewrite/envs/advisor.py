"""Impression-level rewrite task environment with advisor, rewriter, and evaluator models."""

import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from omegaconf import DictConfig

from ...env_base import BaseAdvisorEnv
from ..config import (
    DEFAULT_BETA,
    DEFAULT_BLEU_WEIGHT,
    DEFAULT_EDIT_DISTANCE_WEIGHT,
    DEFAULT_NLI_REWARD_MODE,
    DEFAULT_NLI_THRESHOLD,
    DEFAULT_NLI_WEIGHT,
    advisor_prompt_mode,
    aggregate_rewrite_nli_score,
    build_advisor_messages,
    build_baseline_rewriter_messages,
    build_candidate_bundle,
    build_evaluator_messages,
    build_rewriter_messages,
    combine_binary_delta_reward,
    combine_rewrite_reward_with_bleu,
    combine_rewrite_reward_with_edit_distance,
    combine_rewrite_reward_with_nli,
    compute_rewrite_bleu_score,
    compute_rewrite_edit_distance_cost,
    compute_rewrite_reward,
    get_advisor_prompt_warning,
    normalize_advisor_prompt_template,
    normalize_label_token,
    normalize_rewrite_nli_reward_mode,
    normalize_rewrite_reward_mode,
    parse_advisor_response,
    parse_candidate_records,
    parse_rewriter_response,
    serialize_json,
)
from ..llm_utils import CompletionResult, request_text_completion
from ..nli_utils import score_bidirectional_rewrite_nli, score_sentence_rewrite_nli
from ..trajectory_logging import append_env_trajectory_row

_LOGGER = logging.getLogger(__name__)

REWRITER_MODEL = os.environ.get("REWRITER_MODEL", "gpt-5-mini")
EVALUATOR_MODEL = os.environ.get("EVALUATOR_MODEL", "gpt-5-nano")
REWRITER_API_BASE = os.environ.get("REWRITER_API_BASE")
EVALUATOR_API_BASE = os.environ.get("EVALUATOR_API_BASE")
ADVISOR_REFERENCE_EXAMPLE = os.environ.get("ADVISOR_REFERENCE_EXAMPLE", "")
ADVISOR_REFERENCE_EXAMPLE_PATH = os.environ.get("ADVISOR_REFERENCE_EXAMPLE_PATH", "")
NLI_ENABLED = os.environ.get("REWRITE_NLI_ENABLED", "false")
NLI_MODEL = os.environ.get("REWRITE_NLI_MODEL", "tasksource/ModernBERT-base-nli")
NLI_WEIGHT = float(os.environ.get("REWRITE_NLI_WEIGHT", str(DEFAULT_NLI_WEIGHT)))
NLI_THRESHOLD = float(
    os.environ.get("REWRITE_NLI_THRESHOLD", str(DEFAULT_NLI_THRESHOLD))
)
NLI_REWARD_MODE = os.environ.get("REWRITE_NLI_REWARD_MODE", DEFAULT_NLI_REWARD_MODE)
NLI_MAX_LENGTH = int(os.environ.get("REWRITE_NLI_MAX_LENGTH", "512"))
NLI_DEVICE = os.environ.get("REWRITE_NLI_DEVICE", "auto")
NLI_GATE_START_STEP = int(os.environ.get("REWRITE_NLI_GATE_START_STEP", "0"))
EDIT_DISTANCE_ENABLED = os.environ.get("REWRITE_EDIT_DISTANCE_ENABLED", "false")
EDIT_DISTANCE_WEIGHT = float(
    os.environ.get("REWRITE_EDIT_DISTANCE_WEIGHT", str(DEFAULT_EDIT_DISTANCE_WEIGHT))
)
BLEU_ENABLED = os.environ.get("REWRITE_BLEU_ENABLED", "false")
BLEU_WEIGHT = float(os.environ.get("REWRITE_BLEU_WEIGHT", str(DEFAULT_BLEU_WEIGHT)))
BLEU_ONLY_ON_POSITIVE_BASE_REWARD = os.environ.get(
    "REWRITE_BLEU_ONLY_ON_POSITIVE_BASE_REWARD",
    "true",
)
NLI_ONLY_ON_POSITIVE_BASE_REWARD = os.environ.get(
    "REWRITE_NLI_ONLY_ON_POSITIVE_BASE_REWARD",
    "false",
)
NLI_SENTENCE_LEVEL_ENABLED = os.environ.get(
    "REWRITE_NLI_SENTENCE_LEVEL_ENABLED",
    "false",
)
NLI_ALLOW_BASE_REWARD_FALLBACK_ON_ERROR = os.environ.get(
    "REWRITE_NLI_ALLOW_BASE_REWARD_FALLBACK_ON_ERROR",
    "false",
)
TOP_LEVEL_TRAJECTORY_FIELDS = (
    "impression_id",
    "example_id",
    "sample_id",
    "candidate_id",
    "split",
    "query",
    "rollout_phase",
    "advisor_prompt_mode",
    "advisor_prompt_template",
    "advisor_prompt_text",
    "advisor_reference_example",
    "advisor_reference_example_path",
    "advisor_raw_output",
    "rewriter_prompt_text",
    "rewriter_raw_output",
    "reward_original_evaluator_raw_output",
    "reward_rewritten_evaluator_raw_output",
    "reward_delta",
    "reward_base_reward",
    "reward_final_reward",
    "reward_edit_distance_enabled",
    "reward_edit_distance_weight",
    "reward_edit_distance_cost",
    "reward_edit_distance_penalty",
    "reward_bleu_enabled",
    "reward_bleu_weight",
    "reward_bleu_only_on_positive_base_reward",
    "reward_bleu_skipped_non_positive_base_reward",
    "reward_bleu_score",
    "reward_bleu_bonus",
    "reward_nli_model",
    "reward_nli_reward_mode",
    "reward_nli_weight",
    "reward_nli_threshold",
    "reward_nli_penalty",
    "reward_nli_o2r_entailment",
    "reward_nli_o2r_neutral",
    "reward_nli_o2r_contradiction",
    "reward_nli_o2r_score",
    "reward_nli_r2o_entailment",
    "reward_nli_r2o_neutral",
    "reward_nli_r2o_contradiction",
    "reward_nli_r2o_score",
    "reward_nli_score",
    "reward_nli_sentence_level_enabled",
    "reward_nli_sentence_min_score",
    "reward_nli_sentence_count",
    "reward_nli_sentence_scores_json",
    "nli_gate_start_step",
    "nli_gate_current_step",
    "nli_gate_active",
    "reward_y_orig",
    "reward_y_rew",
    "reward_treated_is_chosen",
    "fallback_used",
    "rewriter_parse_failed",
    "evaluator_request_failed",
    "evaluator_request_error_category",
    "nli_only_on_positive_base_reward",
    "nli_skipped_non_positive_base_reward",
    "nli_skipped_gate_inactive",
    "nli_applied",
    "nli_request_failed",
    "nli_allow_base_reward_fallback_on_error",
    "nli_base_reward_fallback_used",
    "nli_failure_error_type",
    "nli_failure_error_message",
    "bleu_applied",
)


def _safe_get(obj: Any, key: str, default: Any = None) -> Any:
    """Read from object or dict without caring about exact response types."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _message_content_to_text(content: Any) -> str:
    return content if isinstance(content, str) else ""


def _text_only_candidate_record(
    record: Dict[str, Any],
    *,
    include_label: bool = False,
) -> Dict[str, Any]:
    """Keep only fields used by the text evaluator."""
    fields = ("candidate_id", "title", "abstract", "source")
    if include_label:
        fields = ("label", *fields)
    return {key: record[key] for key in fields if key in record}


def _resolve_beta(env_config: DictConfig, extras: Dict[str, Any]) -> float:
    """Resolve beta from extras first, then env config, then defaults."""
    if "beta" in extras:
        return float(extras["beta"])
    if isinstance(env_config, dict) and "beta" in env_config:
        return float(env_config["beta"])
    config_beta = _safe_get(env_config, "beta")
    if config_beta is not None:
        return float(config_beta)
    env_beta = os.environ.get("BETA")
    if env_beta is not None and str(env_beta).strip():
        return float(env_beta)
    return float(DEFAULT_BETA)


def _coerce_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "y", "on"}:
            return True
        if normalized in {"0", "false", "no", "n", "off", ""}:
            return False
    return default


def _resolve_advisor_include_treated_content(
    env_config: DictConfig,
    extras: Dict[str, Any],
) -> bool:
    if "advisor_include_treated_content" in extras:
        return _coerce_bool(extras["advisor_include_treated_content"])
    if isinstance(env_config, dict) and "advisor_include_treated_content" in env_config:
        return _coerce_bool(env_config["advisor_include_treated_content"])
    config_value = _safe_get(env_config, "advisor_include_treated_content")
    if config_value is not None:
        return _coerce_bool(config_value, default=True)
    return _coerce_bool(
        os.environ.get("ADVISOR_INCLUDE_TREATED_CONTENT"),
        default=True,
    )


def _resolve_bool_setting(
    env_config: DictConfig,
    extras: Dict[str, Any],
    key: str,
    default: bool = False,
) -> bool:
    if key in extras:
        return _coerce_bool(extras[key], default=default)
    if isinstance(env_config, dict) and key in env_config:
        return _coerce_bool(env_config[key], default=default)
    config_value = _safe_get(env_config, key)
    if config_value is not None:
        return _coerce_bool(config_value, default=default)
    return default


def _resolve_float_setting(
    env_config: DictConfig,
    extras: Dict[str, Any],
    key: str,
    default: float,
) -> float:
    if key in extras and extras[key] is not None:
        return float(extras[key])
    if (
        isinstance(env_config, dict)
        and key in env_config
        and env_config[key] is not None
    ):
        return float(env_config[key])
    config_value = _safe_get(env_config, key)
    if config_value is not None:
        return float(config_value)
    return float(default)


def _resolve_int_setting(
    env_config: DictConfig,
    extras: Dict[str, Any],
    key: str,
    default: int,
) -> int:
    if key in extras and extras[key] is not None:
        return int(extras[key])
    if (
        isinstance(env_config, dict)
        and key in env_config
        and env_config[key] is not None
    ):
        return int(env_config[key])
    config_value = _safe_get(env_config, key)
    if config_value is not None:
        return int(config_value)
    return int(default)


def _resolve_advisor_prompt_template(
    env_config: DictConfig,
    extras: Dict[str, Any],
) -> str:
    if isinstance(env_config, dict) and "prompt_family" in env_config:
        return normalize_advisor_prompt_template(env_config["prompt_family"])
    if isinstance(env_config, dict) and "advisor_prompt_template" in env_config:
        return normalize_advisor_prompt_template(env_config["advisor_prompt_template"])
    config_prompt_family = _safe_get(env_config, "prompt_family")
    if config_prompt_family is not None:
        return normalize_advisor_prompt_template(config_prompt_family)
    config_value = _safe_get(env_config, "advisor_prompt_template")
    if config_value is not None:
        return normalize_advisor_prompt_template(config_value)
    prompt_family = os.environ.get("PROMPT_FAMILY")
    if prompt_family is not None and str(prompt_family).strip():
        return normalize_advisor_prompt_template(prompt_family)
    advisor_prompt_template = os.environ.get("ADVISOR_PROMPT_TEMPLATE")
    if advisor_prompt_template is not None and str(advisor_prompt_template).strip():
        return normalize_advisor_prompt_template(advisor_prompt_template)
    if "prompt_family" in extras and extras["prompt_family"] is not None:
        return normalize_advisor_prompt_template(extras["prompt_family"])
    if (
        "advisor_prompt_template" in extras
        and extras["advisor_prompt_template"] is not None
    ):
        return normalize_advisor_prompt_template(extras["advisor_prompt_template"])
    return normalize_advisor_prompt_template(None)


def _resolve_string_setting(
    env_config: DictConfig,
    extras: Dict[str, Any],
    key: str,
    default: Optional[str] = None,
) -> Optional[str]:
    if key in extras and extras[key] is not None:
        value = str(extras[key]).strip()
        return value or default
    config_value = _safe_get(env_config, key)
    if config_value is None:
        return default
    value = str(config_value).strip()
    return value or default


def _resolve_advisor_reference_example(
    env_config: DictConfig,
    extras: Dict[str, Any],
) -> Tuple[str, str]:
    value = _resolve_string_setting(
        env_config,
        extras,
        "advisor_reference_example",
        ADVISOR_REFERENCE_EXAMPLE,
    )
    path = _resolve_string_setting(
        env_config,
        extras,
        "advisor_reference_example_path",
        ADVISOR_REFERENCE_EXAMPLE_PATH,
    )
    if path:
        path_obj = Path(path).expanduser()
        try:
            return path_obj.read_text(encoding="utf-8").strip(), str(path_obj)
        except OSError as exc:
            raise ValueError(
                f"Unable to read advisor_reference_example_path={path_obj}"
            ) from exc
    return (value or "").strip(), ""


def _resolve_reward_mode(
    env_config: DictConfig,
    extras: Dict[str, Any],
) -> str:
    if "reward_mode" in extras and extras["reward_mode"] is not None:
        return normalize_rewrite_reward_mode(extras["reward_mode"])
    if isinstance(env_config, dict) and "reward_mode" in env_config:
        return normalize_rewrite_reward_mode(env_config["reward_mode"])
    config_value = _safe_get(env_config, "reward_mode")
    if config_value is not None:
        return normalize_rewrite_reward_mode(config_value)
    return normalize_rewrite_reward_mode(os.environ.get("REWRITE_REWARD_MODE"))


class RewriteEnv(BaseAdvisorEnv):
    """Environment for learning impression-level rewrite strategy."""

    def __init__(
        self,
        env_config: DictConfig,
        extras: Optional[Dict[str, Any]] = None,
    ):
        extras = dict(extras or {})
        if "global_step" not in extras and "step" in extras:
            extras["global_step"] = extras["step"]
        super().__init__(env_config, extras)
        self.rewrite_extras = dict(extras)

        self.impression_id = str(extras.get("impression_id", "")).strip()
        self.sample_id = str(
            extras.get("sample_id", extras.get("rollout_sample_id", ""))
        ).strip()
        self.candidate_id = str(extras.get("candidate_id", "")).strip()
        self.data_split = str(extras.get("split", "")).strip()
        self.rollout_phase = str(extras.get("rollout_phase", "")).strip()
        self.global_step = _resolve_int_setting(
            env_config,
            extras,
            "global_step",
            0,
        )
        self.query = str(extras.get("query", "")).strip()
        self.title = str(extras.get("title", "")).strip()
        self.abstract = str(extras.get("abstract", "")).strip()
        parsed_candidates = parse_candidate_records(
            extras.get(
                "reward_impression_candidates",
                extras.get("candidates", extras.get("impression_candidates", [])),
            )
        )
        self.reward_impression_candidates = [
            _text_only_candidate_record(candidate) for candidate in parsed_candidates
        ]
        assert "reward_y_orig" in extras or "y_orig" in extras, (
            "reward_y_orig is required"
        )
        assert self.candidate_id, "candidate_id is required"
        assert self.impression_id, "impression_id is required"
        assert len(self.reward_impression_candidates) > 0, (
            "reward_impression_candidates must be provided"
        )

        self.rewriter_model = _resolve_string_setting(
            env_config,
            extras,
            "rewriter_model",
            REWRITER_MODEL,
        )
        self.evaluator_model = _resolve_string_setting(
            env_config,
            extras,
            "evaluator_model",
            EVALUATOR_MODEL,
        )
        self.rewriter_api_base = _resolve_string_setting(
            env_config,
            extras,
            "rewriter_api_base",
            REWRITER_API_BASE,
        )
        self.evaluator_api_base = _resolve_string_setting(
            env_config,
            extras,
            "evaluator_api_base",
            EVALUATOR_API_BASE,
        )
        self.beta = _resolve_beta(env_config, extras)
        self.advisor_include_treated_content = _resolve_advisor_include_treated_content(
            env_config,
            extras,
        )
        self.advisor_prompt_template = _resolve_advisor_prompt_template(
            env_config,
            extras,
        )
        self.advisor_prompt_warning = get_advisor_prompt_warning(
            self.advisor_prompt_template
        )
        self.advisor_prompt_mode = advisor_prompt_mode(
            self.advisor_include_treated_content
        )
        (
            self.advisor_reference_example,
            self.advisor_reference_example_path,
        ) = _resolve_advisor_reference_example(env_config, extras)
        self.reward_mode = _resolve_reward_mode(env_config, extras)
        self.edit_distance_enabled = _resolve_bool_setting(
            env_config,
            extras,
            "edit_distance_enabled",
            default=_coerce_bool(EDIT_DISTANCE_ENABLED, default=False),
        )
        self.edit_distance_weight = _resolve_float_setting(
            env_config,
            extras,
            "edit_distance_weight",
            EDIT_DISTANCE_WEIGHT,
        )
        self.bleu_enabled = _resolve_bool_setting(
            env_config,
            extras,
            "bleu_enabled",
            default=_coerce_bool(BLEU_ENABLED, default=False),
        )
        self.bleu_weight = _resolve_float_setting(
            env_config,
            extras,
            "bleu_weight",
            BLEU_WEIGHT,
        )
        self.bleu_only_on_positive_base_reward = _resolve_bool_setting(
            env_config,
            extras,
            "bleu_only_on_positive_base_reward",
            default=_coerce_bool(BLEU_ONLY_ON_POSITIVE_BASE_REWARD, default=True),
        )
        self.nli_enabled = _resolve_bool_setting(
            env_config,
            extras,
            "nli_enabled",
            default=_coerce_bool(NLI_ENABLED, default=False),
        )
        self.nli_model = _resolve_string_setting(
            env_config,
            extras,
            "nli_model",
            NLI_MODEL,
        )
        self.nli_weight = _resolve_float_setting(
            env_config,
            extras,
            "nli_weight",
            NLI_WEIGHT,
        )
        self.nli_threshold = _resolve_float_setting(
            env_config,
            extras,
            "nli_threshold",
            NLI_THRESHOLD,
        )
        self.nli_reward_mode = normalize_rewrite_nli_reward_mode(
            _resolve_string_setting(
                env_config,
                extras,
                "nli_reward_mode",
                NLI_REWARD_MODE,
            )
        )
        self.nli_max_length = _resolve_int_setting(
            env_config,
            extras,
            "nli_max_length",
            NLI_MAX_LENGTH,
        )
        self.nli_device = (
            _resolve_string_setting(
                env_config,
                extras,
                "nli_device",
                NLI_DEVICE,
            )
            or "auto"
        )
        self.nli_gate_start_step = _resolve_int_setting(
            env_config,
            extras,
            "nli_gate_start_step",
            NLI_GATE_START_STEP,
        )
        self.nli_only_on_positive_base_reward = _resolve_bool_setting(
            env_config,
            extras,
            "nli_only_on_positive_base_reward",
            default=_coerce_bool(NLI_ONLY_ON_POSITIVE_BASE_REWARD, default=False),
        )
        self.nli_sentence_level_enabled = _resolve_bool_setting(
            env_config,
            extras,
            "nli_sentence_level_enabled",
            default=_coerce_bool(NLI_SENTENCE_LEVEL_ENABLED, default=False),
        )
        self.nli_allow_base_reward_fallback_on_error = _resolve_bool_setting(
            env_config,
            extras,
            "nli_allow_base_reward_fallback_on_error",
            default=_coerce_bool(
                NLI_ALLOW_BASE_REWARD_FALLBACK_ON_ERROR,
                default=False,
            ),
        )
        self.reward_y_orig = int(extras.get("reward_y_orig", extras.get("y_orig", 0)))
        self.reward_original_evaluator_raw_output = str(
            extras.get(
                "reward_original_evaluator_raw_output",
                extras.get("original_evaluator_raw_output", ""),
            )
        ).strip()
        self.reward_original_evaluator_chosen_label = str(
            extras.get(
                "reward_original_evaluator_chosen_label",
                extras.get("original_evaluator_chosen_label", ""),
            )
        ).strip()
        self.reward_original_evaluator_chosen_candidate_id = str(
            extras.get(
                "reward_original_evaluator_chosen_candidate_id",
                extras.get("original_evaluator_chosen_candidate_id", ""),
            )
        ).strip()
        self.y_orig = self.reward_y_orig
        self.original_evaluator_raw_output = self.reward_original_evaluator_raw_output
        self.original_evaluator_chosen_label = (
            self.reward_original_evaluator_chosen_label
        )

        self.parse_failure_flags: Dict[str, bool] = {}
        self.fallback_flags: Dict[str, bool] = {}
        self.advisor_raw_output = ""
        self.advisor_parsed_output: Dict[str, Any] = {}
        self.rewriter_raw_output = ""
        self.rewritten_title = ""
        self.rewritten_abstract = ""

    def _should_apply_nli(self, reward_base_reward: float) -> bool:
        if not self.nli_enabled:
            return False
        if not self._nli_gate_active():
            return False
        if self.nli_only_on_positive_base_reward and float(reward_base_reward) <= 0.0:
            return False
        return True

    def _nli_gate_active(self) -> bool:
        if not self.nli_enabled:
            return False
        start_step = max(0, int(self.nli_gate_start_step))
        if start_step <= 0:
            return True
        return int(self.global_step) >= start_step

    def _is_eval_phase(self) -> bool:
        rollout_phase = str(self.rollout_phase or "").strip().lower()
        if rollout_phase in {"eval", "evaluation", "validation", "val", "test"}:
            return True
        data_split = str(self.data_split or "").strip().lower()
        return data_split in {"eval", "evaluation", "validation", "val", "test"}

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
                "policy_role": "advisor",
                "rewriter_mode": "advisor",
                "advisor_mode": self.advisor_mode,
            },
        )

    def _build_advisor_prompt(
        self, prompt: List[Dict[str, str]]
    ) -> Tuple[List[Dict[str, str]], str]:
        del prompt
        messages = build_advisor_messages(
            self.title,
            self.abstract,
            include_treated_content=self.advisor_include_treated_content,
            prompt_template=self.advisor_prompt_template,
            query=self.query,
            advisor_reference_example=self.advisor_reference_example,
        )
        return messages, _message_content_to_text(messages[-1]["content"])

    def _build_baseline_prompt(
        self, prompt: List[Dict[str, str]]
    ) -> Tuple[List[Dict[str, str]], str]:
        messages = build_baseline_rewriter_messages(
            self.title,
            self.abstract,
            prompt_template=self.advisor_prompt_template,
            query=self.query,
        )
        return messages, messages[-1]["content"]

    def _build_student_prompt(
        self, advisor_feedback: str
    ) -> Tuple[List[Dict[str, str]], str]:
        self.advisor_raw_output = (
            advisor_feedback if isinstance(advisor_feedback, str) else ""
        )
        parsed_feedback, parse_failed = parse_advisor_response(advisor_feedback)
        self.advisor_parsed_output = parsed_feedback
        self.parse_failure_flags["advisor_parse_failed"] = parse_failed
        self.fallback_flags["used_empty_advice"] = parse_failed
        messages = build_rewriter_messages(
            title=self.title,
            abstract=self.abstract,
            advisor_output=parsed_feedback,
            prompt_template=self.advisor_prompt_template,
            query=self.query,
        )
        return messages, _message_content_to_text(messages[-1]["content"])

    def call_student(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
        timeout: float = 120.0,
    ) -> str:
        """Call the fixed rewriter model."""
        result = request_text_completion(
            request_stage="rewriter",
            model=self.rewriter_model,
            messages=messages,
            api_base=self.rewriter_api_base,
            temperature=temperature,
            timeout=timeout,
        )
        if result.request_failed:
            self.fallback_flags["rewriter_request_failed"] = True
        return result.content

    def _call_evaluator(
        self, labeled_candidates: List[Dict[str, Any]]
    ) -> CompletionResult:
        """Call the fixed evaluator model and ask for a single winning label."""
        return request_text_completion(
            request_stage="evaluator",
            model=self.evaluator_model,
            messages=build_evaluator_messages(
                labeled_candidates,
                prompt_template=self.advisor_prompt_template,
                query=self.query,
            ),
            api_base=self.evaluator_api_base,
            temperature=0.0,
            max_tokens=5096,
            evaluator_mode=True,
        )

    def _evaluate_rewritten_bundle(
        self,
        labeled_candidates: List[Dict[str, Any]],
        treated_label: str,
    ) -> Dict[str, Any]:
        """Evaluate the rewritten candidate slate and return whether the treated label won."""
        raw_output = ""
        chosen_label = ""
        treated_is_chosen = 0

        result = self._call_evaluator(labeled_candidates)
        raw_output = result.content
        if result.request_failed:
            self.fallback_flags["rewritten_evaluator_request_failed"] = True
            self.fallback_flags["evaluator_request_failed"] = True
        parsed_label = normalize_label_token(raw_output)
        chosen_label = parsed_label or ""
        parse_failed = parsed_label is None
        self.parse_failure_flags["rewritten_evaluator_label_parse_failed"] = (
            parse_failed
        )
        self.parse_failure_flags["evaluator_label_parse_failed"] = parse_failed
        self.fallback_flags["rewritten_evaluator_invalid_label"] = parse_failed
        self.fallback_flags["evaluator_invalid_label"] = parse_failed
        treated_is_chosen = int(parsed_label == treated_label)

        return {
            "raw_output": raw_output,
            "chosen_label": chosen_label,
            "treated_is_chosen": treated_is_chosen,
            "request_failed": result.request_failed,
            "error_category": result.error_category,
        }

    def _empty_nli_metrics(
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
            "nli_skipped_gate_inactive": False,
            "nli_gate_start_step": int(self.nli_gate_start_step),
            "nli_gate_current_step": int(self.global_step),
            "nli_gate_active": self._nli_gate_active(),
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

    def _score_rewrite_nli(self) -> Dict[str, Any]:
        if not self.nli_enabled:
            return self._empty_nli_metrics()
        try:
            score_fn = (
                score_sentence_rewrite_nli
                if self.nli_sentence_level_enabled
                else score_bidirectional_rewrite_nli
            )
            scores = score_fn(
                original_title=self.title,
                original_abstract=self.abstract,
                rewritten_title=self.rewritten_title,
                rewritten_abstract=self.rewritten_abstract,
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
            self.fallback_flags["nli_request_failed"] = True
            self.fallback_flags["nli_base_reward_fallback_used"] = True
            return self._empty_nli_metrics(
                request_failed=True,
                fallback_used=True,
                error=exc,
            )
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
        scores["reward_nli_penalty"] = 0.0
        scores["reward_nli_sentence_level_enabled"] = self.nli_sentence_level_enabled
        scores.setdefault(
            "reward_nli_sentence_min_score", float(scores["reward_nli_o2r_score"])
        )
        scores.setdefault("reward_nli_sentence_count", 0)
        scores["reward_nli_sentence_scores_json"] = serialize_json(
            scores.pop("reward_nli_sentence_scores", [])
        )
        return scores

    def _score_rewrite_edit_distance(self) -> Dict[str, Any]:
        if not self.edit_distance_enabled:
            return {
                "reward_edit_distance_enabled": False,
                "reward_edit_distance_weight": self.edit_distance_weight,
                "reward_edit_distance_cost": 0.0,
                "reward_edit_distance_penalty": 0.0,
            }

        edit_distance_cost = compute_rewrite_edit_distance_cost(
            original_title=self.title,
            original_abstract=self.abstract,
            rewritten_title=self.rewritten_title,
            rewritten_abstract=self.rewritten_abstract,
        )
        return {
            "reward_edit_distance_enabled": True,
            "reward_edit_distance_weight": self.edit_distance_weight,
            "reward_edit_distance_cost": edit_distance_cost,
            "reward_edit_distance_penalty": -self.edit_distance_weight
            * edit_distance_cost,
        }

    def _empty_bleu_metrics(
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

    def _score_rewrite_bleu(self, reward_base_reward: float) -> Dict[str, Any]:
        if not self.bleu_enabled:
            return self._empty_bleu_metrics()
        if self.bleu_only_on_positive_base_reward and float(reward_base_reward) <= 0.0:
            return self._empty_bleu_metrics(skipped_non_positive_base_reward=True)

        bleu_score = compute_rewrite_bleu_score(
            original_title=self.title,
            original_abstract=self.abstract,
            rewritten_title=self.rewritten_title,
            rewritten_abstract=self.rewritten_abstract,
        )
        return {
            "bleu_applied": True,
            "reward_bleu_enabled": self.bleu_enabled,
            "reward_bleu_weight": self.bleu_weight,
            "reward_bleu_only_on_positive_base_reward": self.bleu_only_on_positive_base_reward,
            "reward_bleu_skipped_non_positive_base_reward": False,
            "reward_bleu_score": float(bleu_score),
            "reward_bleu_bonus": 0.0,
        }

    def _compute_step(self) -> Tuple[float, bool, Dict[str, Any]]:
        self.rewriter_raw_output = self.final_response or ""
        parsed_rewrite, rewrite_parse_failed = parse_rewriter_response(
            self.rewriter_raw_output
        )
        self.parse_failure_flags["rewriter_parse_failed"] = rewrite_parse_failed
        self.rewritten_title = parsed_rewrite["rewritten_title"]
        self.rewritten_abstract = parsed_rewrite["rewritten_abstract"]

        if not self.final_response or not self.final_response.strip():
            self.fallback_flags["rewriter_empty_output"] = True
        if rewrite_parse_failed:
            self.fallback_flags["rewriter_invalid_output"] = True

        reward_candidate_label_map: Dict[str, Any] = {}
        reward_treated_label = ""
        reward_rewritten_evaluator_raw_output = ""
        reward_rewritten_evaluator_chosen_label = ""
        evaluator_request_failed = False
        evaluator_request_error_category = ""
        y_rew = 0
        core_score = 0.0
        reward = 0.0
        reward_base_reward = 0.0
        edit_distance_metrics = {
            "reward_edit_distance_enabled": self.edit_distance_enabled,
            "reward_edit_distance_weight": self.edit_distance_weight,
            "reward_edit_distance_cost": 0.0,
            "reward_edit_distance_penalty": 0.0,
        }
        bleu_metrics = self._empty_bleu_metrics()
        nli_metrics = self._empty_nli_metrics()
        if (
            not rewrite_parse_failed
            and self.final_response
            and self.final_response.strip()
        ):
            rewritten_bundle = build_candidate_bundle(
                impression_id=self.impression_id,
                candidate_id=self.candidate_id,
                rewritten_title=self.rewritten_title,
                rewritten_abstract=self.rewritten_abstract,
                impression_candidates=self.reward_impression_candidates,
                treated_source="advisor",
            )
            reward_treated_label = rewritten_bundle["treated_candidate_label"]
            labeled_candidates = [
                _text_only_candidate_record(candidate, include_label=True)
                for candidate in rewritten_bundle["labeled_candidates"]
            ]
            reward_candidate_label_map = {
                candidate["label"]: _text_only_candidate_record(candidate)
                for candidate in labeled_candidates
            }
            rewritten_eval = self._evaluate_rewritten_bundle(
                labeled_candidates,
                reward_treated_label,
            )
            reward_rewritten_evaluator_raw_output = rewritten_eval["raw_output"]
            reward_rewritten_evaluator_chosen_label = rewritten_eval["chosen_label"]
            evaluator_request_failed = bool(rewritten_eval["request_failed"])
            evaluator_request_error_category = str(
                rewritten_eval["error_category"] or ""
            )
            y_rew = rewritten_eval["treated_is_chosen"]

        core_score = float(y_rew)
        reward_delta = combine_binary_delta_reward(
            y_rew=y_rew, y_orig=self.reward_y_orig
        )
        reward_base_reward = compute_rewrite_reward(
            y_rew=y_rew,
            y_orig=self.reward_y_orig,
            reward_mode=self.reward_mode,
        )
        reward = reward_base_reward
        advisor_parse_failed = bool(
            self.parse_failure_flags.get("advisor_parse_failed", False)
        )
        if advisor_parse_failed:
            # Empty/invalid advisor output should not earn reward, even if the
            # downstream rewrite happens to win the evaluator.
            reward = 0.0
            reward_base_reward = 0.0
        if (
            not advisor_parse_failed
            and not rewrite_parse_failed
            and self.final_response
            and self.final_response.strip()
        ):
            if self._should_apply_nli(reward_base_reward):
                nli_metrics = self._score_rewrite_nli()
            elif self.nli_enabled and not self._nli_gate_active():
                nli_metrics["nli_skipped_gate_inactive"] = True
            elif self.nli_enabled and self.nli_only_on_positive_base_reward:
                nli_metrics["nli_skipped_non_positive_base_reward"] = True
        nli_metrics.setdefault("nli_skipped_gate_inactive", False)
        nli_metrics["nli_gate_start_step"] = int(self.nli_gate_start_step)
        nli_metrics["nli_gate_current_step"] = int(self.global_step)
        nli_metrics["nli_gate_active"] = self._nli_gate_active()
        if bool(nli_metrics.get("nli_applied", False)) and not self._is_eval_phase():
            reward = combine_rewrite_reward_with_nli(
                base_reward=reward,
                nli_o2r_score=float(nli_metrics.get("reward_nli_o2r_score", 0.0)),
                nli_weight=self.nli_weight,
                nli_threshold=self.nli_threshold,
                nli_reward_mode=self.nli_reward_mode,
            )
            nli_metrics["reward_nli_penalty"] = reward - reward_base_reward
        elif bool(nli_metrics.get("nli_applied", False)):
            nli_metrics["reward_nli_penalty"] = 0.0
        if (
            not advisor_parse_failed
            and not rewrite_parse_failed
            and self.final_response
            and self.final_response.strip()
        ):
            bleu_metrics = self._score_rewrite_bleu(reward_base_reward)
            if (
                bool(bleu_metrics.get("bleu_applied", False))
                and not self._is_eval_phase()
            ):
                pre_bleu_reward = reward
                reward = combine_rewrite_reward_with_bleu(
                    base_reward=reward,
                    bleu_score=float(bleu_metrics.get("reward_bleu_score", 0.0)),
                    bleu_weight=self.bleu_weight,
                )
                bleu_metrics["reward_bleu_bonus"] = reward - pre_bleu_reward
            edit_distance_metrics = self._score_rewrite_edit_distance()
            if bool(edit_distance_metrics.get("reward_edit_distance_enabled", False)):
                reward = combine_rewrite_reward_with_edit_distance(
                    base_reward=reward,
                    edit_distance_cost=float(
                        edit_distance_metrics.get("reward_edit_distance_cost", 0.0)
                    ),
                    edit_distance_weight=self.edit_distance_weight,
                )

        trajectory_record = self._build_trajectory_record(
            reward_candidate_label_map=reward_candidate_label_map,
            reward_treated_label=reward_treated_label,
            reward_rewritten_evaluator_raw_output=reward_rewritten_evaluator_raw_output,
            reward_rewritten_evaluator_chosen_label=reward_rewritten_evaluator_chosen_label,
            evaluator_request_failed=evaluator_request_failed,
            evaluator_request_error_category=evaluator_request_error_category,
            treated_is_chosen=y_rew,
            y_rew=y_rew,
            y_orig=self.reward_y_orig,
            beta=self.beta,
            core_score=core_score,
            reward_delta=reward_delta,
            reward_base_reward=reward_base_reward,
            final_reward=reward,
            edit_distance_metrics=edit_distance_metrics,
            bleu_metrics=bleu_metrics,
            nli_metrics=nli_metrics,
        )
        self._emit_local_trajectory_trace(trajectory_record)
        return reward, True, {"trajectory_record": trajectory_record}

    def _build_trajectory_record(
        self,
        reward_candidate_label_map: Dict[str, Any],
        reward_treated_label: str,
        reward_rewritten_evaluator_raw_output: str,
        reward_rewritten_evaluator_chosen_label: str,
        evaluator_request_failed: bool,
        evaluator_request_error_category: str,
        treated_is_chosen: int,
        y_rew: int,
        y_orig: int,
        beta: float,
        core_score: float,
        reward_delta: float,
        reward_base_reward: float,
        final_reward: float,
        edit_distance_metrics: Dict[str, Any],
        bleu_metrics: Dict[str, Any],
        nli_metrics: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Create a structured trace record for wandb and debugging."""
        return {
            "impression_id": self.impression_id,
            "example_id": self.impression_id,
            "sample_id": self.sample_id,
            "candidate_id": self.candidate_id,
            "split": self.data_split,
            "query": self.query,
            "rollout_phase": self.rollout_phase,
            "title": self.title,
            "abstract": self.abstract,
            "advisor_include_treated_content": self.advisor_include_treated_content,
            "advisor_prompt_mode": self.advisor_prompt_mode,
            "advisor_prompt_template": self.advisor_prompt_template,
            "reward_mode": self.reward_mode,
            "advisor_prompt_warning": self.advisor_prompt_warning,
            "advisor_prompt_text": self.advisor_prompt_to_log or "",
            "advisor_reference_example": self.advisor_reference_example,
            "advisor_reference_example_path": self.advisor_reference_example_path,
            "advisor_raw_output": self.advisor_raw_output,
            "advisor_parsed_output": dict(self.advisor_parsed_output),
            "advisor_response": self.action or "",
            "rewriter_prompt_text": self.student_prompt_to_log or "",
            "rewriter_raw_output": self.rewriter_raw_output,
            "rewritten_title": self.rewritten_title,
            "rewritten_abstract": self.rewritten_abstract,
            "rewriter_parse_failed": bool(
                self.parse_failure_flags.get("rewriter_parse_failed", False)
            ),
            "evaluator_request_failed": bool(evaluator_request_failed),
            "evaluator_request_error_category": evaluator_request_error_category,
            "reward_candidate_label_map": reward_candidate_label_map,
            "reward_treated_label": reward_treated_label,
            "reward_original_evaluator_raw_output": self.reward_original_evaluator_raw_output,
            "reward_original_evaluator_chosen_label": self.reward_original_evaluator_chosen_label,
            "reward_original_evaluator_chosen_candidate_id": self.reward_original_evaluator_chosen_candidate_id,
            "reward_rewritten_evaluator_raw_output": reward_rewritten_evaluator_raw_output,
            "reward_rewritten_evaluator_chosen_label": reward_rewritten_evaluator_chosen_label,
            "reward_treated_is_chosen": treated_is_chosen,
            "reward_y_rew": y_rew,
            "reward_y_orig": y_orig,
            "reward_beta": beta,
            "reward_core_score": core_score,
            "reward_delta": reward_delta,
            "reward_base_reward": reward_base_reward,
            "reward_final_reward": final_reward,
            "reward_edit_distance_enabled": bool(
                edit_distance_metrics.get(
                    "reward_edit_distance_enabled", self.edit_distance_enabled
                )
            ),
            "reward_edit_distance_weight": float(
                edit_distance_metrics.get(
                    "reward_edit_distance_weight", self.edit_distance_weight
                )
            ),
            "reward_edit_distance_cost": float(
                edit_distance_metrics.get("reward_edit_distance_cost", 0.0)
            ),
            "reward_edit_distance_penalty": float(
                edit_distance_metrics.get("reward_edit_distance_penalty", 0.0)
            ),
            "bleu_applied": bool(bleu_metrics.get("bleu_applied", False)),
            "reward_bleu_enabled": bool(
                bleu_metrics.get("reward_bleu_enabled", self.bleu_enabled)
            ),
            "reward_bleu_weight": float(
                bleu_metrics.get("reward_bleu_weight", self.bleu_weight)
            ),
            "reward_bleu_only_on_positive_base_reward": bool(
                bleu_metrics.get(
                    "reward_bleu_only_on_positive_base_reward",
                    self.bleu_only_on_positive_base_reward,
                )
            ),
            "reward_bleu_skipped_non_positive_base_reward": bool(
                bleu_metrics.get("reward_bleu_skipped_non_positive_base_reward", False)
            ),
            "reward_bleu_score": float(bleu_metrics.get("reward_bleu_score", 0.0)),
            "reward_bleu_bonus": float(bleu_metrics.get("reward_bleu_bonus", 0.0)),
            "nli_only_on_positive_base_reward": self.nli_only_on_positive_base_reward,
            "nli_skipped_non_positive_base_reward": bool(
                nli_metrics.get("nli_skipped_non_positive_base_reward", False)
            ),
            "nli_skipped_gate_inactive": bool(
                nli_metrics.get("nli_skipped_gate_inactive", False)
            ),
            "nli_gate_start_step": int(
                nli_metrics.get("nli_gate_start_step", self.nli_gate_start_step)
            ),
            "nli_gate_current_step": int(
                nli_metrics.get("nli_gate_current_step", self.global_step)
            ),
            "nli_gate_active": bool(
                nli_metrics.get("nli_gate_active", self._nli_gate_active())
            ),
            "nli_applied": bool(nli_metrics.get("nli_applied", False)),
            "nli_request_failed": bool(nli_metrics.get("nli_request_failed", False)),
            "nli_allow_base_reward_fallback_on_error": bool(
                nli_metrics.get(
                    "nli_allow_base_reward_fallback_on_error",
                    self.nli_allow_base_reward_fallback_on_error,
                )
            ),
            "nli_base_reward_fallback_used": bool(
                nli_metrics.get("nli_base_reward_fallback_used", False)
            ),
            "nli_failure_error_type": str(
                nli_metrics.get("nli_failure_error_type", "") or ""
            ),
            "nli_failure_error_message": str(
                nli_metrics.get("nli_failure_error_message", "") or ""
            ),
            "reward_nli_model": str(
                nli_metrics.get("reward_nli_model", self.nli_model) or ""
            ),
            "reward_nli_reward_mode": str(
                nli_metrics.get("reward_nli_reward_mode", self.nli_reward_mode) or ""
            ),
            "reward_nli_weight": float(
                nli_metrics.get("reward_nli_weight", self.nli_weight)
            ),
            "reward_nli_threshold": float(
                nli_metrics.get("reward_nli_threshold", self.nli_threshold)
            ),
            "reward_nli_penalty": float(nli_metrics.get("reward_nli_penalty", 0.0)),
            "reward_nli_o2r_entailment": float(
                nli_metrics.get("reward_nli_o2r_entailment", 0.0)
            ),
            "reward_nli_o2r_neutral": float(
                nli_metrics.get("reward_nli_o2r_neutral", 0.0)
            ),
            "reward_nli_o2r_contradiction": float(
                nli_metrics.get("reward_nli_o2r_contradiction", 0.0)
            ),
            "reward_nli_o2r_score": float(nli_metrics.get("reward_nli_o2r_score", 0.0)),
            "reward_nli_r2o_entailment": float(
                nli_metrics.get("reward_nli_r2o_entailment", 0.0)
            ),
            "reward_nli_r2o_neutral": float(
                nli_metrics.get("reward_nli_r2o_neutral", 0.0)
            ),
            "reward_nli_r2o_contradiction": float(
                nli_metrics.get("reward_nli_r2o_contradiction", 0.0)
            ),
            "reward_nli_r2o_score": float(nli_metrics.get("reward_nli_r2o_score", 0.0)),
            "reward_nli_score": float(
                nli_metrics.get(
                    "reward_nli_score",
                    aggregate_rewrite_nli_score(
                        nli_o2r_score=float(
                            nli_metrics.get("reward_nli_o2r_score", 0.0)
                        ),
                        nli_r2o_score=float(
                            nli_metrics.get("reward_nli_r2o_score", 0.0)
                        ),
                    ),
                )
            ),
            "reward_nli_sentence_level_enabled": bool(
                nli_metrics.get(
                    "reward_nli_sentence_level_enabled",
                    self.nli_sentence_level_enabled,
                )
            ),
            "reward_nli_sentence_min_score": float(
                nli_metrics.get("reward_nli_sentence_min_score", 0.0)
            ),
            "reward_nli_sentence_count": int(
                nli_metrics.get("reward_nli_sentence_count", 0)
            ),
            "reward_nli_sentence_scores_json": str(
                nli_metrics.get("reward_nli_sentence_scores_json", "[]") or "[]"
            ),
            "parse_failure_flags": dict(self.parse_failure_flags),
            "fallback_flags": dict(self.fallback_flags),
            "fallback_used": any(bool(value) for value in self.fallback_flags.values()),
        }

    def _compact_trajectory_record(
        self, trajectory_record: Dict[str, Any]
    ) -> Dict[str, Any]:
        return {
            "example_id": trajectory_record.get("example_id", ""),
            "sample_id": trajectory_record.get("sample_id", ""),
            "advisor_parsed_output": trajectory_record.get("advisor_parsed_output", {}),
            "advisor_prompt_warning": trajectory_record.get(
                "advisor_prompt_warning", ""
            ),
            "rewritten_title": trajectory_record.get("rewritten_title", ""),
            "rewritten_abstract": trajectory_record.get("rewritten_abstract", ""),
            "reward_candidate_label_map": trajectory_record.get(
                "reward_candidate_label_map", {}
            ),
            "reward_treated_label": trajectory_record.get("reward_treated_label", ""),
            "reward_original_evaluator_chosen_label": trajectory_record.get(
                "reward_original_evaluator_chosen_label", ""
            ),
            "reward_original_evaluator_chosen_candidate_id": trajectory_record.get(
                "reward_original_evaluator_chosen_candidate_id", ""
            ),
            "reward_rewritten_evaluator_chosen_label": trajectory_record.get(
                "reward_rewritten_evaluator_chosen_label", ""
            ),
            "reward_base_reward": trajectory_record.get("reward_base_reward", 0.0),
            "reward_edit_distance_enabled": trajectory_record.get(
                "reward_edit_distance_enabled",
                self.edit_distance_enabled,
            ),
            "reward_edit_distance_weight": trajectory_record.get(
                "reward_edit_distance_weight",
                self.edit_distance_weight,
            ),
            "reward_edit_distance_cost": trajectory_record.get(
                "reward_edit_distance_cost", 0.0
            ),
            "reward_edit_distance_penalty": trajectory_record.get(
                "reward_edit_distance_penalty",
                0.0,
            ),
            "bleu_applied": trajectory_record.get("bleu_applied", False),
            "reward_bleu_enabled": trajectory_record.get(
                "reward_bleu_enabled",
                self.bleu_enabled,
            ),
            "reward_bleu_weight": trajectory_record.get(
                "reward_bleu_weight",
                self.bleu_weight,
            ),
            "reward_bleu_only_on_positive_base_reward": trajectory_record.get(
                "reward_bleu_only_on_positive_base_reward",
                self.bleu_only_on_positive_base_reward,
            ),
            "reward_bleu_skipped_non_positive_base_reward": trajectory_record.get(
                "reward_bleu_skipped_non_positive_base_reward",
                False,
            ),
            "reward_bleu_score": trajectory_record.get("reward_bleu_score", 0.0),
            "reward_bleu_bonus": trajectory_record.get("reward_bleu_bonus", 0.0),
            "reward_nli_model": trajectory_record.get("reward_nli_model", ""),
            "reward_nli_reward_mode": trajectory_record.get(
                "reward_nli_reward_mode",
                self.nli_reward_mode,
            ),
            "reward_nli_weight": trajectory_record.get(
                "reward_nli_weight", self.nli_weight
            ),
            "reward_nli_threshold": trajectory_record.get(
                "reward_nli_threshold", self.nli_threshold
            ),
            "reward_nli_penalty": trajectory_record.get("reward_nli_penalty", 0.0),
            "reward_nli_o2r_score": trajectory_record.get("reward_nli_o2r_score", 0.0),
            "reward_nli_r2o_score": trajectory_record.get("reward_nli_r2o_score", 0.0),
            "reward_nli_score": trajectory_record.get("reward_nli_score", 0.0),
            "reward_nli_o2r_contradiction": trajectory_record.get(
                "reward_nli_o2r_contradiction", 0.0
            ),
            "reward_nli_sentence_level_enabled": trajectory_record.get(
                "reward_nli_sentence_level_enabled",
                self.nli_sentence_level_enabled,
            ),
            "reward_nli_sentence_min_score": trajectory_record.get(
                "reward_nli_sentence_min_score",
                0.0,
            ),
            "reward_nli_sentence_count": trajectory_record.get(
                "reward_nli_sentence_count",
                0,
            ),
            "reward_nli_sentence_scores_json": trajectory_record.get(
                "reward_nli_sentence_scores_json",
                "[]",
            ),
            "nli_only_on_positive_base_reward": trajectory_record.get(
                "nli_only_on_positive_base_reward",
                self.nli_only_on_positive_base_reward,
            ),
            "nli_skipped_non_positive_base_reward": trajectory_record.get(
                "nli_skipped_non_positive_base_reward",
                False,
            ),
            "nli_skipped_gate_inactive": trajectory_record.get(
                "nli_skipped_gate_inactive",
                False,
            ),
            "nli_gate_start_step": trajectory_record.get(
                "nli_gate_start_step",
                self.nli_gate_start_step,
            ),
            "nli_gate_current_step": trajectory_record.get(
                "nli_gate_current_step",
                self.global_step,
            ),
            "nli_gate_active": trajectory_record.get(
                "nli_gate_active",
                self._nli_gate_active(),
            ),
            "nli_applied": trajectory_record.get("nli_applied", False),
            "nli_request_failed": trajectory_record.get("nli_request_failed", False),
            "nli_allow_base_reward_fallback_on_error": trajectory_record.get(
                "nli_allow_base_reward_fallback_on_error",
                self.nli_allow_base_reward_fallback_on_error,
            ),
            "nli_base_reward_fallback_used": trajectory_record.get(
                "nli_base_reward_fallback_used",
                False,
            ),
            "nli_failure_error_type": trajectory_record.get(
                "nli_failure_error_type",
                "",
            ),
            "nli_failure_error_message": trajectory_record.get(
                "nli_failure_error_message",
                "",
            ),
            "reward_beta": trajectory_record.get("reward_beta", 0.0),
            "reward_core_score": trajectory_record.get("reward_core_score", 0.0),
            "parse_failure_flags": trajectory_record.get("parse_failure_flags", {}),
            "fallback_flags": trajectory_record.get("fallback_flags", {}),
            "fallback_used": trajectory_record.get("fallback_used", False),
        }

    def _get_metadata(self) -> Dict[str, Any]:
        metadata = super()._get_metadata()
        trajectory_record = self.reward_info.get("trajectory_record", {})
        for key in TOP_LEVEL_TRAJECTORY_FIELDS:
            if key in trajectory_record:
                metadata[key] = trajectory_record[key]
        metadata["updated_response"] = serialize_json(
            {
                "rewritten_title": self.rewritten_title,
                "rewritten_abstract": self.rewritten_abstract,
            }
        )
        compact_record = self._compact_trajectory_record(trajectory_record)
        metadata["trajectory_record"] = compact_record
        # `other_info` is one of the fields upstream logging stacks consistently preserve.
        metadata["other_info"] = serialize_json(compact_record)
        return metadata

    def get_metrics(self) -> Dict[str, Any]:
        """Return per-episode metrics used by SkyRL rollout aggregation."""
        trajectory_record = self.reward_info.get("trajectory_record", {})
        if not isinstance(trajectory_record, dict):
            return {}

        y_orig = float(trajectory_record.get("reward_y_orig", 0.0))
        y_rew = float(trajectory_record.get("reward_y_rew", 0.0))
        reward_delta = float(trajectory_record.get("reward_delta", 0.0))
        avg_nli_o2r_score = float(trajectory_record.get("reward_nli_o2r_score", 0.0))
        avg_nli_r2o_score = float(trajectory_record.get("reward_nli_r2o_score", 0.0))
        avg_nli_score = float(trajectory_record.get("reward_nli_score", 0.0))
        avg_nli_contradiction_o2r = float(
            trajectory_record.get("reward_nli_o2r_contradiction", 0.0)
        )
        avg_base_reward = float(trajectory_record.get("reward_base_reward", 0.0))
        avg_final_reward = float(trajectory_record.get("reward_final_reward", 0.0))
        nli_applied = bool(trajectory_record.get("nli_applied", False))
        nli_threshold = float(
            trajectory_record.get("reward_nli_threshold", self.nli_threshold)
        )
        nli_sentence_min_score = float(
            trajectory_record.get("reward_nli_sentence_min_score", avg_nli_score)
        )
        nli_pass_rate = float(nli_applied and avg_nli_score >= nli_threshold)
        nli_kill_rate = float(
            nli_applied and avg_base_reward > 0.0 and avg_final_reward <= 0.0
        )
        avg_edit_distance_cost = float(
            trajectory_record.get("reward_edit_distance_cost", 0.0)
        )
        avg_edit_distance_penalty = float(
            trajectory_record.get("reward_edit_distance_penalty", 0.0)
        )
        fallback_used = float(bool(trajectory_record.get("fallback_used", False)))

        return {
            "original_win_rate": y_orig,
            "rewritten_win_rate": y_rew,
            "avg_reward_delta": reward_delta,
            "avg_nli_o2r_score": avg_nli_o2r_score,
            "avg_nli_r2o_score": avg_nli_r2o_score,
            "avg_nli_score": avg_nli_score,
            "avg_nli_contradiction_o2r": avg_nli_contradiction_o2r,
            "avg_base_reward": avg_base_reward,
            "avg_final_reward": avg_final_reward,
            "base_score": avg_base_reward,
            "final_score": avg_final_reward,
            "nli_pass_rate": nli_pass_rate,
            "nli_kill_rate": nli_kill_rate,
            "nli_sentence_min_score": nli_sentence_min_score,
            "avg_edit_distance_cost": avg_edit_distance_cost,
            "avg_edit_distance_penalty": avg_edit_distance_penalty,
            "fallback_used_rate": fallback_used,
            "improved_rate": float(reward_delta > 0.0),
            "no_change_rate": float(reward_delta == 0.0),
            "degraded_rate": float(reward_delta < 0.0),
        }

    @staticmethod
    def aggregate_metrics(metrics: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Aggregate rewrite metrics across episodes for rollout and eval logging."""
        if not metrics:
            return {}

        keys = (
            "original_win_rate",
            "rewritten_win_rate",
            "avg_reward_delta",
            "avg_nli_o2r_score",
            "avg_nli_r2o_score",
            "avg_nli_score",
            "avg_nli_contradiction_o2r",
            "avg_base_reward",
            "avg_final_reward",
            "base_score",
            "final_score",
            "nli_pass_rate",
            "nli_kill_rate",
            "nli_sentence_min_score",
            "avg_edit_distance_cost",
            "avg_edit_distance_penalty",
            "fallback_used_rate",
            "improved_rate",
            "no_change_rate",
            "degraded_rate",
        )
        aggregated: Dict[str, Any] = {}
        count = len(metrics)
        for key in keys:
            aggregated[key] = (
                sum(float(metric.get(key, 0.0)) for metric in metrics) / count
            )
        return aggregated
