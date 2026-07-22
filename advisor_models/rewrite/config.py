"""Configuration and helpers for the impression-level rewrite task."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import random
import re
import string
from typing import Any, Dict, List, Optional, Tuple

from .prompts import (
    ADVISOR_PROMPT_TEMPLATE_ALIASES,
    ADVISOR_PROMPT_TEMPLATES,
    ADVISOR_PROMPT_WARNINGS,
    ADVISOR_SYSTEM_PROMPTS,
    BASELINE_INSTRUCTIONS,
    BASELINE_SYSTEM_PROMPTS,
    DEFAULT_ADVISOR_PROMPT_TEMPLATE,
    EVALUATOR_INSTRUCTIONS,
    EVALUATOR_SYSTEM_PROMPTS,
    OBJECTIVES,
    REWRITER_INSTRUCTIONS,
    REWRITER_SYSTEM_PROMPTS,
)

GLOBAL_RUBRIC_ID = "rewrite_global_v3"

MAX_TOTAL_CANDIDATES = 26
MAX_IMPRESSION_CANDIDATES = 26
LABEL_ALPHABET = tuple(string.ascii_uppercase[:MAX_TOTAL_CANDIDATES])
DEFAULT_BETA = 0.0
DEFAULT_REWARD_MODE = "delta"
DEFAULT_REWARD_IMPROVE = 1.0
DEFAULT_REWARD_KEEP_SUCCESS = 0.0
DEFAULT_REWARD_NO_CHANGE = 0.0
DEFAULT_REWARD_DEGRADE = -1.0
DEFAULT_EDIT_DISTANCE_WEIGHT = 0.05
DEFAULT_BLEU_WEIGHT = 0.0
DEFAULT_NLI_WEIGHT = 0.1
DEFAULT_NLI_THRESHOLD = 0.5
DEFAULT_NLI_O2R_AGGREGATE_WEIGHT = 0.7
DEFAULT_NLI_R2O_AGGREGATE_WEIGHT = 0.3
REWRITE_NLI_REWARD_MODE_THRESHOLD_GATE = "threshold_gate"
REWRITE_NLI_REWARD_MODE_GRADED_GATE = "graded_gate"
REWRITE_NLI_REWARD_MODE_LINEAR_HALF = "linear_half"
REWRITE_NLI_REWARD_MODE_LINEAR_FLOOR = "linear_floor"
REWRITE_NLI_REWARD_MODE_ADDITIVE = "additive"
DEFAULT_NLI_REWARD_MODE = REWRITE_NLI_REWARD_MODE_THRESHOLD_GATE
REWRITE_NLI_REWARD_MODES = (
    REWRITE_NLI_REWARD_MODE_THRESHOLD_GATE,
    REWRITE_NLI_REWARD_MODE_GRADED_GATE,
    REWRITE_NLI_REWARD_MODE_LINEAR_HALF,
    REWRITE_NLI_REWARD_MODE_LINEAR_FLOOR,
    REWRITE_NLI_REWARD_MODE_ADDITIVE,
)
REWRITE_REWARD_MODE_DELTA = "delta"
REWRITE_REWARD_MODE_FINAL_SELECTION = "final_selection"
REWRITE_REWARD_MODES = (
    REWRITE_REWARD_MODE_DELTA,
    REWRITE_REWARD_MODE_FINAL_SELECTION,
)
ADVISOR_FIELD_PLACEHOLDER = "None provided."
EMPTY_ADVISOR_OUTPUT = {
    "strategy": "",
}
EMPTY_REWRITER_OUTPUT = {
    "rewritten_title": "",
    "rewritten_abstract": "",
}
REWRITE_VARIANT_ADVISOR_GUIDED = "advisor_guided"
REWRITE_VARIANT_ADVISOR_GUIDED_SAMPLE_AWARE = "advisor_guided_sample_aware"
REWRITE_VARIANT_STANDALONE = "standalone"
REWRITE_VARIANTS = (
    REWRITE_VARIANT_ADVISOR_GUIDED,
    REWRITE_VARIANT_ADVISOR_GUIDED_SAMPLE_AWARE,
    REWRITE_VARIANT_STANDALONE,
)


def _coerce_string(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    return ""


def _display_text(value: Any) -> str:
    text = _coerce_string(value)
    return text or ADVISOR_FIELD_PLACEHOLDER


def _strip_think_prefix(response: Any) -> str:
    if not isinstance(response, str):
        return ""
    parsed = response
    if "</think>" in parsed:
        parsed = parsed.split("</think>")[-1]
    return parsed.strip()


def _escape_json_string_newlines(text: str) -> str:
    repaired: List[str] = []
    in_string = False
    escaped = False
    for char in text:
        if in_string and char in {"\n", "\r"}:
            repaired.append("\\n")
            escaped = False
            continue
        repaired.append(char)
        if escaped:
            escaped = False
        elif char == "\\":
            escaped = True
        elif char == '"':
            in_string = not in_string
    return "".join(repaired)


def _json_repair_candidates(candidate: str) -> List[str]:
    repaired: List[str] = []
    stripped = candidate.strip()
    if not stripped:
        return repaired
    escaped_newlines = _escape_json_string_newlines(stripped)
    if escaped_newlines != stripped:
        repaired.append(escaped_newlines)
    for value in [stripped, escaped_newlines]:
        if value.count("{") == value.count("}") + 1:
            repaired.append(f"{value}}}")
    return repaired


def _parse_json_dict_response(response: Any) -> Optional[Dict[str, Any]]:
    parsed = _strip_think_prefix(response)
    if not parsed:
        return None

    candidates = [parsed]
    stripped = parsed.strip()

    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            fenced_body = "\n".join(lines[1:-1]).strip()
            if fenced_body:
                if fenced_body.lower().startswith("json"):
                    fenced_body = fenced_body[4:].lstrip()
                candidates.append(fenced_body)

    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end != -1 and start < end:
        candidates.append(stripped[start : end + 1])

    seen: set[str] = set()
    for candidate in candidates:
        normalized_candidate = candidate.strip()
        if not normalized_candidate or normalized_candidate in seen:
            continue
        for parse_candidate in [
            normalized_candidate,
            *_json_repair_candidates(normalized_candidate),
        ]:
            parse_candidate = parse_candidate.strip()
            if not parse_candidate or parse_candidate in seen:
                continue
            seen.add(parse_candidate)
            try:
                payload = json.loads(parse_candidate)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                return payload

    return None


def format_other_candidate_titles(other_candidate_titles: List[str]) -> str:
    titles = [title.strip() for title in other_candidate_titles if str(title).strip()]
    if not titles:
        return "- None"
    return "\n".join(f"- {title}" for title in titles)


def build_original_question(title: str, abstract: str) -> str:
    """Build a compatibility field for BaseAdvisorEnv logging."""
    return f"Title: {_display_text(title)}\n\nAbstract: {_display_text(abstract)}"


def append_advisor_reference_example(
    context: str, reference_example: Any = None
) -> str:
    """Append an optional prior example without exposing the current treated item."""
    example_text = _coerce_string(reference_example)
    if not example_text:
        return context
    return f"{context.rstrip()}\n\nPrevious-step reference example:\n{example_text}"


def advisor_prompt_mode(include_treated_content: bool) -> str:
    """Return the advisor prompt mode name used in logs and metrics."""
    return "sample_aware" if include_treated_content else "global_only"


def variant_uses_advisor(variant: str) -> bool:
    return variant in {
        REWRITE_VARIANT_ADVISOR_GUIDED,
        REWRITE_VARIANT_ADVISOR_GUIDED_SAMPLE_AWARE,
    }


def normalize_prompt_family(prompt_template: Optional[str]) -> str:
    if prompt_template is None:
        return DEFAULT_ADVISOR_PROMPT_TEMPLATE
    normalized = ADVISOR_PROMPT_TEMPLATE_ALIASES.get(
        str(prompt_template).strip().lower(),
        "",
    )
    if not normalized:
        valid = ", ".join(sorted(ADVISOR_PROMPT_TEMPLATE_ALIASES))
        raise ValueError(
            f"Unsupported advisor prompt template {prompt_template!r}. Expected one of: {valid}"
        )
    return normalized


def normalize_advisor_prompt_template(prompt_template: Optional[str]) -> str:
    return normalize_prompt_family(prompt_template)


def normalize_rewrite_reward_mode(reward_mode: Optional[str]) -> str:
    normalized = str(reward_mode or DEFAULT_REWARD_MODE).strip().lower()
    if not normalized:
        return DEFAULT_REWARD_MODE
    if normalized not in REWRITE_REWARD_MODES:
        valid = ", ".join(REWRITE_REWARD_MODES)
        raise ValueError(
            f"Unsupported rewrite reward mode {reward_mode!r}. Expected one of: {valid}"
        )
    return normalized


def get_prompt_family_template(
    prompt_template: Optional[str],
    include_treated_content: bool,
) -> str:
    template_name = normalize_prompt_family(prompt_template)
    mode = advisor_prompt_mode(include_treated_content)
    return ADVISOR_PROMPT_TEMPLATES[template_name][mode]


def get_advisor_prompt_template(
    prompt_template: Optional[str],
    include_treated_content: bool,
) -> str:
    return get_prompt_family_template(prompt_template, include_treated_content)


def get_prompt_family_warning(prompt_template: Optional[str]) -> str:
    template_name = normalize_prompt_family(prompt_template)
    return ADVISOR_PROMPT_WARNINGS[template_name]


def get_advisor_prompt_warning(prompt_template: Optional[str]) -> str:
    return get_prompt_family_warning(prompt_template)


def get_prompt_family_name(prompt_template: Optional[str]) -> str:
    return normalize_prompt_family(prompt_template)


def get_rewrite_objective(prompt_template: Optional[str]) -> str:
    family = get_prompt_family_name(prompt_template)
    return OBJECTIVES[family]


def build_advisor_user_context(
    title: str,
    abstract: str,
    include_treated_content: bool = True,
    prompt_template: Optional[str] = None,
    query: str = "",
    advisor_reference_example: Optional[str] = None,
) -> str:
    """Build the advisor prompt body for a chosen prompt template and mode."""
    template = get_advisor_prompt_template(
        prompt_template=prompt_template,
        include_treated_content=include_treated_content,
    )
    context = template.format(
        rewrite_objective=get_rewrite_objective(prompt_template),
        query=_display_text(query),
        title=_display_text(title),
        abstract=_display_text(abstract),
    )
    return append_advisor_reference_example(
        context,
        reference_example=advisor_reference_example,
    )


def build_advisor_messages(
    title: str,
    abstract: str,
    include_treated_content: bool = True,
    prompt_template: Optional[str] = None,
    query: str = "",
    advisor_reference_example: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Build advisor prompt messages for a chosen prompt template and mode."""
    family = get_prompt_family_name(prompt_template)
    user_context = build_advisor_user_context(
        title,
        abstract,
        include_treated_content=include_treated_content,
        prompt_template=prompt_template,
        query=query,
        advisor_reference_example=advisor_reference_example,
    )
    return [
        {"role": "system", "content": ADVISOR_SYSTEM_PROMPTS[family]},
        {
            "role": "user",
            "content": user_context,
        },
    ]


def parse_candidate_list(value: Any) -> List[str]:
    """Parse a list of strings from list-like or JSON-ish inputs."""
    if value is None:
        return []
    list_like_items = _coerce_list_like_items(value)
    if list_like_items is not None:
        items = list_like_items
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        if stripped.startswith("["):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                parsed = ast.literal_eval(stripped)
            if isinstance(parsed, list):
                items = parsed
            else:
                items = [parsed]
        else:
            items = [part.strip() for part in stripped.split("|||")]
    else:
        items = [value]

    normalized: List[str] = []
    seen = set()
    for item in items:
        text = str(item).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        normalized.append(text)
    return normalized


def _normalize_candidate_record(record: Any) -> Optional[Dict[str, str]]:
    if not isinstance(record, dict):
        return None
    title = _coerce_string(record.get("title"))
    abstract = _coerce_string(record.get("abstract"))
    candidate_id = _coerce_string(record.get("candidate_id"))
    if not candidate_id and not title and not abstract:
        return None
    return {
        "candidate_id": candidate_id,
        "title": title,
        "abstract": abstract,
    }


def _coerce_list_like_items(value: Any) -> Optional[List[Any]]:
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, (str, bytes, dict)):
        return None
    if hasattr(value, "tolist"):
        converted = value.tolist()
        if isinstance(converted, list):
            return converted
        if isinstance(converted, tuple):
            return list(converted)
        return [converted]
    return None


def parse_candidate_records(value: Any) -> List[Dict[str, str]]:
    """Parse list-like candidate records with title and abstract fields."""
    if value is None:
        return []
    list_like_items = _coerce_list_like_items(value)
    if list_like_items is not None:
        items = list_like_items
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            parsed = ast.literal_eval(stripped)
        if isinstance(parsed, list):
            items = parsed
        else:
            items = [parsed]
    else:
        items = [value]

    normalized: List[Dict[str, str]] = []
    seen = set()
    for item in items:
        normalized_record = _normalize_candidate_record(item)
        if normalized_record is None:
            continue
        dedupe_key = (
            normalized_record["candidate_id"],
            normalized_record["title"],
            normalized_record["abstract"],
        )
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        normalized.append(normalized_record)
    return normalized


def empty_advisor_output() -> Dict[str, Any]:
    """Return a fresh empty advisor payload."""
    return {"strategy": EMPTY_ADVISOR_OUTPUT["strategy"]}


def _collapse_legacy_diagnosis(diagnosis: Any) -> str:
    if not isinstance(diagnosis, dict):
        return ""
    parts: List[str] = []
    current_weakness = _coerce_string(diagnosis.get("current_weakness"))
    best_opportunity = _coerce_string(diagnosis.get("best_opportunity"))
    risk = _coerce_string(diagnosis.get("risk"))
    if current_weakness:
        parts.append(f"Weakness: {current_weakness}")
    if best_opportunity:
        parts.append(f"Opportunity: {best_opportunity}")
    if risk:
        parts.append(f"Guardrail: {risk}")
    return " ".join(parts).strip()


def _normalize_strategy(payload: Dict[str, Any]) -> str:
    strategy = _coerce_string(payload.get("strategy"))
    focus = _coerce_string(payload.get("focus"))
    legacy_diagnosis = _collapse_legacy_diagnosis(payload.get("diagnosis"))

    parts: List[str] = []
    if focus:
        parts.append(focus)
    if legacy_diagnosis:
        parts.append(legacy_diagnosis)
    if strategy:
        parts.append(strategy)

    if parts:
        return "\n".join(parts)
    return ""


def parse_advisor_response(response: str) -> Tuple[Dict[str, Any], bool]:
    """Parse advisor JSON output into the expected schema."""
    payload = _parse_json_dict_response(response)
    if payload is None:
        return empty_advisor_output(), True

    normalized = {
        "strategy": _normalize_strategy(payload),
    }
    return normalized, False


def _normalize_json_field_name(value: Any) -> str:
    normalized = str(value or "").strip().lower()
    normalized = re.sub(r"[\s\-]+", "_", normalized)
    normalized = re.sub(r"_+", "_", normalized)
    return normalized.strip("_")


REWRITER_TITLE_FIELD_ALIASES = {
    "rewritten_title",
    "rewritten_title_ar",
    "rewritten_title_da",
    "rewritten_title_es",
    "rewritten_title_sw",
    "rewritten_title_tr",
    "rewritten_title_zh",
    "rewritten_title_zh_cn",
    "title",
    "new_title",
    "revised_title",
    "final_title",
    "output_title",
    "headline",
    "new_headline",
    "rewritten_headline",
    "العنوان",
    "عنوان",
    "العنوان_الجديد",
    "العنوان_المعاد_صياغته",
}


REWRITER_ABSTRACT_FIELD_ALIASES = {
    "rewritten_abstract",
    "rewritten_abstract_ar",
    "rewritten_abstract_da",
    "rewritten_abstract_es",
    "rewritten_abstract_sw",
    "rewritten_abstract_tr",
    "rewritten_abstract_zh",
    "rewritten_abstract_zh_cn",
    "abstract",
    "new_abstract",
    "revised_abstract",
    "final_abstract",
    "output_abstract",
    "summary",
    "new_summary",
    "rewritten_summary",
    "الملخص",
    "ملخص",
    "الملخص_الجديد",
    "الملخص_المعاد_صياغته",
}


def _coerce_rewriter_field_from_aliases(
    payload: Dict[str, Any], aliases: set[str]
) -> str:
    for key, value in payload.items():
        if _normalize_json_field_name(key) in aliases:
            text = _coerce_string(value)
            if text:
                return text
    return ""


def parse_rewriter_response(response: str) -> Tuple[Dict[str, str], bool]:
    """Parse rewriter JSON output with rewritten title and abstract."""
    payload = _parse_json_dict_response(response)
    if payload is None:
        return dict(EMPTY_REWRITER_OUTPUT), True

    normalized = {
        "rewritten_title": _coerce_string(payload.get("rewritten_title")),
        "rewritten_abstract": _coerce_string(payload.get("rewritten_abstract")),
    }
    if not normalized["rewritten_title"]:
        normalized["rewritten_title"] = _coerce_rewriter_field_from_aliases(
            payload,
            REWRITER_TITLE_FIELD_ALIASES,
        )
    if not normalized["rewritten_abstract"]:
        normalized["rewritten_abstract"] = _coerce_rewriter_field_from_aliases(
            payload,
            REWRITER_ABSTRACT_FIELD_ALIASES,
        )
    parse_failed = (
        not normalized["rewritten_title"] or not normalized["rewritten_abstract"]
    )
    return normalized, parse_failed


def format_advisor_guidance(advisor_output: Dict[str, Any]) -> Dict[str, str]:
    """Prepare advisor fields for the rewriter prompt."""
    return {
        "strategy": _coerce_string(advisor_output.get("strategy"))
        or _normalize_strategy(advisor_output)
        or ADVISOR_FIELD_PLACEHOLDER,
    }


def build_rewriter_user_context(
    title: str,
    abstract: str,
    advisor_output: Dict[str, Any],
    prompt_template: Optional[str] = None,
    query: str = "",
) -> str:
    """Build the advice-conditioned rewriter prompt body."""
    family = get_prompt_family_name(prompt_template)
    prompt_fields = format_advisor_guidance(advisor_output)
    return REWRITER_INSTRUCTIONS[family].format(
        rewrite_objective=get_rewrite_objective(prompt_template),
        query=_display_text(query),
        title=_display_text(title),
        abstract=_display_text(abstract),
        strategy=prompt_fields["strategy"],
    )


def build_rewriter_messages(
    title: str,
    abstract: str,
    advisor_output: Dict[str, Any],
    prompt_template: Optional[str] = None,
    query: str = "",
) -> List[Dict[str, Any]]:
    """Build advice-conditioned rewriter messages."""
    family = get_prompt_family_name(prompt_template)
    user_context = build_rewriter_user_context(
        title=title,
        abstract=abstract,
        advisor_output=advisor_output,
        prompt_template=prompt_template,
        query=query,
    )
    return [
        {"role": "system", "content": REWRITER_SYSTEM_PROMPTS[family]},
        {
            "role": "user",
            "content": user_context,
        },
    ]


def build_baseline_rewriter_user_context(
    title: str,
    abstract: str,
    prompt_template: Optional[str] = None,
    query: str = "",
) -> str:
    """Build the no-advice single-sample rewrite prompt body."""
    family = get_prompt_family_name(prompt_template)
    return BASELINE_INSTRUCTIONS[family].format(
        rewrite_objective=get_rewrite_objective(prompt_template),
        query=_display_text(query),
        title=_display_text(title),
        abstract=_display_text(abstract),
    )


def build_baseline_rewriter_messages(
    title: str,
    abstract: str,
    prompt_template: Optional[str] = None,
    query: str = "",
) -> List[Dict[str, str]]:
    """Build no-advice rewrite messages."""
    family = get_prompt_family_name(prompt_template)
    return [
        {"role": "system", "content": BASELINE_SYSTEM_PROMPTS[family]},
        {
            "role": "user",
            "content": build_baseline_rewriter_user_context(
                title,
                abstract,
                prompt_template=prompt_template,
                query=query,
            ),
        },
    ]


def normalize_label_token(text: str) -> Optional[str]:
    """Normalize any token-like text to a candidate label."""
    if not text:
        return None
    label_chars = re.escape("".join(LABEL_ALPHABET))
    match = re.search(rf"(?<![A-Z])([{label_chars}])(?![A-Z])", text.upper())
    if not match:
        return None
    return match.group(1)


def _stable_shuffle(
    items: List[Dict[str, Any]], seed_material: str
) -> List[Dict[str, Any]]:
    seed = int(hashlib.md5(seed_material.encode("utf-8")).hexdigest(), 16)
    rng = random.Random(seed)
    shuffled = list(items)
    rng.shuffle(shuffled)
    return shuffled


def _format_candidate_for_label_map(candidate: Dict[str, Any]) -> Dict[str, str]:
    return {
        "candidate_id": _coerce_string(candidate.get("candidate_id")),
        "title": _coerce_string(candidate.get("title")),
        "abstract": _coerce_string(candidate.get("abstract")),
        "source": _coerce_string(candidate.get("source")),
    }


def _build_candidate_bundle_seed_material(
    impression_id: str,
    normalized_candidates: List[Dict[str, str]],
) -> str:
    return "\n".join(
        [_coerce_string(impression_id)]
        + [_coerce_string(item.get("candidate_id")) for item in normalized_candidates]
    )


def _label_candidate_bundle_items(
    bundle_items: List[Dict[str, Any]],
    seed_material: str,
    treated_source: Optional[str] = None,
) -> Dict[str, Any]:
    shuffled = _stable_shuffle(bundle_items, seed_material=seed_material)
    label_map: Dict[str, Dict[str, str]] = {}
    labeled_candidates: List[Dict[str, Any]] = []
    treated_label = None
    for idx, item in enumerate(shuffled):
        label = LABEL_ALPHABET[idx]
        label_map[label] = _format_candidate_for_label_map(item)
        labeled = {"label": label, **_format_candidate_for_label_map(item)}
        labeled_candidates.append(labeled)
        if treated_source is not None and item["source"] == treated_source:
            treated_label = label

    result = {
        "labeled_candidates": labeled_candidates,
        "candidate_label_map": label_map,
    }
    if treated_source is not None:
        if treated_label is None:
            raise ValueError("Treated candidate label was not assigned")
        result["treated_candidate_label"] = treated_label
        result["advisor_candidate_label"] = treated_label
    return result


def build_original_candidate_bundle(
    impression_id: str,
    impression_candidates: List[Dict[str, Any]],
) -> Dict[str, Any]:
    normalized_candidates = parse_candidate_records(impression_candidates)
    if len(normalized_candidates) == 0:
        raise ValueError(
            "impression_candidates must contain at least one valid candidate"
        )

    max_candidates = min(MAX_IMPRESSION_CANDIDATES, MAX_TOTAL_CANDIDATES)
    if len(normalized_candidates) > max_candidates:
        normalized_candidates = normalized_candidates[:max_candidates]

    bundle_items = [
        {
            "candidate_id": _coerce_string(item.get("candidate_id")),
            "title": item["title"],
            "abstract": item["abstract"],
            "source": "original",
        }
        for item in normalized_candidates
    ]
    return _label_candidate_bundle_items(
        bundle_items,
        seed_material=_build_candidate_bundle_seed_material(
            impression_id=impression_id,
            normalized_candidates=normalized_candidates,
        ),
    )


def build_candidate_bundle(
    impression_id: str,
    candidate_id: str,
    rewritten_title: str,
    rewritten_abstract: str,
    impression_candidates: List[Dict[str, Any]],
    treated_source: str = "advisor",
) -> Dict[str, Any]:
    """Build a deterministic shuffled evaluator candidate set for one impression row."""
    normalized_candidates = parse_candidate_records(impression_candidates)
    if len(normalized_candidates) == 0:
        raise ValueError(
            "impression_candidates must contain at least one valid candidate"
        )

    max_candidates = min(MAX_IMPRESSION_CANDIDATES, MAX_TOTAL_CANDIDATES)
    if len(normalized_candidates) > max_candidates:
        normalized_candidates = normalized_candidates[:max_candidates]

    treated_item_found = False
    bundle_items: List[Dict[str, Any]] = []
    candidate_id_str = _coerce_string(candidate_id)
    for item in normalized_candidates:
        item_candidate_id = _coerce_string(item.get("candidate_id"))
        if item_candidate_id == candidate_id_str and not treated_item_found:
            treated_item_found = True
            bundle_items.append(
                {
                    "candidate_id": item_candidate_id,
                    "title": rewritten_title.strip(),
                    "abstract": rewritten_abstract.strip(),
                    "source": treated_source,
                }
            )
            continue
        bundle_items.append(
            {
                "candidate_id": item_candidate_id,
                "title": item["title"],
                "abstract": item["abstract"],
                "source": "original",
            }
        )

    if not treated_item_found:
        raise ValueError(
            f"Candidate {candidate_id_str!r} not found in impression_candidates"
        )

    return _label_candidate_bundle_items(
        bundle_items,
        seed_material=_build_candidate_bundle_seed_material(
            impression_id=impression_id,
            normalized_candidates=normalized_candidates,
        ),
        treated_source=treated_source,
    )


def _format_candidate_for_evaluator_text(item: Dict[str, Any]) -> str:
    return "\n".join(
        [
            f"{item['label']}.",
            f"Title: {_display_text(item['title'])}",
            f"Abstract: {_display_text(item['abstract'])}",
        ]
    )


def format_candidates_for_evaluator(labeled_candidates: List[Dict[str, Any]]) -> str:
    """Format labeled candidates for a text-only evaluator prompt."""
    return "\n\n".join(
        _format_candidate_for_evaluator_text(item) for item in labeled_candidates
    )


def build_evaluator_messages(
    labeled_candidates: List[Dict[str, Any]],
    prompt_template: Optional[str] = None,
    query: str = "",
) -> List[Dict[str, Any]]:
    """Build evaluator messages for a labeled candidate slate."""
    family = get_prompt_family_name(prompt_template)
    user_content = EVALUATOR_INSTRUCTIONS[family].format(
        rewrite_objective=get_rewrite_objective(prompt_template),
        query=_display_text(query),
        candidates=format_candidates_for_evaluator(labeled_candidates),
    )
    return [
        {"role": "system", "content": EVALUATOR_SYSTEM_PROMPTS[family]},
        {
            "role": "user",
            "content": user_content,
        },
    ]


def combine_binary_delta_reward(
    y_rew: bool | int,
    y_orig: bool | int,
) -> float:
    """Return 1.0 only when the rewrite converts a loss into a win, else 0.0."""
    y_rew_int = int(bool(y_rew))
    y_orig_int = int(bool(y_orig))
    reward_improve = float(
        os.environ.get("REWRITE_REWARD_IMPROVE", str(DEFAULT_REWARD_IMPROVE))
    )
    reward_keep_success = float(
        os.environ.get("REWRITE_REWARD_KEEP_SUCCESS", str(DEFAULT_REWARD_KEEP_SUCCESS))
    )
    reward_no_change = float(
        os.environ.get("REWRITE_REWARD_NO_CHANGE", str(DEFAULT_REWARD_NO_CHANGE))
    )
    reward_degrade = float(
        os.environ.get("REWRITE_REWARD_DEGRADE", str(DEFAULT_REWARD_DEGRADE))
    )

    if y_orig_int == 0 and y_rew_int == 1:
        return reward_improve
    if y_orig_int == 1 and y_rew_int == 1:
        return reward_keep_success
    if y_orig_int == 0 and y_rew_int == 0:
        return reward_no_change
    return reward_degrade


def _tokenize_edit_distance_text(value: str) -> List[str]:
    text = _coerce_string(value)
    if not text:
        return []
    return text.split()


def build_rewrite_edit_distance_tokens(
    *,
    title: str,
    abstract: str,
) -> List[str]:
    return (
        _tokenize_edit_distance_text(title)
        + ["<sep>"]
        + _tokenize_edit_distance_text(abstract)
    )


def compute_token_level_normalized_edit_distance(
    source_tokens: List[str],
    target_tokens: List[str],
) -> float:
    if source_tokens == target_tokens:
        return 0.0

    source_len = len(source_tokens)
    target_len = len(target_tokens)
    normalizer = max(source_len, target_len, 1)
    if source_len == 0:
        return float(target_len) / float(normalizer)
    if target_len == 0:
        return float(source_len) / float(normalizer)

    prev = list(range(target_len + 1))
    for i, source_token in enumerate(source_tokens, start=1):
        curr = [i] + [0] * target_len
        for j, target_token in enumerate(target_tokens, start=1):
            substitution_cost = 0 if source_token == target_token else 1
            curr[j] = min(
                prev[j] + 1,
                curr[j - 1] + 1,
                prev[j - 1] + substitution_cost,
            )
        prev = curr

    return float(prev[-1]) / float(normalizer)


def compute_rewrite_edit_distance_cost(
    *,
    original_title: str,
    original_abstract: str,
    rewritten_title: str,
    rewritten_abstract: str,
) -> float:
    return compute_token_level_normalized_edit_distance(
        build_rewrite_edit_distance_tokens(
            title=original_title,
            abstract=original_abstract,
        ),
        build_rewrite_edit_distance_tokens(
            title=rewritten_title,
            abstract=rewritten_abstract,
        ),
    )


def _ngram_counts(tokens: List[str], order: int) -> Dict[Tuple[str, ...], int]:
    if order <= 0 or len(tokens) < order:
        return {}
    counts: Dict[Tuple[str, ...], int] = {}
    for index in range(0, len(tokens) - order + 1):
        ngram = tuple(tokens[index : index + order])
        counts[ngram] = counts.get(ngram, 0) + 1
    return counts


def _tokenize_bleu_text(value: str) -> List[str]:
    text = _coerce_string(value).lower()
    if not text:
        return []
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", text)


def compute_sentence_bleu_score(
    reference_tokens: List[str],
    hypothesis_tokens: List[str],
    *,
    max_order: int = 4,
) -> float:
    """Compute a smoothed sentence BLEU score in [0, 1]."""
    reference_len = len(reference_tokens)
    hypothesis_len = len(hypothesis_tokens)
    if reference_len == 0 and hypothesis_len == 0:
        return 1.0
    if reference_len == 0 or hypothesis_len == 0:
        return 0.0

    precisions: List[float] = []
    for order in range(1, int(max_order) + 1):
        possible = hypothesis_len - order + 1
        if possible <= 0:
            continue
        reference_counts = _ngram_counts(reference_tokens, order)
        hypothesis_counts = _ngram_counts(hypothesis_tokens, order)
        matches = sum(
            min(count, reference_counts.get(ngram, 0))
            for ngram, count in hypothesis_counts.items()
        )
        precisions.append((float(matches) + 1.0) / (float(possible) + 1.0))

    if not precisions:
        return 0.0

    log_precision = sum(math.log(value) for value in precisions) / len(precisions)
    brevity_penalty = (
        1.0
        if hypothesis_len > reference_len
        else math.exp(1.0 - (float(reference_len) / float(hypothesis_len)))
    )
    return max(0.0, min(1.0, float(brevity_penalty * math.exp(log_precision))))


def compute_rewrite_bleu_score(
    *,
    original_title: str,
    original_abstract: str,
    rewritten_title: str,
    rewritten_abstract: str,
) -> float:
    reference_tokens = (
        _tokenize_bleu_text(original_title)
        + ["<sep>"]
        + _tokenize_bleu_text(original_abstract)
    )
    hypothesis_tokens = (
        _tokenize_bleu_text(rewritten_title)
        + ["<sep>"]
        + _tokenize_bleu_text(rewritten_abstract)
    )
    return compute_sentence_bleu_score(reference_tokens, hypothesis_tokens)


def compute_rewrite_reward(
    *,
    y_rew: bool | int,
    y_orig: bool | int,
    reward_mode: Optional[str] = None,
) -> float:
    """Compute the training reward for rewrite environments under the selected mode."""
    resolved_mode = normalize_rewrite_reward_mode(reward_mode)
    y_rew_int = int(bool(y_rew))
    if resolved_mode == REWRITE_REWARD_MODE_FINAL_SELECTION:
        return float(y_rew_int)
    return combine_binary_delta_reward(y_rew=y_rew, y_orig=y_orig)


def aggregate_rewrite_nli_score(
    *,
    nli_o2r_score: float,
    nli_r2o_score: float,
) -> float:
    """Combine directional NLI scores into one analysis metric."""
    return DEFAULT_NLI_O2R_AGGREGATE_WEIGHT * float(
        nli_o2r_score
    ) + DEFAULT_NLI_R2O_AGGREGATE_WEIGHT * float(nli_r2o_score)


def compute_rewrite_nli_hinge_penalty(
    *,
    nli_o2r_score: float,
    nli_weight: float = DEFAULT_NLI_WEIGHT,
    nli_threshold: float = DEFAULT_NLI_THRESHOLD,
) -> float:
    """Compute a hinge-style penalty for low factuality scores."""
    shortfall = max(0.0, float(nli_threshold) - float(nli_o2r_score))
    return -float(nli_weight) * shortfall


def normalize_rewrite_nli_reward_mode(
    mode: Optional[str] = None,
) -> str:
    """Return a canonical NLI reward mode or reject an unsupported value."""
    normalized = str(mode or DEFAULT_NLI_REWARD_MODE).strip().lower()
    aliases = {
        "threshold": REWRITE_NLI_REWARD_MODE_THRESHOLD_GATE,
        "threshold_gate": REWRITE_NLI_REWARD_MODE_THRESHOLD_GATE,
        "hard_gate": REWRITE_NLI_REWARD_MODE_THRESHOLD_GATE,
        "graded": REWRITE_NLI_REWARD_MODE_GRADED_GATE,
        "graded_gate": REWRITE_NLI_REWARD_MODE_GRADED_GATE,
        "piecewise": REWRITE_NLI_REWARD_MODE_GRADED_GATE,
        "piecewise_gate": REWRITE_NLI_REWARD_MODE_GRADED_GATE,
        "linear_half": REWRITE_NLI_REWARD_MODE_LINEAR_HALF,
        "half_linear": REWRITE_NLI_REWARD_MODE_LINEAR_HALF,
        "score_half": REWRITE_NLI_REWARD_MODE_LINEAR_HALF,
        "linear_floor": REWRITE_NLI_REWARD_MODE_LINEAR_FLOOR,
        "floor_linear": REWRITE_NLI_REWARD_MODE_LINEAR_FLOOR,
        "score_floor": REWRITE_NLI_REWARD_MODE_LINEAR_FLOOR,
        "additive": REWRITE_NLI_REWARD_MODE_ADDITIVE,
        "additive_nli": REWRITE_NLI_REWARD_MODE_ADDITIVE,
        "base_plus_nli": REWRITE_NLI_REWARD_MODE_ADDITIVE,
        "base_plus_lambda_nli": REWRITE_NLI_REWARD_MODE_ADDITIVE,
    }
    try:
        return aliases[normalized]
    except KeyError as exc:
        supported = ", ".join(REWRITE_NLI_REWARD_MODES)
        raise ValueError(
            f"Unsupported nli_reward_mode={mode!r}; expected one of: {supported}"
        ) from exc


def combine_rewrite_reward_with_nli(
    *,
    base_reward: float,
    nli_o2r_score: Optional[float] = None,
    min_score: Optional[float] = None,
    nli_weight: float = DEFAULT_NLI_WEIGHT,
    nli_threshold: float = DEFAULT_NLI_THRESHOLD,
    nli_reward_mode: Optional[str] = DEFAULT_NLI_REWARD_MODE,
) -> float:
    """Combine rewrite reward with NLI under the selected gate mode."""
    score = float(nli_o2r_score if nli_o2r_score is not None else min_score or 0.0)
    mode = normalize_rewrite_nli_reward_mode(nli_reward_mode)
    if mode == REWRITE_NLI_REWARD_MODE_ADDITIVE:
        return float(base_reward) + float(nli_weight) * score
    if float(base_reward) <= 0.0:
        return 0.0
    if mode == REWRITE_NLI_REWARD_MODE_LINEAR_HALF:
        bounded_score = min(1.0, max(0.0, score))
        return 0.5 + 0.5 * bounded_score
    if mode == REWRITE_NLI_REWARD_MODE_LINEAR_FLOOR:
        bounded_score = min(1.0, max(0.0, score))
        return 0.2 + 0.8 * bounded_score
    if mode == REWRITE_NLI_REWARD_MODE_GRADED_GATE:
        if score >= 0.80:
            return 1.0
        if score >= 0.60:
            return 0.8
        if score >= 0.50:
            return 0.6
        if score >= 0.35:
            return 0.3
        if score >= 0.25:
            return 0.1
        return 0.0
    if score < float(nli_threshold):
        return 0.0
    return float(base_reward)


def combine_rewrite_reward_with_edit_distance(
    *,
    base_reward: float,
    edit_distance_cost: float,
    edit_distance_weight: float = DEFAULT_EDIT_DISTANCE_WEIGHT,
) -> float:
    return float(base_reward) - float(edit_distance_weight) * float(edit_distance_cost)


def combine_rewrite_reward_with_bleu(
    *,
    base_reward: float,
    bleu_score: float,
    bleu_weight: float = DEFAULT_BLEU_WEIGHT,
) -> float:
    return float(base_reward) + float(bleu_weight) * float(bleu_score)


def serialize_json(value: Any) -> str:
    """Serialize structured values for logs and tables."""
    return json.dumps(value, ensure_ascii=True, sort_keys=True)
