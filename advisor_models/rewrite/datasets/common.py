"""Shared helpers for rewrite dataset builders."""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from advisor_models.rewrite.config import (
    MAX_IMPRESSION_CANDIDATES,
    build_evaluator_messages,
    build_original_candidate_bundle,
    normalize_label_token,
)
from advisor_models.rewrite.llm_utils import request_text_completion

EVALUATOR_MODEL = os.environ.get("EVALUATOR_MODEL", "gpt-5-nano")
EVALUATOR_API_BASE = os.environ.get("EVALUATOR_API_BASE")

TREATED_SELECTION_DETERMINISTIC_RANDOM = "deterministic_random"
TREATED_SELECTION_PREFER_UNSEEN = "prefer_unseen"
TREATED_SELECTION_STRATEGIES = (
    TREATED_SELECTION_DETERMINISTIC_RANDOM,
    TREATED_SELECTION_PREFER_UNSEEN,
)


def load_records(input_path: str) -> List[Dict[str, Any]]:
    path = Path(input_path)
    suffix = path.suffix.lower()

    if suffix == ".parquet":
        return pd.read_parquet(path).to_dict(orient="records")
    if suffix == ".csv":
        return pd.read_csv(path).to_dict(orient="records")
    if suffix in {".jsonl", ".json"}:
        if suffix == ".jsonl":
            rows = []
            with open(path, "r", encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        rows.append(json.loads(line))
            return rows
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        if isinstance(data, list):
            return data
        raise ValueError("JSON input must be a list of records")

    raise ValueError(f"Unsupported input format: {suffix}")


def coerce_text(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    return str(value).strip() if value is not None else ""


def coerce_list_like_items(value: Any) -> Optional[List[Any]]:
    if value is None:
        return None
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        converted = tolist()
        if isinstance(converted, list):
            return converted
        if isinstance(converted, tuple):
            return list(converted)
    return None


def _candidate_sort_key(candidate: Dict[str, Any]) -> tuple[str, str, str]:
    return (
        coerce_text(candidate.get("candidate_id")),
        coerce_text(candidate.get("title")),
        coerce_text(candidate.get("abstract")),
    )


def treated_candidate_key(candidate: Dict[str, Any]) -> tuple[str, str, str]:
    return _candidate_sort_key(candidate)


def select_treated_candidate(
    impression_id: str,
    candidates: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    if not candidates:
        return None

    ordered_candidates = sorted(candidates, key=_candidate_sort_key)
    seed_material = "\n".join(
        [coerce_text(impression_id)]
        + [
            "::".join(
                [
                    coerce_text(candidate.get("candidate_id")),
                    coerce_text(candidate.get("title")),
                    coerce_text(candidate.get("abstract")),
                ]
            )
            for candidate in ordered_candidates
        ]
    )
    seed = int(hashlib.md5(seed_material.encode("utf-8")).hexdigest(), 16)
    rng = random.Random(seed)
    return rng.choice(ordered_candidates)


def select_treated_candidate_with_strategy(
    *,
    impression_id: str,
    candidates: List[Dict[str, Any]],
    treated_selection_strategy: str = TREATED_SELECTION_DETERMINISTIC_RANDOM,
    seen_treated_candidate_keys: Optional[set[tuple[str, str, str]]] = None,
) -> Optional[Dict[str, Any]]:
    if treated_selection_strategy not in TREATED_SELECTION_STRATEGIES:
        raise ValueError(
            "Unsupported treated selection strategy: "
            f"{treated_selection_strategy!r}. Expected one of {TREATED_SELECTION_STRATEGIES}."
        )

    selected = select_treated_candidate(
        impression_id=impression_id, candidates=candidates
    )
    if (
        selected is None
        or treated_selection_strategy == TREATED_SELECTION_DETERMINISTIC_RANDOM
        or seen_treated_candidate_keys is None
    ):
        return selected

    if treated_candidate_key(selected) not in seen_treated_candidate_keys:
        return selected

    for candidate in sorted(candidates, key=_candidate_sort_key):
        if treated_candidate_key(candidate) not in seen_treated_candidate_keys:
            return candidate
    return selected


def _build_canonical_original_bundle(
    impression_id: str,
    impression_candidates: List[Dict[str, Any]],
) -> Dict[str, Any]:
    return build_original_candidate_bundle(
        impression_id=impression_id,
        impression_candidates=impression_candidates[:MAX_IMPRESSION_CANDIDATES],
    )


def score_original_impression(
    impression_id: str,
    impression_candidates: List[Dict[str, Any]],
    evaluator_model: str,
    evaluator_api_base: Optional[str],
    prompt_template: Optional[str] = None,
    query: str = "",
) -> Dict[str, Dict[str, Any]]:
    bundle = _build_canonical_original_bundle(
        impression_id=impression_id,
        impression_candidates=impression_candidates,
    )
    labeled_candidates = bundle["labeled_candidates"]
    candidate_label_map = bundle["candidate_label_map"]
    raw_output = ""
    chosen_label = ""
    chosen_candidate_id = ""
    result = request_text_completion(
        request_stage="construct_original_evaluator",
        model=evaluator_model,
        messages=build_evaluator_messages(
            labeled_candidates,
            prompt_template=prompt_template,
            query=query,
        ),
        api_base=evaluator_api_base,
        temperature=0.0,
        max_tokens=1028,
        evaluator_mode=True,
    )
    raw_output = result.content
    parsed_label = normalize_label_token(raw_output)
    chosen_label = parsed_label or ""
    if chosen_label in candidate_label_map:
        chosen_candidate_id = candidate_label_map[chosen_label]["candidate_id"]

    baseline_info_by_candidate: Dict[str, Dict[str, Any]] = {}
    for item in impression_candidates[:MAX_IMPRESSION_CANDIDATES]:
        candidate_id = coerce_text(item.get("candidate_id"))
        if not candidate_id:
            continue
        baseline_info_by_candidate[candidate_id] = {
            "reward_y_orig": int(candidate_id == chosen_candidate_id),
            "reward_original_evaluator_raw_output": raw_output,
            "reward_original_evaluator_chosen_label": chosen_label,
            "reward_original_evaluator_chosen_candidate_id": chosen_candidate_id,
        }
    return baseline_info_by_candidate


def iter_canonical_candidates(
    records: List[Dict[str, Any]],
    impression_id_column: str,
    candidate_id_column: str,
    title_column: str,
    abstract_column: str,
    nested_candidates_column: str,
    split_column: Optional[str],
    query_column: Optional[str],
):
    generated_ids = 0

    for record in records:
        impression_id = coerce_text(record.get(impression_id_column))
        split_value = record.get(split_column) if split_column else None
        query_value = coerce_text(record.get(query_column)) if query_column else ""
        nested_candidates = coerce_list_like_items(record.get(nested_candidates_column))
        if not impression_id:
            continue

        if isinstance(nested_candidates, list):
            for candidate in nested_candidates:
                if not isinstance(candidate, dict):
                    continue
                title = coerce_text(candidate.get(title_column))
                abstract = coerce_text(candidate.get(abstract_column))
                candidate_id = coerce_text(candidate.get(candidate_id_column))
                if not candidate_id:
                    candidate_id = f"candidate_{generated_ids}"
                    generated_ids += 1
                yield {
                    "impression_id": impression_id,
                    "candidate_id": candidate_id,
                    "title": title,
                    "abstract": abstract,
                    "advisor_reference_example": coerce_text(
                        candidate.get("advisor_reference_example")
                        or record.get("advisor_reference_example")
                    ),
                    "split": split_value,
                    "query": query_value,
                }
            continue

        title = coerce_text(record.get(title_column))
        abstract = coerce_text(record.get(abstract_column))
        candidate_id = coerce_text(record.get(candidate_id_column))
        if not candidate_id:
            candidate_id = f"candidate_{generated_ids}"
            generated_ids += 1

        yield {
            "impression_id": impression_id,
            "candidate_id": candidate_id,
            "title": title,
            "abstract": abstract,
            "advisor_reference_example": coerce_text(
                record.get("advisor_reference_example")
            ),
            "split": split_value,
            "query": query_value,
        }


def group_impression_candidates(
    records: List[Dict[str, Any]],
    *,
    impression_id_column: str,
    candidate_id_column: str,
    title_column: str,
    abstract_column: str,
    nested_candidates_column: str,
    split_column: Optional[str],
    query_column: Optional[str],
) -> tuple[
    Dict[str, List[Dict[str, Any]]], Dict[str, List[Dict[str, Any]]], Dict[str, str]
]:
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for record in iter_canonical_candidates(
        records=records,
        impression_id_column=impression_id_column,
        candidate_id_column=candidate_id_column,
        title_column=title_column,
        abstract_column=abstract_column,
        nested_candidates_column=nested_candidates_column,
        split_column=split_column,
        query_column=query_column,
    ):
        grouped[record["impression_id"]].append(record)

    grouped_candidates: Dict[str, List[Dict[str, Any]]] = {}
    query_by_impression: Dict[str, str] = {}
    for impression_id, candidates in grouped.items():
        capped_candidates = candidates[:MAX_IMPRESSION_CANDIDATES]
        grouped_candidates[impression_id] = []
        for candidate in capped_candidates:
            normalized_candidate = {
                "candidate_id": candidate["candidate_id"],
                "title": candidate["title"],
                "abstract": candidate["abstract"],
            }
            grouped_candidates[impression_id].append(normalized_candidate)
        query_value = ""
        for candidate in candidates:
            query_value = coerce_text(candidate.get("query"))
            if query_value:
                break
        query_by_impression[impression_id] = query_value

    return grouped, grouped_candidates, query_by_impression


def format_eta_seconds(seconds: float) -> str:
    if seconds == float("inf"):
        return "inf"
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def score_baselines_by_impression(
    grouped_candidates: Dict[str, List[Dict[str, Any]]],
    query_by_impression: Dict[str, str],
    *,
    progress_every: int,
    baseline_scorer=None,
    baseline_max_workers: int = 1,
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    baseline_info_by_impression: Dict[str, Dict[str, Dict[str, Any]]] = {}
    if baseline_scorer is None:
        return baseline_info_by_impression

    max_workers = max(int(baseline_max_workers), 1)
    baseline_start = time.time()
    completed = 0

    def _maybe_print_baseline_progress() -> None:
        nonlocal completed
        if progress_every <= 0:
            return
        if completed % progress_every != 0 and completed != len(grouped_candidates):
            return
        elapsed = max(time.time() - baseline_start, 1e-6)
        impressions_per_sec = completed / elapsed if completed > 0 else 0.0
        remaining_impressions = max(len(grouped_candidates) - completed, 0)
        eta_seconds = (
            remaining_impressions / impressions_per_sec
            if impressions_per_sec > 0
            else float("inf")
        )
        eta_text = format_eta_seconds(eta_seconds)
        print(
            "baseline scoring progress: "
            f"impressions={completed}/{len(grouped_candidates)} "
            f"speed={impressions_per_sec:.2f} impressions/s "
            f"eta={eta_text}",
            flush=True,
        )

    if max_workers == 1:
        for impression_id, impression_candidates in grouped_candidates.items():
            baseline_info_by_impression[impression_id] = baseline_scorer(
                impression_id=impression_id,
                impression_candidates=impression_candidates,
                query=query_by_impression.get(impression_id, ""),
            )
            completed += 1
            _maybe_print_baseline_progress()
        return baseline_info_by_impression

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_impression = {
            executor.submit(
                baseline_scorer,
                impression_id=impression_id,
                impression_candidates=impression_candidates,
                query=query_by_impression.get(impression_id, ""),
            ): impression_id
            for impression_id, impression_candidates in grouped_candidates.items()
        }
        for future in as_completed(future_to_impression):
            impression_id = future_to_impression[future]
            baseline_info_by_impression[impression_id] = future.result()
            completed += 1
            _maybe_print_baseline_progress()
    return baseline_info_by_impression


def split_rows(
    rows: List[Dict[str, Any]],
    split_column: Optional[str],
    train_value: str,
    val_value: str,
    train_ratio: float,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    if split_column:
        train_rows = [row for row in rows if str(row.get("split")) == train_value]
        val_rows = [row for row in rows if str(row.get("split")) == val_value]
        return train_rows, val_rows

    grouped_rows: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped_rows[str(row.get("impression_id", ""))].append(row)

    impression_ids = list(grouped_rows.keys())
    random.shuffle(impression_ids)
    split_idx = int(len(impression_ids) * train_ratio)
    train_impression_ids = set(impression_ids[:split_idx])
    val_impression_ids = set(impression_ids[split_idx:])

    train_rows = [
        row
        for impression_id in impression_ids
        if impression_id in train_impression_ids
        for row in grouped_rows[impression_id]
    ]
    val_rows = [
        row
        for impression_id in impression_ids
        if impression_id in val_impression_ids
        for row in grouped_rows[impression_id]
    ]
    return train_rows, val_rows
