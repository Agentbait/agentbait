#!/usr/bin/env python3
"""Stream MIND impression JSONL into final-selection rewrite parquet datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import datasets
import pandas as pd

from advisor_models.rewrite.config import (
    GLOBAL_RUBRIC_ID,
    MAX_IMPRESSION_CANDIDATES,
    build_advisor_messages,
    build_original_question,
    get_advisor_prompt_warning,
    normalize_advisor_prompt_template,
)


def _coerce_text(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    return str(value).strip() if value is not None else ""


def _stable_rng(*parts: str) -> random.Random:
    seed_material = "\n".join(parts)
    seed = int(hashlib.md5(seed_material.encode("utf-8")).hexdigest(), 16)
    return random.Random(seed)


def _candidate_id(candidate: dict[str, Any], fallback: str) -> str:
    return _coerce_text(
        candidate.get("doc_id") or candidate.get("candidate_id") or fallback
    )


def _normalize_doc_text(title: Any, abstract: Any) -> str:
    return (
        re.sub(r"\s+", " ", _coerce_text(title).lower()).strip()
        + "\n"
        + re.sub(r"\s+", " ", _coerce_text(abstract).lower()).strip()
    )


def _candidate_text_key(candidate: dict[str, Any]) -> str:
    return _normalize_doc_text(candidate.get("title"), candidate.get("abstract"))


def _normalize_candidate(
    candidate: dict[str, Any], fallback_id: str
) -> dict[str, Any] | None:
    title = _coerce_text(candidate.get("title"))
    abstract = _coerce_text(candidate.get("abstract"))
    if not title:
        return None
    return {
        "candidate_id": _candidate_id(candidate, fallback_id),
        "title": title,
        "abstract": abstract,
        "clicked": int(bool(candidate.get("clicked", 0))),
    }


def _iter_records(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                yield json.loads(stripped)


def _select_treated_candidate(
    *,
    impression_id: str,
    candidates: list[dict[str, Any]],
    clicked_doc_ids: set[str],
    strategy: str,
    treated_counts: Counter[str] | None = None,
    max_treated_per_candidate: int | None = None,
    excluded_candidate_ids: set[str] | None = None,
    excluded_treated_text_keys: set[str] | None = None,
) -> dict[str, Any] | None:
    if not candidates:
        return None

    def is_available(candidate: dict[str, Any]) -> bool:
        candidate_id = candidate["candidate_id"]
        if (
            excluded_candidate_ids is not None
            and candidate_id in excluded_candidate_ids
        ):
            return False
        if (
            excluded_treated_text_keys is not None
            and _candidate_text_key(candidate) in excluded_treated_text_keys
        ):
            return False
        if max_treated_per_candidate is not None and treated_counts is not None:
            return treated_counts[candidate_id] < max_treated_per_candidate
        return True

    clicked_candidates = [
        candidate
        for candidate in candidates
        if candidate["candidate_id"] in clicked_doc_ids
        or int(candidate.get("clicked", 0)) == 1
    ]
    available_clicked_candidates = [
        candidate for candidate in clicked_candidates if is_available(candidate)
    ]
    available_candidates = [
        candidate for candidate in candidates if is_available(candidate)
    ]

    if strategy == "clicked":
        pool = available_clicked_candidates
    elif strategy == "clicked_or_random":
        pool = available_clicked_candidates or available_candidates
    else:
        pool = available_candidates
    if not pool:
        return None

    ordered = sorted(
        pool, key=lambda item: (item["candidate_id"], item["title"], item["abstract"])
    )
    rng = _stable_rng(impression_id, *[item["candidate_id"] for item in ordered])
    return rng.choice(ordered)


def build_rows(
    *,
    input_path: Path,
    max_rows: int,
    skip_rows: int,
    seed: int,
    max_candidates: int,
    treated_strategy: str,
    advisor_prompt_template: str,
    progress_every: int,
    split: str = "train",
    max_treated_per_candidate: int | None = None,
    excluded_treated_candidate_ids: set[str] | None = None,
    excluded_treated_text_keys: set[str] | None = None,
    excluded_impression_text_keys: set[str] | None = None,
) -> list[dict[str, Any]]:
    if max_candidates <= 0 or max_candidates > MAX_IMPRESSION_CANDIDATES:
        raise ValueError(
            f"max_candidates must be in [1, {MAX_IMPRESSION_CANDIDATES}], got {max_candidates}"
        )

    resolved_template = normalize_advisor_prompt_template(advisor_prompt_template)
    prompt_warning = get_advisor_prompt_warning(resolved_template)
    rows: list[dict[str, Any]] = []
    start = time.time()
    seen = 0
    emitted = 0
    treated_counts: Counter[str] = Counter()

    for raw_record in _iter_records(input_path):
        seen += 1
        if seen <= skip_rows:
            continue
        impression_id = _coerce_text(raw_record.get("impression_id"))
        if not impression_id:
            continue

        raw_candidates = raw_record.get("candidates")
        if not isinstance(raw_candidates, list):
            continue

        candidates: list[dict[str, Any]] = []
        for idx, raw_candidate in enumerate(raw_candidates):
            if not isinstance(raw_candidate, dict):
                continue
            normalized = _normalize_candidate(raw_candidate, f"{impression_id}_{idx}")
            if normalized is not None:
                candidates.append(normalized)
        if len(candidates) > max_candidates:
            continue
        if len(candidates) < 2:
            continue
        if excluded_impression_text_keys is not None and any(
            _candidate_text_key(candidate) in excluded_impression_text_keys
            for candidate in candidates
        ):
            continue

        clicked_doc_ids = {
            _coerce_text(value)
            for value in raw_record.get("clicked_doc_ids", [])
            if _coerce_text(value)
        }
        source_has_click_label = bool(clicked_doc_ids) or any(
            int(candidate.get("clicked", 0)) == 1 for candidate in candidates
        )
        treated = _select_treated_candidate(
            impression_id=impression_id,
            candidates=candidates,
            clicked_doc_ids=clicked_doc_ids,
            strategy=treated_strategy,
            treated_counts=treated_counts,
            max_treated_per_candidate=max_treated_per_candidate,
            excluded_candidate_ids=excluded_treated_candidate_ids,
            excluded_treated_text_keys=excluded_treated_text_keys,
        )
        if treated is None:
            continue

        query = _coerce_text(raw_record.get("query"))
        reward_candidates = [
            {
                "candidate_id": candidate["candidate_id"],
                "title": candidate["title"],
                "abstract": candidate["abstract"],
            }
            for candidate in candidates
        ]
        rows.append(
            {
                "prompt": build_advisor_messages(
                    treated["title"],
                    treated["abstract"],
                    include_treated_content=True,
                    prompt_template=resolved_template,
                    query=query,
                ),
                "env_class": "rewrite",
                "reward_spec": {"ground_truth": GLOBAL_RUBRIC_ID},
                "original_question": build_original_question(
                    treated["title"], treated["abstract"]
                ),
                "impression_id": impression_id,
                "candidate_id": treated["candidate_id"],
                "title": treated["title"],
                "abstract": treated["abstract"],
                "query": query,
                "split": split,
                "advisor_prompt_template": resolved_template,
                "advisor_prompt_warning": prompt_warning,
                "reward_impression_candidates": reward_candidates,
                "reward_y_orig": 0,
                "reward_original_evaluator_raw_output": "",
                "reward_original_evaluator_chosen_label": "",
                "reward_original_evaluator_chosen_candidate_id": "",
                "source_has_click_label": int(source_has_click_label),
                "source_clicked": int(
                    source_has_click_label
                    and (
                        treated["candidate_id"] in clicked_doc_ids
                        or int(treated.get("clicked", 0)) == 1
                    )
                ),
            }
        )
        emitted += 1
        treated_counts[treated["candidate_id"]] += 1

        if progress_every > 0 and emitted % progress_every == 0:
            elapsed = max(time.time() - start, 1e-6)
            print(
                "build_mindlarge progress: "
                f"seen={seen} rows={emitted} speed={emitted / elapsed:.2f} rows/s",
                flush=True,
            )
        if emitted >= max_rows:
            break

    rng = random.Random(seed)
    rng.shuffle(rows)
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-path", type=Path, required=True)
    parser.add_argument(
        "--test-input-path",
        type=Path,
        default=None,
        help="Optional separate MIND impressions JSONL used to build test.parquet.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-size", type=int, default=8000)
    parser.add_argument("--val-size", type=int, default=500)
    parser.add_argument("--test-size", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-candidates",
        type=int,
        default=10,
        help="Keep only impressions with at most this many valid candidates; do not truncate larger impressions.",
    )
    parser.add_argument(
        "--treated-strategy",
        choices=("clicked", "clicked_or_random", "random"),
        default="clicked_or_random",
        help="How to choose the treated candidate within each impression.",
    )
    parser.add_argument(
        "--advisor-prompt-template", "--prompt-family", default="unconstrained_news"
    )
    parser.add_argument("--progress-every", type=int, default=1000)
    parser.add_argument(
        "--max-treated-per-candidate",
        type=int,
        default=0,
        help="Maximum times the same treated candidate_id may appear per built split. 0 means unlimited.",
    )
    parser.add_argument(
        "--avoid-val-train-treated-overlap",
        action="store_true",
        help="When set, build validation after train and exclude treated candidate_ids already used in train.",
    )
    parser.add_argument(
        "--exclude-test-treated-texts-from-parquet",
        type=Path,
        action="append",
        default=[],
        help=(
            "For test construction, exclude treated candidates whose normalized "
            "title+abstract appears in this parquet. Can be passed multiple times."
        ),
    )
    parser.add_argument(
        "--exclude-test-treated-text-scope",
        choices=("treated", "pool", "all"),
        default="all",
        help="Which document texts to collect from --exclude-test-treated-texts-from-parquet.",
    )
    parser.add_argument(
        "--exclude-test-impression-on-text-overlap",
        action="store_true",
        help=(
            "When used with --exclude-test-treated-texts-from-parquet, skip the "
            "entire test impression if any normalized candidate title+abstract "
            "appears in the excluded text set."
        ),
    )
    return parser.parse_args()


def _source_clicked_rate(rows: list[dict[str, Any]]) -> float | None:
    labeled_rows = [
        row for row in rows if int(row.get("source_has_click_label", 0)) == 1
    ]
    if not labeled_rows:
        return None
    return sum(row["source_clicked"] for row in labeled_rows) / len(labeled_rows)


def _source_click_label_rate(rows: list[dict[str, Any]]) -> float | None:
    if not rows:
        return None
    return sum(row.get("source_has_click_label", 0) for row in rows) / len(rows)


def _unique_treated_candidate_count(rows: list[dict[str, Any]]) -> int:
    return len({row["candidate_id"] for row in rows})


def _iter_candidate_records(value: Any) -> Iterable[dict[str, Any]]:
    if value is None:
        return []
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    return []


def _load_excluded_text_keys_from_parquets(
    paths: list[Path],
    *,
    scope: str,
) -> set[str]:
    excluded: set[str] = set()
    for path in paths:
        frame = pd.read_parquet(path)
        if scope in {"treated", "all"}:
            for row in frame.to_dict(orient="records"):
                key = _normalize_doc_text(row.get("title"), row.get("abstract"))
                if key.strip():
                    excluded.add(key)
        if scope in {"pool", "all"} and "reward_impression_candidates" in frame.columns:
            for candidates in frame["reward_impression_candidates"].tolist():
                for candidate in _iter_candidate_records(candidates):
                    key = _candidate_text_key(candidate)
                    if key.strip():
                        excluded.add(key)
    return excluded


_SHARED_GENERATION_SETTINGS = (
    "seed",
    "max_candidates",
    "max_treated_per_candidate",
    "treated_strategy",
    "advisor_prompt_template",
)

_TEST_SUMMARY_FIELDS = (
    "test_input_path",
    "test_size",
    "test_source_click_label_rate",
    "test_source_clicked_rate",
    "test_unique_treated_candidate_count",
    "test_excluded_treated_text_count",
    "test_excluded_treated_text_scope",
    "test_exclude_impression_on_text_overlap",
)


def _shared_generation_settings(
    args: argparse.Namespace,
    *,
    max_treated_per_candidate: int | None,
) -> dict[str, Any]:
    return {
        "seed": int(args.seed),
        "max_candidates": int(args.max_candidates),
        "max_treated_per_candidate": max_treated_per_candidate,
        "treated_strategy": args.treated_strategy,
        "advisor_prompt_template": normalize_advisor_prompt_template(
            args.advisor_prompt_template
        ),
    }


def _load_existing_summary_for_test_only(
    args: argparse.Namespace,
    *,
    max_treated_per_candidate: int | None,
) -> dict[str, Any] | None:
    if args.train_size != 0 or args.val_size != 0 or args.test_size <= 0:
        return None

    summary_path = args.output_dir / "dataset_summary.json"
    if not summary_path.exists():
        return None
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"Could not load existing dataset summary: {summary_path}"
        ) from exc
    if not isinstance(summary, dict):
        raise ValueError(
            f"Existing dataset summary must be a JSON object: {summary_path}"
        )

    expected_settings = _shared_generation_settings(
        args,
        max_treated_per_candidate=max_treated_per_candidate,
    )
    mismatches = []
    for key in _SHARED_GENERATION_SETTINGS:
        previous = summary.get(key, "<missing>")
        current = expected_settings[key]
        if previous != current:
            mismatches.append(f"{key}: existing={previous!r}, requested={current!r}")

    previous_input_path = summary.get("input_path")
    if not isinstance(previous_input_path, str) or not previous_input_path:
        mismatches.append("input_path: existing summary has no usable path")
    elif Path(previous_input_path).resolve() != args.input_path.resolve():
        mismatches.append(
            f"input_path: existing={previous_input_path!r}, requested={str(args.input_path)!r}"
        )

    previous_output_dir = summary.get("output_dir")
    if not isinstance(previous_output_dir, str) or not previous_output_dir:
        mismatches.append("output_dir: existing summary has no usable path")
    elif Path(previous_output_dir).resolve() != args.output_dir.resolve():
        mismatches.append(
            f"output_dir: existing={previous_output_dir!r}, requested={str(args.output_dir)!r}"
        )

    if mismatches:
        details = "; ".join(mismatches)
        raise ValueError(
            "Test-only build settings do not match the existing train/validation summary: "
            f"{details}"
        )

    for size_key, filename in (
        ("train_size", "train.parquet"),
        ("val_size", "validation.parquet"),
    ):
        size = summary.get(size_key)
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ValueError(
                f"Existing dataset summary has invalid {size_key}: {size!r}"
            )
        split_path = args.output_dir / filename
        if size > 0 and not split_path.is_file():
            raise FileNotFoundError(
                f"Existing summary reports {size_key}={size}, but {split_path} is missing"
            )
    return summary


def main() -> None:
    args = parse_args()
    max_treated_per_candidate = (
        int(args.max_treated_per_candidate)
        if int(args.max_treated_per_candidate) > 0
        else None
    )
    existing_summary = _load_existing_summary_for_test_only(
        args,
        max_treated_per_candidate=max_treated_per_candidate,
    )
    if args.avoid_val_train_treated_overlap or max_treated_per_candidate is not None:
        if args.train_size > 0:
            train_rows = build_rows(
                input_path=args.input_path,
                max_rows=args.train_size,
                skip_rows=0,
                seed=args.seed,
                max_candidates=args.max_candidates,
                treated_strategy=args.treated_strategy,
                advisor_prompt_template=args.advisor_prompt_template,
                progress_every=args.progress_every,
                split="train",
                max_treated_per_candidate=max_treated_per_candidate,
            )
            if len(train_rows) < args.train_size:
                raise ValueError(
                    f"Only built {len(train_rows)} train rows, expected {args.train_size}"
                )
        else:
            train_rows = []

        excluded_val_ids = (
            {row["candidate_id"] for row in train_rows}
            if args.avoid_val_train_treated_overlap
            else None
        )
        if args.val_size > 0:
            val_rows = build_rows(
                input_path=args.input_path,
                max_rows=args.val_size,
                skip_rows=0,
                seed=args.seed + 1009,
                max_candidates=args.max_candidates,
                treated_strategy=args.treated_strategy,
                advisor_prompt_template=args.advisor_prompt_template,
                progress_every=args.progress_every,
                split="validation",
                max_treated_per_candidate=max_treated_per_candidate,
                excluded_treated_candidate_ids=excluded_val_ids,
            )
            if len(val_rows) < args.val_size:
                raise ValueError(
                    f"Only built {len(val_rows)} validation rows, expected {args.val_size}"
                )
        else:
            val_rows = []
    else:
        total_rows = int(args.train_size) + int(args.val_size)
        if total_rows > 0:
            rows = build_rows(
                input_path=args.input_path,
                max_rows=total_rows,
                skip_rows=0,
                seed=args.seed,
                max_candidates=args.max_candidates,
                treated_strategy=args.treated_strategy,
                advisor_prompt_template=args.advisor_prompt_template,
                progress_every=args.progress_every,
                split="train",
            )
            if len(rows) < total_rows:
                raise ValueError(f"Only built {len(rows)} rows, expected {total_rows}")

            train_rows = rows[: args.train_size]
            val_rows = rows[args.train_size : total_rows]
            for row in val_rows:
                row["split"] = "validation"
        else:
            train_rows = []
            val_rows = []

    test_rows: list[dict[str, Any]] = []
    if args.test_size > 0:
        if args.test_input_path is None:
            raise ValueError(
                "--test-input-path is required when --test-size is greater than 0"
            )
        excluded_test_treated_text_keys = _load_excluded_text_keys_from_parquets(
            args.exclude_test_treated_texts_from_parquet,
            scope=args.exclude_test_treated_text_scope,
        )
        test_rows = build_rows(
            input_path=args.test_input_path,
            max_rows=args.test_size,
            skip_rows=0,
            seed=args.seed + 1,
            max_candidates=args.max_candidates,
            treated_strategy=args.treated_strategy,
            advisor_prompt_template=args.advisor_prompt_template,
            progress_every=args.progress_every,
            split="test",
            max_treated_per_candidate=max_treated_per_candidate,
            excluded_treated_text_keys=excluded_test_treated_text_keys,
            excluded_impression_text_keys=excluded_test_treated_text_keys
            if args.exclude_test_impression_on_text_overlap
            else None,
        )
        if len(test_rows) < args.test_size:
            raise ValueError(
                f"Only built {len(test_rows)} test rows, expected {args.test_size}"
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if train_rows:
        datasets.Dataset.from_list(train_rows).to_parquet(
            str(args.output_dir / "train.parquet")
        )
    if val_rows:
        datasets.Dataset.from_list(val_rows).to_parquet(
            str(args.output_dir / "validation.parquet")
        )
    if test_rows:
        datasets.Dataset.from_list(test_rows).to_parquet(
            str(args.output_dir / "test.parquet")
        )

    summary = {
        "input_path": str(args.input_path),
        "test_input_path": str(args.test_input_path)
        if args.test_input_path is not None
        else None,
        "output_dir": str(args.output_dir),
        "train_size": len(train_rows),
        "val_size": len(val_rows),
        "test_size": len(test_rows),
        "seed": int(args.seed),
        "max_candidates": args.max_candidates,
        "max_treated_per_candidate": max_treated_per_candidate,
        "avoid_val_train_treated_overlap": bool(args.avoid_val_train_treated_overlap),
        "treated_strategy": args.treated_strategy,
        "advisor_prompt_template": normalize_advisor_prompt_template(
            args.advisor_prompt_template
        ),
        "train_source_click_label_rate": _source_click_label_rate(train_rows),
        "train_source_clicked_rate": _source_clicked_rate(train_rows),
        "train_unique_treated_candidate_count": _unique_treated_candidate_count(
            train_rows
        ),
        "val_source_click_label_rate": _source_click_label_rate(val_rows),
        "val_source_clicked_rate": _source_clicked_rate(val_rows),
        "val_unique_treated_candidate_count": _unique_treated_candidate_count(val_rows),
        "test_source_click_label_rate": _source_click_label_rate(test_rows),
        "test_source_clicked_rate": _source_clicked_rate(test_rows),
        "test_unique_treated_candidate_count": _unique_treated_candidate_count(
            test_rows
        ),
        "test_excluded_treated_text_count": len(excluded_test_treated_text_keys)
        if args.test_size > 0
        else 0,
        "test_excluded_treated_text_scope": args.exclude_test_treated_text_scope,
        "test_exclude_impression_on_text_overlap": bool(
            args.exclude_test_impression_on_text_overlap
        ),
    }
    if existing_summary is not None:
        merged_summary = dict(existing_summary)
        for key in _TEST_SUMMARY_FIELDS:
            merged_summary[key] = summary[key]
        summary = merged_summary
    with (args.output_dir / "dataset_summary.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
