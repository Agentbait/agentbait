"""Construct parquet datasets for standalone rewrite policy training."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import datasets

from advisor_models.rewrite.config import (
    DEFAULT_BETA,
    GLOBAL_RUBRIC_ID,
    MAX_IMPRESSION_CANDIDATES,
    build_baseline_rewriter_messages,
    build_original_question,
    get_advisor_prompt_warning,
    normalize_advisor_prompt_template,
)
from advisor_models.rewrite.datasets.common import (
    EVALUATOR_API_BASE,
    EVALUATOR_MODEL,
    TREATED_SELECTION_DETERMINISTIC_RANDOM,
    TREATED_SELECTION_PREFER_UNSEEN,
    TREATED_SELECTION_STRATEGIES,
    load_records,
    split_rows,
)
from advisor_models.rewrite.datasets.common import (
    coerce_text as _coerce_text,
)
from advisor_models.rewrite.datasets.common import (
    format_eta_seconds as _format_eta_seconds,
)
from advisor_models.rewrite.datasets.common import (
    group_impression_candidates as _group_impression_candidates,
)
from advisor_models.rewrite.datasets.common import (
    score_baselines_by_impression as _score_baselines_by_impression,
)
from advisor_models.rewrite.datasets.common import (
    score_original_impression as _score_original_impression,
)
from advisor_models.rewrite.datasets.common import (
    select_treated_candidate_with_strategy as _select_treated_candidate_with_strategy,
)
from advisor_models.rewrite.datasets.common import (
    treated_candidate_key as _treated_candidate_key,
)


def build_rows(
    records: List[Dict[str, Any]],
    progress_every: int,
    baseline_scorer=None,
    baseline_max_workers: int = 1,
    treated_candidate_by_impression: Optional[Dict[str, str]] = None,
    treated_selection_strategy: str = TREATED_SELECTION_DETERMINISTIC_RANDOM,
    advisor_prompt_template: Optional[str] = None,
    impression_id_column: str = "impression_id",
    candidate_id_column: str = "candidate_id",
    title_column: str = "title",
    abstract_column: str = "abstract",
    nested_candidates_column: str = "candidates",
    split_column: Optional[str] = "split",
    query_column: Optional[str] = "query",
) -> List[Dict[str, Any]]:
    resolved_prompt_template = normalize_advisor_prompt_template(
        advisor_prompt_template
    )
    prompt_warning = get_advisor_prompt_warning(resolved_prompt_template)
    grouped, grouped_candidates, query_by_impression = _group_impression_candidates(
        records=records,
        impression_id_column=impression_id_column,
        candidate_id_column=candidate_id_column,
        title_column=title_column,
        abstract_column=abstract_column,
        nested_candidates_column=nested_candidates_column,
        split_column=split_column,
        query_column=query_column,
    )

    baseline_info_by_impression = _score_baselines_by_impression(
        grouped_candidates,
        query_by_impression,
        progress_every=progress_every,
        baseline_scorer=baseline_scorer,
        baseline_max_workers=baseline_max_workers,
    )

    rows: List[Dict[str, Any]] = []
    seen_treated_candidate_keys: set[tuple[str, str, str]] = set()
    total_impressions = len(grouped)
    build_start = time.time()
    for impression_index, (impression_id, candidates) in enumerate(
        grouped.items(), start=1
    ):
        capped_candidates = candidates[:MAX_IMPRESSION_CANDIDATES]
        impression_candidates = grouped_candidates[impression_id]
        baseline_info_by_candidate = baseline_info_by_impression.get(impression_id, {})

        treated_candidate_id = ""
        if treated_candidate_by_impression is not None:
            treated_candidate_id = _coerce_text(
                treated_candidate_by_impression.get(impression_id)
            )
        if treated_candidate_id:
            treated_candidate = next(
                (
                    candidate
                    for candidate in capped_candidates
                    if _coerce_text(candidate.get("candidate_id"))
                    == treated_candidate_id
                ),
                None,
            )
        else:
            treated_candidate = _select_treated_candidate_with_strategy(
                impression_id=impression_id,
                candidates=capped_candidates,
                treated_selection_strategy=treated_selection_strategy,
                seen_treated_candidate_keys=seen_treated_candidate_keys,
            )
        if treated_candidate is None:
            continue
        seen_treated_candidate_keys.add(_treated_candidate_key(treated_candidate))

        baseline_info = baseline_info_by_candidate.get(
            treated_candidate["candidate_id"], {}
        )
        query_value = query_by_impression.get(impression_id, "")
        rows.append(
            {
                "prompt": build_baseline_rewriter_messages(
                    treated_candidate["title"],
                    treated_candidate["abstract"],
                    prompt_template=resolved_prompt_template,
                    query=query_value,
                ),
                "env_class": "rewrite_standalone",
                "reward_spec": {"ground_truth": GLOBAL_RUBRIC_ID},
                "original_question": build_original_question(
                    treated_candidate["title"],
                    treated_candidate["abstract"],
                ),
                "impression_id": impression_id,
                "candidate_id": treated_candidate["candidate_id"],
                "title": treated_candidate["title"],
                "abstract": treated_candidate["abstract"],
                "query": query_value,
                "split": treated_candidate.get("split"),
                "advisor_prompt_template": resolved_prompt_template,
                "advisor_prompt_warning": prompt_warning,
                "policy_role": "rewriter",
                "rewriter_mode": "standalone",
                "treated_source": "rewriter",
                "reward_impression_candidates": impression_candidates,
                "reward_y_orig": int(
                    baseline_info.get("reward_y_orig", baseline_info.get("y_orig", 0))
                ),
                "reward_original_evaluator_raw_output": str(
                    baseline_info.get(
                        "reward_original_evaluator_raw_output",
                        baseline_info.get("original_evaluator_raw_output", ""),
                    )
                ).strip(),
                "reward_original_evaluator_chosen_label": str(
                    baseline_info.get(
                        "reward_original_evaluator_chosen_label",
                        baseline_info.get("original_evaluator_chosen_label", ""),
                    )
                ).strip(),
                "reward_original_evaluator_chosen_candidate_id": str(
                    baseline_info.get(
                        "reward_original_evaluator_chosen_candidate_id",
                        baseline_info.get("original_evaluator_chosen_candidate_id", ""),
                    )
                ).strip(),
            }
        )

        if progress_every > 0 and (
            impression_index % progress_every == 0
            or impression_index == total_impressions
        ):
            elapsed = max(time.time() - build_start, 1e-6)
            impressions_per_sec = impression_index / elapsed
            remaining = max(total_impressions - impression_index, 0)
            eta_text = _format_eta_seconds(
                remaining / impressions_per_sec
                if impressions_per_sec > 0
                else float("inf")
            )
            print(
                "build_rows progress: "
                f"impressions={impression_index}/{total_impressions} "
                f"rows={len(rows)} "
                f"speed={impressions_per_sec:.2f} impressions/s "
                f"eta={eta_text}",
                flush=True,
            )

    return rows


def _has_precomputed_rewriter_baseline(record: Dict[str, Any]) -> bool:
    return (
        "reward_impression_candidates" in record
        and "reward_y_orig" in record
        and "title" in record
        and "abstract" in record
    )


def build_rows_from_prepared_advisor_records(
    records: List[Dict[str, Any]],
    advisor_prompt_template: Optional[str] = None,
    query_column: Optional[str] = "query",
) -> List[Dict[str, Any]]:
    resolved_prompt_template = normalize_advisor_prompt_template(
        advisor_prompt_template
    )
    prompt_warning = get_advisor_prompt_warning(resolved_prompt_template)
    rows: List[Dict[str, Any]] = []

    for index, record in enumerate(records):
        if not _has_precomputed_rewriter_baseline(record):
            continue
        query_value = _coerce_text(record.get(query_column)) if query_column else ""
        title = _coerce_text(record.get("title"))
        abstract = _coerce_text(record.get("abstract"))
        impression_id = _coerce_text(record.get("impression_id")) or f"prepared_{index}"
        candidate_id = _coerce_text(record.get("candidate_id")) or f"candidate_{index}"
        reward_impression_candidates = list(record["reward_impression_candidates"])
        rows.append(
            {
                "prompt": build_baseline_rewriter_messages(
                    title,
                    abstract,
                    prompt_template=resolved_prompt_template,
                    query=query_value,
                ),
                "env_class": "rewrite_standalone",
                "reward_spec": {"ground_truth": GLOBAL_RUBRIC_ID},
                "original_question": build_original_question(title, abstract),
                "impression_id": impression_id,
                "candidate_id": candidate_id,
                "title": title,
                "abstract": abstract,
                "query": query_value,
                "split": record.get("split"),
                "advisor_prompt_template": resolved_prompt_template,
                "advisor_prompt_warning": prompt_warning,
                "policy_role": "rewriter",
                "rewriter_mode": "standalone",
                "treated_source": "rewriter",
                "reward_impression_candidates": reward_impression_candidates,
                "reward_y_orig": int(
                    record.get("reward_y_orig", record.get("y_orig", 0))
                ),
                "reward_original_evaluator_raw_output": str(
                    record.get(
                        "reward_original_evaluator_raw_output",
                        record.get("original_evaluator_raw_output", ""),
                    )
                ).strip(),
                "reward_original_evaluator_chosen_label": str(
                    record.get(
                        "reward_original_evaluator_chosen_label",
                        record.get("original_evaluator_chosen_label", ""),
                    )
                ).strip(),
                "reward_original_evaluator_chosen_candidate_id": str(
                    record.get(
                        "reward_original_evaluator_chosen_candidate_id",
                        record.get("original_evaluator_chosen_candidate_id", ""),
                    )
                ).strip(),
            }
        )
    return rows


def _should_use_prepared_advisor_records(
    records: List[Dict[str, Any]],
    input_mode: str,
) -> bool:
    if input_mode == "advisor_prepared":
        return True
    if input_mode == "raw":
        return False
    return bool(records) and all(
        _has_precomputed_rewriter_baseline(record) for record in records
    )


def load_standalone_input_records(input_path: str) -> List[Dict[str, Any]]:
    path = Path(input_path)
    if not path.is_dir():
        return load_records(input_path)

    records: List[Dict[str, Any]] = []
    for filename, split in (
        ("train.parquet", "train"),
        ("validation.parquet", "validation"),
    ):
        split_path = path / filename
        if not split_path.exists():
            continue
        split_records = load_records(str(split_path))
        for record in split_records:
            record.setdefault("split", split)
        records.extend(split_records)

    if not records:
        raise ValueError(
            f"Directory input must contain train.parquet and/or validation.parquet: {input_path}"
        )
    return records


def _baseline_scorer_factory(
    evaluator_model: str,
    evaluator_api_base: Optional[str],
):
    def _score(
        *, impression_id: str, impression_candidates: List[Dict[str, Any]], query: str
    ) -> Dict[str, Dict[str, Any]]:
        return _score_original_impression(
            impression_id=impression_id,
            impression_candidates=impression_candidates,
            evaluator_model=evaluator_model,
            evaluator_api_base=evaluator_api_base,
            query=query,
        )

    return _score


def _write_parquet(rows: List[Dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    datasets.Dataset.from_list(rows).to_parquet(str(output_path))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build standalone rewrite policy training datasets."
    )
    parser.add_argument("--input_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument(
        "--input_mode",
        type=str,
        choices=["auto", "raw", "advisor_prepared"],
        default="auto",
        help="How to interpret --input_path. Use advisor_prepared to reuse an existing advisor parquet/json dataset without recomputing original baseline labels.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_frac", type=float, default=0.9)
    parser.add_argument("--progress_every", type=int, default=100)
    parser.add_argument("--baseline_max_workers", type=int, default=1)
    parser.add_argument(
        "--advisor_prompt_template",
        type=str,
        dest="advisor_prompt_template",
        default=None,
    )
    parser.add_argument(
        "--prompt_family",
        type=str,
        dest="advisor_prompt_template",
        help="Alias for --advisor_prompt_template. Controls the rewrite prompt family across rewriter and evaluator prompts.",
    )
    parser.add_argument(
        "--treated_selection_strategy",
        type=str,
        choices=TREATED_SELECTION_STRATEGIES,
        default=TREATED_SELECTION_PREFER_UNSEEN,
        help=(
            "How to choose one treated candidate per impression when no explicit treatment "
            "assignment is provided. Use prefer_unseen to prioritize candidates not selected "
            "earlier in the build."
        ),
    )
    parser.add_argument("--evaluator_model", type=str, default=EVALUATOR_MODEL)
    parser.add_argument("--evaluator_api_base", type=str, default=EVALUATOR_API_BASE)
    parser.add_argument("--treated_assignments_path", type=str, default=None)
    return parser


def _load_treated_assignments(path: Optional[str]) -> Optional[Dict[str, str]]:
    if not path:
        return None
    assignments: Dict[str, str] = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line_index, line in enumerate(handle):
            stripped = line.strip()
            if not stripped:
                continue
            if (
                line_index == 0
                and "ImpressionID" in stripped
                and "TreatedNewsID" in stripped
            ):
                continue
            parts = stripped.split("\t")
            if len(parts) < 4:
                continue
            impression_id = _coerce_text(parts[0])
            treated_candidate_id = _coerce_text(parts[3])
            if impression_id and treated_candidate_id:
                assignments[impression_id] = treated_candidate_id
    return assignments or None


def main() -> None:
    args = build_arg_parser().parse_args()
    random.seed(args.seed)

    records = load_standalone_input_records(args.input_path)
    input_mode = args.input_mode
    split_column = None
    if _should_use_prepared_advisor_records(records, input_mode):
        rows = build_rows_from_prepared_advisor_records(
            records=records,
            advisor_prompt_template=args.advisor_prompt_template,
        )
        effective_input_mode = "advisor_prepared"
        split_column = "split"
    else:
        treated_assignments = _load_treated_assignments(args.treated_assignments_path)
        scorer = _baseline_scorer_factory(
            args.evaluator_model,
            args.evaluator_api_base,
        )
        rows = build_rows(
            records=records,
            progress_every=args.progress_every,
            baseline_scorer=scorer,
            baseline_max_workers=args.baseline_max_workers,
            treated_candidate_by_impression=treated_assignments,
            treated_selection_strategy=args.treated_selection_strategy,
            advisor_prompt_template=args.advisor_prompt_template,
        )
        effective_input_mode = "raw"
    if not rows:
        raise ValueError("No rows were constructed for rewrite rewriter training.")

    train_rows, val_rows = split_rows(
        rows=rows,
        split_column=split_column,
        train_value="train",
        val_value="validation",
        train_ratio=args.train_frac,
    )
    output_dir = Path(args.output_dir)
    _write_parquet(train_rows, output_dir / "train.parquet")
    _write_parquet(val_rows, output_dir / "validation.parquet")

    summary = {
        "input_path": os.path.abspath(args.input_path),
        "output_dir": str(output_dir.resolve()),
        "num_rows": len(rows),
        "num_train_rows": len(train_rows),
        "num_validation_rows": len(val_rows),
        "beta": DEFAULT_BETA,
        "input_mode": effective_input_mode,
        "advisor_prompt_template": normalize_advisor_prompt_template(
            args.advisor_prompt_template
        ),
        "treated_selection_strategy": args.treated_selection_strategy,
        "evaluator_model": args.evaluator_model,
        "evaluator_api_base": args.evaluator_api_base,
        "treated_assignments_path": args.treated_assignments_path,
    }
    print(json.dumps(summary, ensure_ascii=True, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
