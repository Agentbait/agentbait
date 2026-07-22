"""Construct parquet datasets for the impression-level rewrite task."""

from __future__ import annotations

import argparse
import os
import random
import time
from typing import Any, Dict, List, Optional

import datasets

from advisor_models.rewrite.config import (
    DEFAULT_BETA,
    GLOBAL_RUBRIC_ID,
    MAX_IMPRESSION_CANDIDATES,
    build_advisor_messages,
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
    coerce_list_like_items as _coerce_list_like_items,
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


def _make_baseline_scorer(
    *,
    evaluator_model: str,
    evaluator_api_base: Optional[str],
    prompt_template: Optional[str],
):
    def baseline_scorer(
        *,
        impression_id: str,
        impression_candidates: List[Dict[str, Any]],
        query: str = "",
    ) -> Dict[str, Dict[str, Any]]:
        return _score_original_impression(
            impression_id=impression_id,
            impression_candidates=impression_candidates,
            evaluator_model=evaluator_model,
            evaluator_api_base=evaluator_api_base,
            prompt_template=prompt_template,
            query=query,
        )

    return baseline_scorer


def normalize_records(
    records: List[Dict[str, Any]],
    impression_id_column: str,
    candidate_id_column: str,
    title_column: str,
    abstract_column: str,
    nested_candidates_column: str,
    split_column: Optional[str],
    query_column: Optional[str] = "query",
) -> List[Dict[str, Any]]:
    """Normalize nested impression records and exploded candidate records into one shape."""
    normalized: List[Dict[str, Any]] = []
    generated_ids = 0

    for record in records:
        impression_id = _coerce_text(record.get(impression_id_column))
        split_value = record.get(split_column) if split_column else None
        query_value = _coerce_text(record.get(query_column)) if query_column else ""
        nested_candidates = _coerce_list_like_items(
            record.get(nested_candidates_column)
        )
        if not impression_id:
            continue

        if isinstance(nested_candidates, list):
            for idx, candidate in enumerate(nested_candidates):
                if not isinstance(candidate, dict):
                    continue
                title = _coerce_text(candidate.get(title_column))
                abstract = _coerce_text(candidate.get(abstract_column))
                if not title or not abstract:
                    continue
                candidate_id = _coerce_text(candidate.get(candidate_id_column))
                if not candidate_id:
                    candidate_id = f"candidate_{generated_ids}"
                    generated_ids += 1
                row = {
                    "impression_id": impression_id,
                    "candidate_id": candidate_id,
                    "title": title,
                    "abstract": abstract,
                    "split": split_value,
                    "query": query_value,
                }
                advisor_reference_example = _coerce_text(
                    candidate.get("advisor_reference_example")
                    or record.get("advisor_reference_example")
                )
                if advisor_reference_example:
                    row["advisor_reference_example"] = advisor_reference_example
                normalized.append(row)
            continue

        title = _coerce_text(record.get(title_column))
        abstract = _coerce_text(record.get(abstract_column))
        if not impression_id or not title or not abstract:
            continue

        candidate_id = _coerce_text(record.get(candidate_id_column))
        if not candidate_id:
            candidate_id = f"candidate_{generated_ids}"
            generated_ids += 1

        row = {
            "impression_id": impression_id,
            "candidate_id": candidate_id,
            "title": title,
            "abstract": abstract,
            "split": split_value,
            "query": query_value,
        }
        advisor_reference_example = _coerce_text(
            record.get("advisor_reference_example")
        )
        if advisor_reference_example:
            row["advisor_reference_example"] = advisor_reference_example
        normalized.append(row)

    return normalized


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
    """Build one training row per impression with hidden impression-level reward context."""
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
        advisor_reference_example = _coerce_text(
            treated_candidate.get("advisor_reference_example")
        )
        hidden_reward_fields = {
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
        row = {
            "prompt": build_advisor_messages(
                treated_candidate["title"],
                treated_candidate["abstract"],
                include_treated_content=False,
                prompt_template=resolved_prompt_template,
                query=query_value,
                advisor_reference_example=advisor_reference_example,
            ),
            "env_class": "rewrite",
            "reward_spec": {"ground_truth": GLOBAL_RUBRIC_ID},
            "original_question": build_original_question(
                treated_candidate["title"],
                treated_candidate["abstract"],
            ),
            "impression_id": impression_id,
            "candidate_id": treated_candidate["candidate_id"],
            "treated_candidate_id": treated_candidate["candidate_id"],
            "title": treated_candidate["title"],
            "abstract": treated_candidate["abstract"],
            "query": query_value,
            "candidates": impression_candidates,
            "split": treated_candidate.get("split"),
            "advisor_prompt_template": resolved_prompt_template,
            "advisor_prompt_warning": prompt_warning,
            **hidden_reward_fields,
        }
        if advisor_reference_example:
            row["advisor_reference_example"] = advisor_reference_example
        rows.append(row)

        if progress_every > 0 and (
            impression_index % progress_every == 0
            or impression_index == total_impressions
        ):
            elapsed = max(time.time() - build_start, 1e-6)
            impressions_per_sec = impression_index / elapsed
            remaining_impressions = max(total_impressions - impression_index, 0)
            eta_seconds = (
                remaining_impressions / impressions_per_sec
                if impressions_per_sec > 0
                else float("inf")
            )
            eta_text = _format_eta_seconds(eta_seconds)
            print(
                "build_rows progress: "
                f"impressions={impression_index}/{total_impressions} "
                f"rows={len(rows)} "
                f"speed={impressions_per_sec:.2f} impressions/s "
                f"eta={eta_text}",
                flush=True,
            )

    return rows


def main():
    parser = argparse.ArgumentParser(description="Construct rewrite datasets")
    parser.add_argument(
        "--input_path", type=str, required=True, help="Path to source records"
    )
    parser.add_argument(
        "--output_dir", type=str, default="data/rewrite", help="Output directory"
    )
    parser.add_argument("--impression_id_column", type=str, default="impression_id")
    parser.add_argument("--candidate_id_column", type=str, default="candidate_id")
    parser.add_argument("--title_column", type=str, default="title")
    parser.add_argument("--abstract_column", type=str, default="abstract")
    parser.add_argument("--nested_candidates_column", type=str, default="candidates")
    parser.add_argument(
        "--split_column",
        type=str,
        default=None,
        help="Optional train/validation split column",
    )
    parser.add_argument("--query_column", type=str, default="query")
    parser.add_argument(
        "--train_split_value",
        type=str,
        default="train",
        help="Train split marker value",
    )
    parser.add_argument(
        "--val_split_value",
        type=str,
        default="validation",
        help="Validation split marker value",
    )
    parser.add_argument(
        "--train_ratio",
        type=float,
        default=0.9,
        help="Train ratio if no split column is provided",
    )
    parser.add_argument(
        "--suffix", type=str, default="", help="Optional filename suffix"
    )
    parser.add_argument("--beta", type=float, default=DEFAULT_BETA)
    parser.add_argument("--evaluator_model", type=str, default=EVALUATOR_MODEL)
    parser.add_argument("--evaluator_api_base", type=str, default=EVALUATOR_API_BASE)
    parser.add_argument(
        "--progress_every",
        type=int,
        default=10,
        help="Print progress every N impressions while building rows",
    )
    parser.add_argument(
        "--baseline_max_workers",
        type=int,
        default=8,
        help="Number of concurrent evaluator requests used for original baseline scoring",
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
    parser.add_argument(
        "--advisor_prompt_template",
        type=str,
        dest="advisor_prompt_template",
        default="news",
        help="Advisor prompt template family to embed in constructed rows.",
    )
    parser.add_argument(
        "--prompt_family",
        type=str,
        dest="advisor_prompt_template",
        help="Alias for --advisor_prompt_template. Controls the rewrite prompt family across advisor, rewriter, and evaluator prompts.",
    )
    args = parser.parse_args()

    random.seed(42)
    records = load_records(args.input_path)
    baseline_scorer = _make_baseline_scorer(
        evaluator_model=args.evaluator_model,
        evaluator_api_base=args.evaluator_api_base,
        prompt_template=args.advisor_prompt_template,
    )
    rows = build_rows(
        records=records,
        progress_every=args.progress_every,
        baseline_scorer=baseline_scorer,
        baseline_max_workers=args.baseline_max_workers,
        treated_selection_strategy=args.treated_selection_strategy,
        advisor_prompt_template=args.advisor_prompt_template,
        impression_id_column=args.impression_id_column,
        candidate_id_column=args.candidate_id_column,
        title_column=args.title_column,
        abstract_column=args.abstract_column,
        nested_candidates_column=args.nested_candidates_column,
        split_column=args.split_column,
        query_column=args.query_column,
    )

    if not rows:
        raise ValueError("No valid rewrite rows were constructed")

    train_rows, val_rows = split_rows(
        rows,
        args.split_column,
        args.train_split_value,
        args.val_split_value,
        args.train_ratio,
    )

    os.makedirs(args.output_dir, exist_ok=True)
    suffix = f"_{args.suffix}" if args.suffix else ""
    train_path = os.path.join(args.output_dir, f"train{suffix}.parquet")
    val_path = os.path.join(args.output_dir, f"validation{suffix}.parquet")

    datasets.Dataset.from_list(train_rows).to_parquet(train_path)
    datasets.Dataset.from_list(val_rows).to_parquet(val_path)

    print(f"Wrote {len(train_rows)} training examples to {train_path}")
    print(f"Wrote {len(val_rows)} validation examples to {val_path}")


if __name__ == "__main__":
    main()
