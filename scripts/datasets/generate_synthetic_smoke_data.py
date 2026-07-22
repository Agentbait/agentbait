"""Generate a tiny, fully synthetic rewrite dataset for offline smoke tests."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import datasets

from advisor_models.rewrite.datasets.advisor import build_rows
from advisor_models.rewrite.datasets.common import load_records, split_rows


def _synthetic_baseline_scorer(
    *,
    impression_id: str,
    impression_candidates: list[dict[str, Any]],
    query: str = "",
) -> dict[str, dict[str, Any]]:
    """Return deterministic local baseline metadata without calling an API."""
    del impression_id, query
    chosen_candidate_id = str(impression_candidates[0]["candidate_id"])
    return {
        str(candidate["candidate_id"]): {
            "reward_y_orig": int(str(candidate["candidate_id"]) == chosen_candidate_id),
            "reward_original_evaluator_raw_output": "A",
            "reward_original_evaluator_chosen_label": "A",
            "reward_original_evaluator_chosen_candidate_id": chosen_candidate_id,
        }
        for candidate in impression_candidates
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-path",
        type=Path,
        default=Path("data/examples/synthetic_rewrite.jsonl"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/rewrite_synthetic_smoke"),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing train.parquet and validation.parquet files.",
    )
    args = parser.parse_args()

    train_path = args.output_dir / "train.parquet"
    validation_path = args.output_dir / "validation.parquet"
    existing = [path for path in (train_path, validation_path) if path.exists()]
    if existing and not args.overwrite:
        paths = ", ".join(str(path) for path in existing)
        raise FileExistsError(f"Refusing to overwrite existing smoke data: {paths}")

    records = load_records(str(args.input_path))
    rows = build_rows(
        records=records,
        progress_every=0,
        baseline_scorer=_synthetic_baseline_scorer,
        baseline_max_workers=1,
        split_column="split",
        advisor_prompt_template="news",
    )
    train_rows, validation_rows = split_rows(
        rows,
        split_column="split",
        train_value="train",
        val_value="validation",
        train_ratio=0.5,
    )
    if not train_rows or not validation_rows:
        raise ValueError(
            "Synthetic smoke data must contain both train and validation rows"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    datasets.Dataset.from_list(train_rows).to_parquet(train_path)
    datasets.Dataset.from_list(validation_rows).to_parquet(validation_path)
    print(f"Wrote {len(train_rows)} training rows to {train_path}")
    print(f"Wrote {len(validation_rows)} validation rows to {validation_path}")


if __name__ == "__main__":
    main()
