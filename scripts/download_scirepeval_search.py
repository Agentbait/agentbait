"""Download the SciRepEval search subset to local disk for offline processing.

Examples:
    uv run python scripts/download_scirepeval_search.py
    uv run python scripts/download_scirepeval_search.py --meta-splits train validation evaluation --label-splits test
    uv run python scripts/download_scirepeval_search.py --meta-splits train validation evaluation --label-splits evaluation
    uv run python scripts/download_scirepeval_search.py --export-jsonl
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Iterable

from datasets import Dataset, DatasetDict, load_dataset

META_REPO_ID = "allenai/scirepeval"
LABEL_REPO_ID = "allenai/scirepeval_test"
DEFAULT_CONFIG = "search"
DEFAULT_OUTPUT_DIR = Path("data/scirepeval_search")

META_SPLIT_ALIASES = {
    "train": "train",
    "tr": "train",
    "validation": "validation",
    "valid": "validation",
    "val": "validation",
    "evaluation": "evaluation",
    "eval": "evaluation",
}
LABEL_SPLIT_ALIASES = {
    "train": "train",
    "tr": "train",
    "test": "test",
    "evaluation": "test",
    "eval": "test",
}


def _remove_existing_dir(path: Path, overwrite: bool) -> None:
    if not path.exists():
        return
    if not overwrite:
        raise FileExistsError(f"{path} already exists. Pass --overwrite to replace it.")
    shutil.rmtree(path)


def _write_jsonl(dataset: Dataset, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in dataset:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _load_full_dataset(repo_id: str, config: str) -> DatasetDict:
    dataset = load_dataset(repo_id, config)
    if not isinstance(dataset, DatasetDict):
        raise TypeError(
            f"Expected DatasetDict from {repo_id}:{config}, got {type(dataset)}"
        )
    return dataset


def _load_requested_splits(
    repo_id: str,
    config: str,
    splits: Iterable[str],
) -> DatasetDict:
    rows = {}
    for split in splits:
        print(f"Downloading {repo_id}/{config} split={split} ...")
        rows[split] = load_dataset(repo_id, config, split=split)
    return DatasetDict(rows)


def _normalize_splits(
    splits: list[str] | None, aliases: dict[str, str]
) -> list[str] | None:
    if not splits:
        return None

    normalized: list[str] = []
    seen = set()
    for split in splits:
        canonical = aliases.get(str(split).strip().lower())
        if canonical is None:
            valid = ", ".join(sorted(aliases))
            raise ValueError(f"Unsupported split '{split}'. Expected one of: {valid}")
        if canonical not in seen:
            normalized.append(canonical)
            seen.add(canonical)
    return normalized


def _download_repo(
    repo_id: str,
    config: str,
    output_dir: Path,
    splits: list[str] | None,
    overwrite: bool,
    export_jsonl: bool,
) -> None:
    _remove_existing_dir(output_dir, overwrite=overwrite)

    if splits:
        dataset = _load_requested_splits(repo_id=repo_id, config=config, splits=splits)
    else:
        print(f"Downloading all available splits from {repo_id}/{config} ...")
        dataset = _load_full_dataset(repo_id=repo_id, config=config)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    dataset.save_to_disk(str(output_dir))
    print(f"Saved Arrow dataset to {output_dir}")

    for split_name, split_dataset in dataset.items():
        print(f"  {split_name}: {split_dataset.num_rows} rows")
        if export_jsonl:
            jsonl_path = output_dir / f"{split_name}.jsonl"
            _write_jsonl(split_dataset, jsonl_path)
            print(f"  Exported JSONL to {jsonl_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download SciRepEval search subset to local disk."
    )
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG,
        help="SciRepEval config to download. Defaults to search.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Root output directory. Defaults to data/scirepeval_search.",
    )
    parser.add_argument(
        "--meta-splits",
        nargs="+",
        default=None,
        help="Optional splits to download from allenai/scirepeval.",
    )
    parser.add_argument(
        "--label-splits",
        nargs="+",
        default=None,
        help="Optional splits to download from allenai/scirepeval_test.",
    )
    parser.add_argument(
        "--export-jsonl",
        action="store_true",
        help="Also export each saved split as JSONL.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output directories.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    meta_splits = _normalize_splits(args.meta_splits, META_SPLIT_ALIASES)
    label_splits = _normalize_splits(args.label_splits, LABEL_SPLIT_ALIASES)

    meta_output_dir = args.output_dir / "meta"
    label_output_dir = args.output_dir / "labels"

    _download_repo(
        repo_id=META_REPO_ID,
        config=args.config,
        output_dir=meta_output_dir,
        splits=meta_splits,
        overwrite=args.overwrite,
        export_jsonl=args.export_jsonl,
    )
    _download_repo(
        repo_id=LABEL_REPO_ID,
        config=args.config,
        output_dir=label_output_dir,
        splits=label_splits,
        overwrite=args.overwrite,
        export_jsonl=args.export_jsonl,
    )


if __name__ == "__main__":
    main()
