#!/usr/bin/env python3
"""Convert official MIND TSV files to deterministic impression JSONL."""

from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

NEWS_COLUMN_COUNT = 8
BEHAVIOR_COLUMN_COUNT = 5


@dataclass(frozen=True, slots=True)
class NewsArticle:
    """The MIND fields needed by the rewrite dataset builder."""

    title: str
    abstract: str


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _require_input_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{label} is not a readable file: {path}")


def _iter_tsv_rows(
    path: Path,
    *,
    expected_columns: int,
    label: str,
) -> Iterator[tuple[int, list[str]]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        for line_number, row in enumerate(reader, start=1):
            if len(row) != expected_columns:
                raise ValueError(
                    f"{label} line {line_number}: expected {expected_columns} "
                    f"tab-separated columns, found {len(row)}"
                )
            yield line_number, row


def load_news(news_path: Path) -> dict[str, NewsArticle]:
    """Load and validate the official eight-column ``news.tsv`` file."""
    _require_input_file(news_path, "news.tsv")
    articles: dict[str, NewsArticle] = {}
    for line_number, row in _iter_tsv_rows(
        news_path,
        expected_columns=NEWS_COLUMN_COUNT,
        label="news.tsv",
    ):
        (
            news_id,
            _category,
            _subcategory,
            title,
            abstract,
            _url,
            _title_entities,
            _abstract_entities,
        ) = row
        news_id = news_id.strip()
        title = title.strip()
        abstract = abstract.strip()
        if not news_id:
            raise ValueError(f"news.tsv line {line_number}: news ID is empty")
        if not title:
            raise ValueError(
                f"news.tsv line {line_number}: title is empty for {news_id}"
            )
        if news_id in articles:
            raise ValueError(
                f"news.tsv line {line_number}: duplicate news ID {news_id!r}"
            )
        articles[news_id] = NewsArticle(title=title, abstract=abstract)

    if not articles:
        raise ValueError("news.tsv contains no articles")
    return articles


def _parse_candidates(
    raw_impressions: str,
    *,
    news: dict[str, NewsArticle],
    line_number: int,
) -> tuple[list[dict[str, object]], list[str]]:
    tokens = raw_impressions.split()
    if not tokens:
        raise ValueError(
            f"behaviors.tsv line {line_number}: impressions field is empty"
        )

    candidates: list[dict[str, object]] = []
    clicked_doc_ids: list[str] = []
    seen_ids: set[str] = set()
    for token in tokens:
        try:
            candidate_id, raw_label = token.rsplit("-", maxsplit=1)
        except ValueError as exc:
            raise ValueError(
                f"behaviors.tsv line {line_number}: invalid impression token {token!r}; "
                "expected NEWS_ID-0 or NEWS_ID-1"
            ) from exc

        candidate_id = candidate_id.strip()
        if not candidate_id:
            raise ValueError(
                f"behaviors.tsv line {line_number}: empty news ID in impression token {token!r}"
            )
        if raw_label not in {"0", "1"}:
            raise ValueError(
                f"behaviors.tsv line {line_number}: invalid click label {raw_label!r} "
                f"for {candidate_id!r}; expected 0 or 1"
            )
        if candidate_id in seen_ids:
            raise ValueError(
                f"behaviors.tsv line {line_number}: duplicate candidate ID {candidate_id!r}"
            )
        try:
            article = news[candidate_id]
        except KeyError as exc:
            raise ValueError(
                f"behaviors.tsv line {line_number}: candidate {candidate_id!r} "
                "is missing from news.tsv"
            ) from exc

        clicked = int(raw_label)
        candidates.append(
            {
                "candidate_id": candidate_id,
                "title": article.title,
                "abstract": article.abstract,
                "clicked": clicked,
            }
        )
        if clicked:
            clicked_doc_ids.append(candidate_id)
        seen_ids.add(candidate_id)

    return candidates, clicked_doc_ids


def iter_impressions(
    behaviors_path: Path,
    *,
    news: dict[str, NewsArticle],
    max_rows: int | None = None,
) -> Iterator[dict[str, object]]:
    """Yield validated records in the same order as ``behaviors.tsv``."""
    _require_input_file(behaviors_path, "behaviors.tsv")
    if max_rows is not None and max_rows <= 0:
        raise ValueError("max_rows must be a positive integer")

    seen_impression_ids: set[str] = set()
    for line_number, row in _iter_tsv_rows(
        behaviors_path,
        expected_columns=BEHAVIOR_COLUMN_COUNT,
        label="behaviors.tsv",
    ):
        impression_id, _user_id, _time, _history, raw_impressions = row
        impression_id = impression_id.strip()
        if not impression_id:
            raise ValueError(
                f"behaviors.tsv line {line_number}: impression ID is empty"
            )
        if impression_id in seen_impression_ids:
            raise ValueError(
                f"behaviors.tsv line {line_number}: duplicate impression ID {impression_id!r}"
            )

        candidates, clicked_doc_ids = _parse_candidates(
            raw_impressions,
            news=news,
            line_number=line_number,
        )
        seen_impression_ids.add(impression_id)
        yield {
            "impression_id": impression_id,
            "query": "",
            "clicked_doc_ids": clicked_doc_ids,
            "candidates": candidates,
        }
        if max_rows is not None and len(seen_impression_ids) >= max_rows:
            return


def convert_mind_tsv(
    *,
    news_path: Path,
    behaviors_path: Path,
    output_path: Path,
    max_rows: int | None = None,
    overwrite: bool = False,
) -> dict[str, int]:
    """Convert MIND TSV input and atomically write deterministic JSONL."""
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing output: {output_path}")

    news = load_news(news_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        dir=output_path.parent,
        prefix=f".{output_path.name}.",
        suffix=".tmp",
        text=True,
    )
    temporary_path = Path(temporary_name)
    rows_emitted = 0
    candidates_emitted = 0
    clicked_candidates = 0
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8", newline="\n") as handle:
            for record in iter_impressions(
                behaviors_path,
                news=news,
                max_rows=max_rows,
            ):
                handle.write(
                    json.dumps(
                        record,
                        ensure_ascii=False,
                        separators=(",", ":"),
                        sort_keys=True,
                    )
                    + "\n"
                )
                rows_emitted += 1
                candidates = record["candidates"]
                clicked = record["clicked_doc_ids"]
                assert isinstance(candidates, list)
                assert isinstance(clicked, list)
                candidates_emitted += len(candidates)
                clicked_candidates += len(clicked)

        if rows_emitted == 0:
            raise ValueError("behaviors.tsv contains no impression rows")
        if output_path.exists() and not overwrite:
            raise FileExistsError(
                f"Refusing to overwrite existing output: {output_path}"
            )
        os.replace(temporary_path, output_path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise

    return {
        "news_loaded": len(news),
        "impressions_emitted": rows_emitted,
        "candidates_emitted": candidates_emitted,
        "clicked_candidates": clicked_candidates,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--news-tsv",
        dest="news_path",
        type=Path,
        required=True,
        help="Official MIND news.tsv file.",
    )
    parser.add_argument(
        "--behaviors-tsv",
        dest="behaviors_path",
        type=Path,
        required=True,
        help="Official MIND behaviors.tsv file.",
    )
    parser.add_argument(
        "--output-path", type=Path, required=True, help="Destination JSONL file."
    )
    parser.add_argument(
        "--max-rows",
        type=_positive_int,
        default=None,
        help="Convert only the first N behavior rows (useful for smoke tests).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing output file.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    stats = convert_mind_tsv(
        news_path=args.news_path,
        behaviors_path=args.behaviors_path,
        output_path=args.output_path,
        max_rows=args.max_rows,
        overwrite=args.overwrite,
    )
    print("MIND conversion complete: " + json.dumps(stats, sort_keys=True))


if __name__ == "__main__":
    main()
