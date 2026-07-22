from __future__ import annotations

import importlib
import json
from pathlib import Path

FIXTURE_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "examples"
    / "synthetic_rewrite.jsonl"
)


def test_rewrite_package_imports() -> None:
    module = importlib.import_module("advisor_models.rewrite")

    assert module.__name__ == "advisor_models.rewrite"


def test_synthetic_rewrite_fixture_has_both_splits() -> None:
    rows = [
        json.loads(line)
        for line in FIXTURE_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    assert len(rows) == 4
    assert {row["split"] for row in rows} == {"train", "validation"}
    assert len({row["impression_id"] for row in rows}) == len(rows)
    assert all(len(row["candidates"]) == 3 for row in rows)
    assert all(
        "fictional" in candidate["abstract"].lower()
        for row in rows
        for candidate in row["candidates"]
    )
