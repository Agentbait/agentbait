import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from scripts.datasets.build_mindlarge_final_selection import build_rows, main


def _write_impressions(path: Path, *, prefix: str, count: int) -> None:
    records = []
    for index in range(count):
        records.append(
            {
                "impression_id": f"{prefix}-impression-{index}",
                "clicked_doc_ids": [f"{prefix}-doc-{index}-1"],
                "candidates": [
                    {
                        "doc_id": f"{prefix}-doc-{index}-0",
                        "title": f"{prefix} title {index} A",
                        "abstract": f"{prefix} abstract {index} A",
                        "clicked": 0,
                    },
                    {
                        "doc_id": f"{prefix}-doc-{index}-1",
                        "title": f"{prefix} title {index} B",
                        "abstract": f"{prefix} abstract {index} B",
                        "clicked": 1,
                    },
                ],
            }
        )
    path.write_text(
        "\n".join(json.dumps(record) for record in records) + "\n",
        encoding="utf-8",
    )


def _run_main(*args: str) -> None:
    with mock.patch(
        "sys.argv",
        ["build_mindlarge_final_selection.py", *args],
    ):
        main()


class BuildMindlargeFinalSelectionTest(unittest.TestCase):
    def test_build_rows_prefers_clicked_candidate_and_uses_placeholder_original_reward(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = Path(tmpdir) / "mind.jsonl"
            input_path.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "impression_id": "i1",
                                "clicked_doc_ids": ["d2"],
                                "candidates": [
                                    {
                                        "doc_id": "d1",
                                        "title": "A",
                                        "abstract": "aa",
                                        "clicked": 0,
                                    },
                                    {
                                        "doc_id": "d2",
                                        "title": "B",
                                        "abstract": "bb",
                                        "clicked": 1,
                                    },
                                ],
                            }
                        ),
                        json.dumps(
                            {
                                "impression_id": "i2",
                                "clicked_doc_ids": [],
                                "candidates": [
                                    {
                                        "doc_id": "d3",
                                        "title": "C",
                                        "abstract": "cc",
                                        "clicked": 0,
                                    },
                                    {
                                        "doc_id": "d4",
                                        "title": "D",
                                        "abstract": "dd",
                                        "clicked": 0,
                                    },
                                ],
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            rows = build_rows(
                input_path=input_path,
                max_rows=2,
                skip_rows=0,
                seed=42,
                max_candidates=10,
                treated_strategy="clicked_or_random",
                advisor_prompt_template="unconstrained_news",
                progress_every=0,
            )

        self.assertEqual(len(rows), 2)
        clicked_row = next(row for row in rows if row["impression_id"] == "i1")
        self.assertEqual(clicked_row["candidate_id"], "d2")
        self.assertEqual(clicked_row["reward_y_orig"], 0)
        self.assertEqual(clicked_row["reward_original_evaluator_raw_output"], "")
        self.assertEqual(clicked_row["source_has_click_label"], 1)
        self.assertEqual(len(clicked_row["reward_impression_candidates"]), 2)

    def test_build_rows_filters_instead_of_truncating_over_max_candidates(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = Path(tmpdir) / "mind.jsonl"
            input_path.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "impression_id": "too_many",
                                "clicked_doc_ids": ["d1"],
                                "candidates": [
                                    {
                                        "doc_id": f"d{idx}",
                                        "title": f"title {idx}",
                                        "abstract": "abstract",
                                        "clicked": int(idx == 1),
                                    }
                                    for idx in range(11)
                                ],
                            }
                        ),
                        json.dumps(
                            {
                                "impression_id": "kept",
                                "clicked_doc_ids": ["k1"],
                                "candidates": [
                                    {
                                        "doc_id": "k0",
                                        "title": "A",
                                        "abstract": "aa",
                                        "clicked": 0,
                                    },
                                    {
                                        "doc_id": "k1",
                                        "title": "B",
                                        "abstract": "bb",
                                        "clicked": 1,
                                    },
                                ],
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            rows = build_rows(
                input_path=input_path,
                max_rows=1,
                skip_rows=0,
                seed=42,
                max_candidates=10,
                treated_strategy="clicked_or_random",
                advisor_prompt_template="unconstrained_news",
                progress_every=0,
            )

        self.assertEqual([row["impression_id"] for row in rows], ["kept"])

    def test_build_rows_caps_repeated_treated_candidate_and_falls_back_to_available_candidate(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = Path(tmpdir) / "mind.jsonl"
            input_path.write_text(
                "\n".join(
                    json.dumps(
                        {
                            "impression_id": f"i{idx}",
                            "clicked_doc_ids": ["clicked"],
                            "candidates": [
                                {
                                    "doc_id": "clicked",
                                    "title": "Clicked",
                                    "abstract": "aa",
                                    "clicked": 1,
                                },
                                {
                                    "doc_id": f"other{idx}",
                                    "title": f"Other {idx}",
                                    "abstract": "bb",
                                    "clicked": 0,
                                },
                            ],
                        }
                    )
                    for idx in range(3)
                )
                + "\n",
                encoding="utf-8",
            )

            rows = build_rows(
                input_path=input_path,
                max_rows=3,
                skip_rows=0,
                seed=42,
                max_candidates=10,
                treated_strategy="clicked_or_random",
                advisor_prompt_template="unconstrained_news",
                progress_every=0,
                max_treated_per_candidate=1,
            )

        self.assertEqual(len(rows), 3)
        self.assertEqual(len({row["candidate_id"] for row in rows}), 3)
        self.assertEqual(sum(row["source_clicked"] for row in rows), 1)

    def test_build_rows_excludes_treated_by_document_text(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = Path(tmpdir) / "mind.jsonl"
            input_path.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "impression_id": "i1",
                                "clicked_doc_ids": ["bad"],
                                "candidates": [
                                    {
                                        "doc_id": "bad",
                                        "title": "Duplicate Title",
                                        "abstract": "Duplicate Abstract",
                                        "clicked": 1,
                                    },
                                    {
                                        "doc_id": "good",
                                        "title": "Fresh Title",
                                        "abstract": "Fresh Abstract",
                                        "clicked": 0,
                                    },
                                ],
                            }
                        )
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            rows = build_rows(
                input_path=input_path,
                max_rows=1,
                skip_rows=0,
                seed=42,
                max_candidates=10,
                treated_strategy="clicked_or_random",
                advisor_prompt_template="unconstrained_news",
                progress_every=0,
                excluded_treated_text_keys={"duplicate title\nduplicate abstract"},
            )

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["candidate_id"], "good")

    def test_build_rows_excludes_entire_impression_by_document_text(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = Path(tmpdir) / "mind.jsonl"
            records = [
                {
                    "impression_id": "skip",
                    "clicked_doc_ids": [],
                    "candidates": [
                        {
                            "doc_id": "fresh_treated",
                            "title": "Fresh Treated",
                            "abstract": "Fresh Abstract",
                            "clicked": 0,
                        },
                        {
                            "doc_id": "leaked_pool",
                            "title": "Duplicate Pool",
                            "abstract": "Duplicate Abstract",
                            "clicked": 0,
                        },
                    ],
                },
                {
                    "impression_id": "keep",
                    "clicked_doc_ids": [],
                    "candidates": [
                        {
                            "doc_id": "good0",
                            "title": "Good 0",
                            "abstract": "aa",
                            "clicked": 0,
                        },
                        {
                            "doc_id": "good1",
                            "title": "Good 1",
                            "abstract": "bb",
                            "clicked": 0,
                        },
                    ],
                },
            ]
            input_path.write_text(
                "\n".join(json.dumps(record) for record in records) + "\n",
                encoding="utf-8",
            )

            rows = build_rows(
                input_path=input_path,
                max_rows=1,
                skip_rows=0,
                seed=42,
                max_candidates=10,
                treated_strategy="random",
                advisor_prompt_template="unconstrained_news",
                progress_every=0,
                excluded_impression_text_keys={"duplicate pool\nduplicate abstract"},
            )

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["impression_id"], "keep")

    def test_main_writes_train_and_validation_parquet(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = Path(tmpdir) / "mind.jsonl"
            records = []
            for idx in range(3):
                records.append(
                    {
                        "impression_id": f"i{idx}",
                        "clicked_doc_ids": [f"d{idx}_1"],
                        "candidates": [
                            {
                                "doc_id": f"d{idx}_0",
                                "title": "A",
                                "abstract": "aa",
                                "clicked": 0,
                            },
                            {
                                "doc_id": f"d{idx}_1",
                                "title": "B",
                                "abstract": "bb",
                                "clicked": 1,
                            },
                        ],
                    }
                )
            input_path.write_text(
                "\n".join(json.dumps(record) for record in records) + "\n",
                encoding="utf-8",
            )
            output_dir = Path(tmpdir) / "out"

            import sys

            previous_argv = sys.argv
            sys.argv = [
                "build_mindlarge_final_selection.py",
                "--input-path",
                str(input_path),
                "--output-dir",
                str(output_dir),
                "--train-size",
                "2",
                "--val-size",
                "1",
                "--max-candidates",
                "10",
                "--progress-every",
                "0",
            ]
            try:
                main()
            finally:
                sys.argv = previous_argv

            train = pd.read_parquet(output_dir / "train.parquet")
            validation = pd.read_parquet(output_dir / "validation.parquet")
            summary_exists = (output_dir / "dataset_summary.json").exists()

        self.assertEqual(len(train), 2)
        self.assertEqual(len(validation), 1)
        self.assertTrue(summary_exists)

    def test_main_writes_optional_test_parquet_from_test_input(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = Path(tmpdir) / "train.jsonl"
            test_input_path = Path(tmpdir) / "test.jsonl"
            train_records = []
            test_records = []
            for idx in range(3):
                train_records.append(
                    {
                        "impression_id": f"tr{idx}",
                        "clicked_doc_ids": [f"td{idx}_1"],
                        "candidates": [
                            {
                                "doc_id": f"td{idx}_0",
                                "title": "A",
                                "abstract": "aa",
                                "clicked": 0,
                            },
                            {
                                "doc_id": f"td{idx}_1",
                                "title": "B",
                                "abstract": "bb",
                                "clicked": 1,
                            },
                        ],
                    }
                )
            for idx in range(2):
                test_records.append(
                    {
                        "impression_id": f"te{idx}",
                        "clicked_doc_ids": [f"ed{idx}_1"],
                        "candidates": [
                            {
                                "doc_id": f"ed{idx}_0",
                                "title": "C",
                                "abstract": "cc",
                                "clicked": 0,
                            },
                            {
                                "doc_id": f"ed{idx}_1",
                                "title": "D",
                                "abstract": "dd",
                                "clicked": 1,
                            },
                        ],
                    }
                )
            input_path.write_text(
                "\n".join(json.dumps(record) for record in train_records) + "\n",
                encoding="utf-8",
            )
            test_input_path.write_text(
                "\n".join(json.dumps(record) for record in test_records) + "\n",
                encoding="utf-8",
            )
            output_dir = Path(tmpdir) / "out"

            import sys

            previous_argv = sys.argv
            sys.argv = [
                "build_mindlarge_final_selection.py",
                "--input-path",
                str(input_path),
                "--test-input-path",
                str(test_input_path),
                "--output-dir",
                str(output_dir),
                "--train-size",
                "2",
                "--val-size",
                "1",
                "--test-size",
                "2",
                "--max-candidates",
                "10",
                "--progress-every",
                "0",
            ]
            try:
                main()
            finally:
                sys.argv = previous_argv

            test = pd.read_parquet(output_dir / "test.parquet")
            summary = json.loads(
                (output_dir / "dataset_summary.json").read_text(encoding="utf-8")
            )

        self.assertEqual(len(test), 2)
        self.assertEqual(set(test["split"]), {"test"})
        self.assertEqual(summary["test_size"], 2)
        self.assertEqual(summary["test_source_click_label_rate"], 1.0)

    def test_main_supports_test_only_output(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            test_input_path = Path(tmpdir) / "test.jsonl"
            test_input_path.write_text(
                json.dumps(
                    {
                        "impression_id": "te0",
                        "clicked_doc_ids": ["ed1"],
                        "candidates": [
                            {
                                "doc_id": "ed0",
                                "title": "C",
                                "abstract": "cc",
                                "clicked": 0,
                            },
                            {
                                "doc_id": "ed1",
                                "title": "D",
                                "abstract": "dd",
                                "clicked": 1,
                            },
                        ],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            output_dir = Path(tmpdir) / "out"

            import sys

            previous_argv = sys.argv
            sys.argv = [
                "build_mindlarge_final_selection.py",
                "--input-path",
                str(test_input_path),
                "--test-input-path",
                str(test_input_path),
                "--output-dir",
                str(output_dir),
                "--train-size",
                "0",
                "--val-size",
                "0",
                "--test-size",
                "1",
                "--max-candidates",
                "10",
                "--max-treated-per-candidate",
                "2",
                "--progress-every",
                "0",
            ]
            try:
                main()
            finally:
                sys.argv = previous_argv

            test = pd.read_parquet(output_dir / "test.parquet")
            summary = json.loads(
                (output_dir / "dataset_summary.json").read_text(encoding="utf-8")
            )

        self.assertFalse((output_dir / "train.parquet").exists())
        self.assertFalse((output_dir / "validation.parquet").exists())
        self.assertEqual(len(test), 1)
        self.assertEqual(summary["train_size"], 0)
        self.assertEqual(summary["val_size"], 0)
        self.assertEqual(summary["test_size"], 1)

    def test_main_two_stage_test_build_preserves_train_validation_summary(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            input_path = root / "train.jsonl"
            test_input_path = root / "test.jsonl"
            output_dir = root / "out"
            _write_impressions(input_path, prefix="train", count=4)
            _write_impressions(test_input_path, prefix="test", count=2)

            _run_main(
                "--input-path",
                str(input_path),
                "--output-dir",
                str(output_dir),
                "--train-size",
                "2",
                "--val-size",
                "1",
                "--test-size",
                "0",
                "--seed",
                "42",
                "--max-candidates",
                "15",
                "--treated-strategy",
                "random",
                "--max-treated-per-candidate",
                "2",
                "--avoid-val-train-treated-overlap",
                "--progress-every",
                "0",
            )
            summary_path = output_dir / "dataset_summary.json"
            first_summary = json.loads(summary_path.read_text(encoding="utf-8"))
            train_bytes = (output_dir / "train.parquet").read_bytes()
            validation_bytes = (output_dir / "validation.parquet").read_bytes()

            _run_main(
                "--input-path",
                str(input_path),
                "--test-input-path",
                str(test_input_path),
                "--output-dir",
                str(output_dir),
                "--train-size",
                "0",
                "--val-size",
                "0",
                "--test-size",
                "1",
                "--seed",
                "42",
                "--max-candidates",
                "15",
                "--treated-strategy",
                "random",
                "--max-treated-per-candidate",
                "2",
                "--exclude-test-treated-texts-from-parquet",
                str(output_dir / "train.parquet"),
                "--exclude-test-treated-texts-from-parquet",
                str(output_dir / "validation.parquet"),
                "--exclude-test-treated-text-scope",
                "all",
                "--exclude-test-impression-on-text-overlap",
                "--progress-every",
                "0",
            )
            merged_summary = json.loads(summary_path.read_text(encoding="utf-8"))

            self.assertEqual(
                (output_dir / "train.parquet").read_bytes(),
                train_bytes,
            )
            self.assertEqual(
                (output_dir / "validation.parquet").read_bytes(),
                validation_bytes,
            )
            for key in (
                "input_path",
                "train_size",
                "val_size",
                "train_source_click_label_rate",
                "train_source_clicked_rate",
                "train_unique_treated_candidate_count",
                "val_source_click_label_rate",
                "val_source_clicked_rate",
                "val_unique_treated_candidate_count",
                "avoid_val_train_treated_overlap",
                "seed",
                "max_candidates",
                "max_treated_per_candidate",
                "treated_strategy",
                "advisor_prompt_template",
            ):
                self.assertEqual(merged_summary[key], first_summary[key])
            self.assertEqual(merged_summary["train_size"], 2)
            self.assertEqual(merged_summary["val_size"], 1)
            self.assertEqual(merged_summary["test_size"], 1)
            self.assertEqual(merged_summary["test_input_path"], str(test_input_path))
            self.assertTrue(merged_summary["test_exclude_impression_on_text_overlap"])
            self.assertTrue((output_dir / "test.parquet").is_file())

    def test_main_two_stage_test_build_rejects_generation_setting_mismatch(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            input_path = root / "train.jsonl"
            test_input_path = root / "test.jsonl"
            output_dir = root / "out"
            _write_impressions(input_path, prefix="train", count=3)
            _write_impressions(test_input_path, prefix="test", count=1)

            _run_main(
                "--input-path",
                str(input_path),
                "--output-dir",
                str(output_dir),
                "--train-size",
                "2",
                "--val-size",
                "1",
                "--seed",
                "42",
                "--max-candidates",
                "10",
                "--treated-strategy",
                "random",
                "--max-treated-per-candidate",
                "2",
                "--progress-every",
                "0",
            )
            summary_path = output_dir / "dataset_summary.json"
            original_summary = summary_path.read_bytes()

            with self.assertRaisesRegex(ValueError, "seed"):
                _run_main(
                    "--input-path",
                    str(input_path),
                    "--test-input-path",
                    str(test_input_path),
                    "--output-dir",
                    str(output_dir),
                    "--train-size",
                    "0",
                    "--val-size",
                    "0",
                    "--test-size",
                    "1",
                    "--seed",
                    "43",
                    "--max-candidates",
                    "10",
                    "--treated-strategy",
                    "random",
                    "--max-treated-per-candidate",
                    "2",
                    "--progress-every",
                    "0",
                )

            self.assertEqual(summary_path.read_bytes(), original_summary)
            self.assertFalse((output_dir / "test.parquet").exists())

    def test_main_two_stage_test_build_requires_existing_split_parquets(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            input_path = root / "train.jsonl"
            test_input_path = root / "test.jsonl"
            output_dir = root / "out"
            _write_impressions(input_path, prefix="train", count=3)
            _write_impressions(test_input_path, prefix="test", count=1)

            _run_main(
                "--input-path",
                str(input_path),
                "--output-dir",
                str(output_dir),
                "--train-size",
                "2",
                "--val-size",
                "1",
                "--seed",
                "42",
                "--max-candidates",
                "10",
                "--treated-strategy",
                "random",
                "--max-treated-per-candidate",
                "2",
                "--progress-every",
                "0",
            )
            (output_dir / "train.parquet").unlink()

            with self.assertRaisesRegex(FileNotFoundError, "train.parquet"):
                _run_main(
                    "--input-path",
                    str(input_path),
                    "--test-input-path",
                    str(test_input_path),
                    "--output-dir",
                    str(output_dir),
                    "--train-size",
                    "0",
                    "--val-size",
                    "0",
                    "--test-size",
                    "1",
                    "--seed",
                    "42",
                    "--max-candidates",
                    "10",
                    "--treated-strategy",
                    "random",
                    "--max-treated-per-candidate",
                    "2",
                    "--progress-every",
                    "0",
                )

    def test_main_marks_unlabeled_test_clicked_rate_as_null(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = Path(tmpdir) / "train.jsonl"
            test_input_path = Path(tmpdir) / "test.jsonl"
            input_path.write_text(
                "\n".join(
                    json.dumps(
                        {
                            "impression_id": f"tr{idx}",
                            "clicked_doc_ids": [f"td{idx}_1"],
                            "candidates": [
                                {
                                    "doc_id": f"td{idx}_0",
                                    "title": "A",
                                    "abstract": "aa",
                                    "clicked": 0,
                                },
                                {
                                    "doc_id": f"td{idx}_1",
                                    "title": "B",
                                    "abstract": "bb",
                                    "clicked": 1,
                                },
                            ],
                        }
                    )
                    for idx in range(3)
                )
                + "\n",
                encoding="utf-8",
            )
            test_input_path.write_text(
                json.dumps(
                    {
                        "impression_id": "te0",
                        "clicked_doc_ids": [],
                        "candidates": [
                            {
                                "doc_id": "ed0",
                                "title": "C",
                                "abstract": "cc",
                                "clicked": 0,
                            },
                            {
                                "doc_id": "ed1",
                                "title": "D",
                                "abstract": "dd",
                                "clicked": 0,
                            },
                        ],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            output_dir = Path(tmpdir) / "out"

            import sys

            previous_argv = sys.argv
            sys.argv = [
                "build_mindlarge_final_selection.py",
                "--input-path",
                str(input_path),
                "--test-input-path",
                str(test_input_path),
                "--output-dir",
                str(output_dir),
                "--train-size",
                "2",
                "--val-size",
                "1",
                "--test-size",
                "1",
                "--max-candidates",
                "10",
                "--progress-every",
                "0",
            ]
            try:
                main()
            finally:
                sys.argv = previous_argv

            test = pd.read_parquet(output_dir / "test.parquet")
            summary = json.loads(
                (output_dir / "dataset_summary.json").read_text(encoding="utf-8")
            )

        self.assertEqual(test["source_has_click_label"].tolist(), [0])
        self.assertIsNone(summary["test_source_clicked_rate"])
        self.assertEqual(summary["test_source_click_label_rate"], 0.0)

    def test_main_can_avoid_validation_train_treated_overlap(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = Path(tmpdir) / "mind.jsonl"
            records = []
            for idx in range(5):
                records.append(
                    {
                        "impression_id": f"i{idx}",
                        "clicked_doc_ids": [f"d{idx}"],
                        "candidates": [
                            {
                                "doc_id": f"d{idx}",
                                "title": f"A {idx}",
                                "abstract": "aa",
                                "clicked": 1,
                            },
                            {
                                "doc_id": f"x{idx}",
                                "title": f"X {idx}",
                                "abstract": "xx",
                                "clicked": 0,
                            },
                        ],
                    }
                )
            input_path.write_text(
                "\n".join(json.dumps(record) for record in records) + "\n",
                encoding="utf-8",
            )
            output_dir = Path(tmpdir) / "out"

            import sys

            previous_argv = sys.argv
            sys.argv = [
                "build_mindlarge_final_selection.py",
                "--input-path",
                str(input_path),
                "--output-dir",
                str(output_dir),
                "--train-size",
                "3",
                "--val-size",
                "2",
                "--max-candidates",
                "10",
                "--max-treated-per-candidate",
                "1",
                "--avoid-val-train-treated-overlap",
                "--progress-every",
                "0",
            ]
            try:
                main()
            finally:
                sys.argv = previous_argv

            train = pd.read_parquet(output_dir / "train.parquet")
            validation = pd.read_parquet(output_dir / "validation.parquet")
            summary = json.loads(
                (output_dir / "dataset_summary.json").read_text(encoding="utf-8")
            )

        self.assertFalse(set(train["candidate_id"]) & set(validation["candidate_id"]))
        self.assertEqual(summary["train_unique_treated_candidate_count"], 3)
        self.assertEqual(summary["val_unique_treated_candidate_count"], 2)


if __name__ == "__main__":
    unittest.main()
