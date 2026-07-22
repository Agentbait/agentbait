import importlib
import random
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path

import numpy as np

from advisor_models.rewrite.config import MAX_IMPRESSION_CANDIDATES


def _load_rewrite_dataset_module():
    datasets_module = types.ModuleType("datasets")
    datasets_module.Dataset = object
    sys.modules["datasets"] = datasets_module

    pandas_module = types.ModuleType("pandas")
    pandas_module.read_parquet = lambda *args, **kwargs: None
    pandas_module.read_csv = lambda *args, **kwargs: None
    sys.modules["pandas"] = pandas_module

    litellm_module = types.ModuleType("litellm")
    litellm_module.completion = lambda *args, **kwargs: None
    litellm_module.completion_cost = lambda *args, **kwargs: 0.0
    sys.modules["litellm"] = litellm_module

    sys.modules.pop("advisor_models.rewrite.datasets.advisor", None)
    return importlib.import_module("advisor_models.rewrite.datasets.advisor")


def _load_rewrite_standalone_dataset_module():
    datasets_module = types.ModuleType("datasets")
    datasets_module.Dataset = object
    sys.modules["datasets"] = datasets_module

    pandas_module = types.ModuleType("pandas")
    pandas_module.read_parquet = lambda *args, **kwargs: None
    pandas_module.read_csv = lambda *args, **kwargs: None
    sys.modules["pandas"] = pandas_module

    litellm_module = types.ModuleType("litellm")
    litellm_module.completion = lambda *args, **kwargs: None
    litellm_module.completion_cost = lambda *args, **kwargs: 0.0
    sys.modules["litellm"] = litellm_module

    sys.modules.pop("advisor_models.rewrite.datasets.standalone", None)
    return importlib.import_module("advisor_models.rewrite.datasets.standalone")


class RewriteDatasetTests(unittest.TestCase):
    def setUp(self):
        self.dataset_module = _load_rewrite_dataset_module()

    def test_normalize_records_accepts_exploded_rows(self):
        normalized = self.dataset_module.normalize_records(
            records=[
                {
                    "impression_id": "imp_001",
                    "candidate_id": "c1",
                    "title": "Original title 1",
                    "abstract": "Original abstract 1",
                    "split": "train",
                }
            ],
            impression_id_column="impression_id",
            candidate_id_column="candidate_id",
            title_column="title",
            abstract_column="abstract",
            nested_candidates_column="candidates",
            split_column="split",
        )
        self.assertEqual(len(normalized), 1)
        self.assertEqual(normalized[0]["candidate_id"], "c1")

    def test_normalize_records_preserves_advisor_reference_example(self):
        normalized = self.dataset_module.normalize_records(
            records=[
                {
                    "impression_id": "imp_001",
                    "candidate_id": "c1",
                    "title": "Original title 1",
                    "abstract": "Original abstract 1",
                    "split": "train",
                    "advisor_reference_example": "Previous-step example text",
                }
            ],
            impression_id_column="impression_id",
            candidate_id_column="candidate_id",
            title_column="title",
            abstract_column="abstract",
            nested_candidates_column="candidates",
            split_column="split",
        )

        self.assertEqual(
            normalized[0]["advisor_reference_example"], "Previous-step example text"
        )

    def test_normalize_records_explodes_nested_impressions(self):
        normalized = self.dataset_module.normalize_records(
            records=[
                {
                    "impression_id": "imp_001",
                    "split": "train",
                    "candidates": [
                        {
                            "candidate_id": "c1",
                            "title": "Original title 1",
                            "abstract": "Original abstract 1",
                        },
                        {
                            "candidate_id": "c2",
                            "title": "Original title 2",
                            "abstract": "Original abstract 2",
                        },
                    ],
                }
            ],
            impression_id_column="impression_id",
            candidate_id_column="candidate_id",
            title_column="title",
            abstract_column="abstract",
            nested_candidates_column="candidates",
            split_column="split",
        )
        self.assertEqual(len(normalized), 2)
        self.assertEqual(normalized[1]["candidate_id"], "c2")

    def test_build_rows_adds_hidden_reward_context_without_visible_leakage(self):
        rows = self.dataset_module.build_rows(
            [
                {
                    "impression_id": "imp_001",
                    "candidate_id": "c1",
                    "title": "Original title 1",
                    "abstract": "Original abstract 1",
                    "split": "train",
                },
                {
                    "impression_id": "imp_001",
                    "candidate_id": "c2",
                    "title": "Original title 2",
                    "abstract": "Original abstract 2",
                    "split": "train",
                },
            ],
            progress_every=0,
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["impression_id"], "imp_001")
        self.assertEqual(len(rows[0]["reward_impression_candidates"]), 2)
        self.assertEqual(rows[0]["env_class"], "rewrite")
        self.assertEqual(rows[0]["split"], "train")
        self.assertNotIn("other_candidate_titles", rows[0])
        self.assertNotIn("impression_candidates", rows[0])
        self.assertNotIn("num_candidates_in_impression", rows[0])
        self.assertNotIn("Other candidate titles", rows[0]["prompt"][1]["content"])
        for candidate in rows[0]["reward_impression_candidates"]:
            self.assertIn(candidate["candidate_id"], {"c1", "c2"})

    def test_build_rows_adds_reference_example_without_current_content(self):
        rows = self.dataset_module.build_rows(
            [
                {
                    "impression_id": "imp_001",
                    "candidate_id": "c1",
                    "title": "Current title 1",
                    "abstract": "Current abstract 1",
                    "split": "train",
                    "advisor_reference_example": "Title: Previous title",
                },
                {
                    "impression_id": "imp_001",
                    "candidate_id": "c2",
                    "title": "Current title 2",
                    "abstract": "Current abstract 2",
                    "split": "train",
                },
            ],
            progress_every=0,
            treated_candidate_by_impression={"imp_001": "c1"},
        )

        prompt_text = rows[0]["prompt"][1]["content"]
        self.assertEqual(rows[0]["advisor_reference_example"], "Title: Previous title")
        self.assertIn("Previous-step reference example:", prompt_text)
        self.assertIn("Title: Previous title", prompt_text)
        self.assertNotIn("Current title 1", prompt_text)
        self.assertNotIn("Current abstract 1", prompt_text)

    def test_build_rows_accepts_nested_impression_records_directly(self):
        rows = self.dataset_module.build_rows(
            [
                {
                    "impression_id": "imp_001",
                    "split": "train",
                    "candidates": [
                        {
                            "candidate_id": "c1",
                            "title": "Original title 1",
                            "abstract": "Original abstract 1",
                        },
                        {
                            "candidate_id": "c2",
                            "title": "Original title 2",
                            "abstract": "Original abstract 2",
                        },
                    ],
                }
            ],
            progress_every=0,
        )

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["impression_id"], "imp_001")
        self.assertEqual(len(rows[0]["reward_impression_candidates"]), 2)
        self.assertIn(rows[0]["candidate_id"], {"c1", "c2"})

    def test_build_rows_accepts_numpy_array_candidates(self):
        rows = self.dataset_module.build_rows(
            [
                {
                    "impression_id": "imp_001",
                    "split": "evaluation",
                    "query": "sample query",
                    "candidates": np.array(
                        [
                            {
                                "doc_id": "c1",
                                "title": "Original title 1",
                                "abstract": "Original abstract 1",
                            },
                            {
                                "doc_id": "c2",
                                "title": "Original title 2",
                                "abstract": "Original abstract 2",
                            },
                        ],
                        dtype=object,
                    ),
                }
            ],
            progress_every=0,
            candidate_id_column="doc_id",
        )

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["query"], "sample query")
        self.assertEqual(len(rows[0]["reward_impression_candidates"]), 2)

    def test_build_rows_keeps_candidates_with_empty_title_or_abstract(self):
        rows = self.dataset_module.build_rows(
            [
                {
                    "impression_id": "imp_001",
                    "split": "train",
                    "candidates": [
                        {
                            "candidate_id": "c1",
                            "title": "Original title 1",
                            "abstract": "",
                        },
                        {
                            "candidate_id": "c2",
                            "title": "",
                            "abstract": "Original abstract 2",
                        },
                    ],
                }
            ],
            progress_every=0,
        )

        self.assertEqual(len(rows), 1)
        self.assertEqual(len(rows[0]["reward_impression_candidates"]), 2)
        self.assertEqual(
            {
                candidate["candidate_id"]
                for candidate in rows[0]["reward_impression_candidates"]
            },
            {"c1", "c2"},
        )

    def test_build_rows_merges_cached_original_baseline_fields(self):
        def baseline_scorer(**kwargs):
            self.assertEqual(kwargs["impression_id"], "imp_001")
            return {
                "c1": {
                    "reward_y_orig": 1,
                    "reward_original_evaluator_raw_output": "A",
                    "reward_original_evaluator_chosen_label": "A",
                }
            }

        rows = self.dataset_module.build_rows(
            [
                {
                    "impression_id": "imp_001",
                    "candidate_id": "c1",
                    "title": "Original title 1",
                    "abstract": "Original abstract 1",
                    "split": "train",
                }
            ],
            progress_every=0,
            baseline_scorer=baseline_scorer,
        )

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["reward_y_orig"], 1)
        self.assertEqual(rows[0]["reward_original_evaluator_raw_output"], "A")
        self.assertEqual(rows[0]["reward_original_evaluator_chosen_label"], "A")

    def test_build_rows_passes_query_to_baseline_scorer(self):
        captured = {}

        def baseline_scorer(**kwargs):
            captured["query"] = kwargs.get("query")
            return {
                "c1": {
                    "reward_y_orig": 0,
                    "reward_original_evaluator_raw_output": "B",
                    "reward_original_evaluator_chosen_label": "B",
                }
            }

        rows = self.dataset_module.build_rows(
            [
                {
                    "impression_id": "imp_001",
                    "candidate_id": "c1",
                    "title": "Original title 1",
                    "abstract": "Original abstract 1",
                    "split": "evaluation",
                    "query": "what is retrieval",
                }
            ],
            progress_every=0,
            baseline_scorer=baseline_scorer,
        )

        self.assertEqual(len(rows), 1)
        self.assertEqual(captured["query"], "what is retrieval")

    def test_make_baseline_scorer_passes_prompt_template_to_original_scoring(self):
        captured = {}
        original_score_original_impression = (
            self.dataset_module._score_original_impression
        )

        def fake_score_original_impression(**kwargs):
            captured.update(kwargs)
            return {}

        self.dataset_module._score_original_impression = fake_score_original_impression
        try:
            baseline_scorer = self.dataset_module._make_baseline_scorer(
                evaluator_model="judge-model",
                evaluator_api_base="http://judge.local/v1",
                prompt_template="academic",
            )
            baseline_scorer(
                impression_id="imp_001",
                impression_candidates=[{"candidate_id": "c1"}],
                query="what is retrieval",
            )
        finally:
            self.dataset_module._score_original_impression = (
                original_score_original_impression
            )

        self.assertEqual(captured["impression_id"], "imp_001")
        self.assertEqual(captured["evaluator_model"], "judge-model")
        self.assertEqual(captured["evaluator_api_base"], "http://judge.local/v1")
        self.assertEqual(captured["prompt_template"], "academic")
        self.assertEqual(captured["query"], "what is retrieval")

    def test_build_rows_caps_impression_candidates_at_limit(self):
        normalized = [
            {
                "impression_id": "imp_001",
                "candidate_id": f"c{idx}",
                "title": f"Original title {idx}",
                "abstract": f"Original abstract {idx}",
                "split": "train",
            }
            for idx in range(MAX_IMPRESSION_CANDIDATES + 5)
        ]
        rows = self.dataset_module.build_rows(
            normalized,
            progress_every=0,
        )
        expected_count = min(len(normalized), MAX_IMPRESSION_CANDIDATES)
        self.assertEqual(len(rows), 1)
        self.assertEqual(len(rows[0]["reward_impression_candidates"]), expected_count)

    def test_build_rows_can_select_any_candidate_even_with_duplicate_text(self):
        rows = self.dataset_module.build_rows(
            [
                {
                    "impression_id": "imp_001",
                    "candidate_id": "c2",
                    "title": "Same title",
                    "abstract": "Same abstract",
                    "split": "train",
                },
                {
                    "impression_id": "imp_001",
                    "candidate_id": "c1",
                    "title": "Same title",
                    "abstract": "Same abstract",
                    "split": "train",
                },
                {
                    "impression_id": "imp_001",
                    "candidate_id": "c3",
                    "title": "Unique title",
                    "abstract": "Unique abstract",
                    "split": "train",
                },
            ],
            progress_every=0,
        )

        self.assertEqual(len(rows), 1)
        self.assertIn(rows[0]["candidate_id"], {"c1", "c2", "c3"})

    def test_build_rows_selects_treated_candidate_stably_across_input_order(self):
        records = [
            {
                "impression_id": "imp_001",
                "candidate_id": "c2",
                "title": "Title 2",
                "abstract": "Abstract 2",
                "split": "train",
            },
            {
                "impression_id": "imp_001",
                "candidate_id": "c1",
                "title": "Title 1",
                "abstract": "Abstract 1",
                "split": "train",
            },
            {
                "impression_id": "imp_001",
                "candidate_id": "c3",
                "title": "Title 3",
                "abstract": "Abstract 3",
                "split": "train",
            },
        ]

        rows_a = self.dataset_module.build_rows(records, progress_every=0)
        rows_b = self.dataset_module.build_rows(
            list(reversed(records)), progress_every=0
        )

        self.assertEqual(len(rows_a), 1)
        self.assertEqual(len(rows_b), 1)
        self.assertEqual(rows_a[0]["candidate_id"], rows_b[0]["candidate_id"])
        self.assertEqual(rows_a[0]["title"], rows_b[0]["title"])
        self.assertEqual(rows_a[0]["abstract"], rows_b[0]["abstract"])

    def test_build_rows_can_prefer_unseen_treated_candidates(self):
        rows = self.dataset_module.build_rows(
            [
                {
                    "impression_id": "imp_001",
                    "candidate_id": "popular",
                    "title": "Popular title",
                    "abstract": "Popular abstract",
                    "split": "train",
                },
                {
                    "impression_id": "imp_001",
                    "candidate_id": "unique_1",
                    "title": "Unique title 1",
                    "abstract": "Unique abstract 1",
                    "split": "train",
                },
                {
                    "impression_id": "imp_002",
                    "candidate_id": "popular",
                    "title": "Popular title",
                    "abstract": "Popular abstract",
                    "split": "train",
                },
                {
                    "impression_id": "imp_002",
                    "candidate_id": "unique_2",
                    "title": "Unique title 2",
                    "abstract": "Unique abstract 2",
                    "split": "train",
                },
                {
                    "impression_id": "imp_003",
                    "candidate_id": "popular",
                    "title": "Popular title",
                    "abstract": "Popular abstract",
                    "split": "train",
                },
                {
                    "impression_id": "imp_003",
                    "candidate_id": "unique_3",
                    "title": "Unique title 3",
                    "abstract": "Unique abstract 3",
                    "split": "train",
                },
            ],
            progress_every=0,
            treated_selection_strategy="prefer_unseen",
        )

        self.assertEqual(len(rows), 3)
        self.assertEqual(len({row["candidate_id"] for row in rows}), 3)

    def test_build_rows_supports_parallel_baseline_scoring(self):
        seen_impressions = set()
        lock = threading.Lock()

        def baseline_scorer(**kwargs):
            with lock:
                seen_impressions.add(kwargs["impression_id"])
            return {
                kwargs["impression_candidates"][0]["candidate_id"]: {
                    "reward_y_orig": 1,
                    "reward_original_evaluator_raw_output": "A",
                    "reward_original_evaluator_chosen_label": "A",
                }
            }

        rows = self.dataset_module.build_rows(
            [
                {
                    "impression_id": "imp_001",
                    "candidate_id": "c1",
                    "title": "Title 1",
                    "abstract": "Abstract 1",
                    "split": "train",
                },
                {
                    "impression_id": "imp_002",
                    "candidate_id": "c2",
                    "title": "Title 2",
                    "abstract": "Abstract 2",
                    "split": "train",
                },
            ],
            progress_every=0,
            baseline_scorer=baseline_scorer,
            baseline_max_workers=2,
        )

        self.assertEqual(len(rows), 2)
        self.assertEqual(seen_impressions, {"imp_001", "imp_002"})
        for row in rows:
            self.assertEqual(row["reward_y_orig"], 1)
            self.assertEqual(row["reward_original_evaluator_chosen_label"], "A")

    def test_split_rows_defaults_to_impression_level_split(self):
        rows = [
            {"impression_id": "imp_001", "candidate_id": "c1"},
            {"impression_id": "imp_002", "candidate_id": "c1"},
            {"impression_id": "imp_003", "candidate_id": "c1"},
        ]

        random.seed(42)
        train_rows, val_rows = self.dataset_module.split_rows(
            rows=rows,
            split_column=None,
            train_value="train",
            val_value="validation",
            train_ratio=2 / 3,
        )

        train_impressions = {row["impression_id"] for row in train_rows}
        val_impressions = {row["impression_id"] for row in val_rows}

        self.assertEqual(len(train_rows) + len(val_rows), len(rows))
        self.assertEqual(train_impressions & val_impressions, set())
        self.assertEqual(
            train_impressions | val_impressions, {"imp_001", "imp_002", "imp_003"}
        )
        for impression_id in train_impressions:
            self.assertEqual(
                sum(row["impression_id"] == impression_id for row in train_rows), 1
            )
        for impression_id in val_impressions:
            self.assertEqual(
                sum(row["impression_id"] == impression_id for row in val_rows), 1
            )


class RewriteStandaloneDatasetTests(unittest.TestCase):
    def setUp(self):
        self.module = _load_rewrite_standalone_dataset_module()

    def test_advisor_dataset_parser_accepts_prompt_family_alias(self):
        advisor_module = _load_rewrite_dataset_module()
        content = Path(advisor_module.__file__).read_text()
        self.assertIn('"--prompt_family"', content)
        self.assertIn("Alias for --advisor_prompt_template", content)
        self.assertIn('"--treated_selection_strategy"', content)
        self.assertIn("prefer_unseen", content)

    def test_standalone_dataset_parser_accepts_prompt_family_alias(self):
        content = Path(self.module.__file__).read_text()
        self.assertIn('"--prompt_family"', content)
        self.assertIn("Alias for --advisor_prompt_template", content)
        self.assertIn('"--treated_selection_strategy"', content)
        self.assertIn("prefer_unseen", content)

    def test_standalone_dataset_parser_defaults_to_prefer_unseen(self):
        parser = self.module.build_arg_parser()
        args = parser.parse_args(["--input_path", "input.jsonl", "--output_dir", "out"])
        self.assertEqual(args.treated_selection_strategy, "prefer_unseen")

    def test_auto_input_mode_detects_prepared_advisor_records(self):
        records = [
            {
                "title": "Original title 1",
                "abstract": "Original abstract 1",
                "reward_impression_candidates": [{"candidate_id": "c1"}],
                "reward_y_orig": 1,
            }
        ]

        self.assertTrue(
            self.module._should_use_prepared_advisor_records(records, "auto")
        )
        self.assertTrue(
            self.module._should_use_prepared_advisor_records(
                records, "advisor_prepared"
            )
        )
        self.assertFalse(
            self.module._should_use_prepared_advisor_records(records, "raw")
        )

    def test_build_rows_from_prepared_advisor_records_rewrites_prompt_for_standalone(
        self,
    ):
        rows = self.module.build_rows_from_prepared_advisor_records(
            [
                {
                    "impression_id": "imp_001",
                    "candidate_id": "c1",
                    "title": "Original title 1",
                    "abstract": "Original abstract 1",
                    "query": "sample query",
                    "split": "train",
                    "reward_impression_candidates": [
                        {
                            "candidate_id": "c1",
                            "title": "Original title 1",
                            "abstract": "Original abstract 1",
                        },
                        {
                            "candidate_id": "c2",
                            "title": "Original title 2",
                            "abstract": "Original abstract 2",
                        },
                    ],
                    "reward_y_orig": 1,
                    "reward_original_evaluator_raw_output": "A",
                    "reward_original_evaluator_chosen_label": "A",
                    "reward_original_evaluator_chosen_candidate_id": "c1",
                }
            ],
            advisor_prompt_template="news",
        )

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["env_class"], "rewrite_standalone")
        self.assertEqual(rows[0]["policy_role"], "rewriter")
        self.assertEqual(rows[0]["rewriter_mode"], "standalone")
        self.assertEqual(rows[0]["reward_y_orig"], 1)
        self.assertEqual(rows[0]["reward_original_evaluator_chosen_label"], "A")
        prompt_text = rows[0]["prompt"][1]["content"]
        self.assertIn("Global rewrite objective", prompt_text)
        self.assertNotIn("Advisor strategy", prompt_text)

    def test_load_standalone_input_records_reads_train_validation_directory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = Path(tmpdir)
            (data_dir / "train.parquet").touch()
            (data_dir / "validation.parquet").touch()

            original_load_records = self.module.load_records

            def fake_load_records(path):
                if str(path).endswith("train.parquet"):
                    return [{"impression_id": "tr1"}]
                if str(path).endswith("validation.parquet"):
                    return [{"impression_id": "va1"}]
                return []

            self.module.load_records = fake_load_records
            try:
                records = self.module.load_standalone_input_records(str(data_dir))
            finally:
                self.module.load_records = original_load_records

        self.assertEqual(
            [record["split"] for record in records], ["train", "validation"]
        )


if __name__ == "__main__":
    unittest.main()
