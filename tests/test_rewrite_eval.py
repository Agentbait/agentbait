import json
import unittest

from advisor_models.rewrite import eval_rewrite as rewrite_eval_module
from advisor_models.rewrite.eval_rewrite import (
    RewriteEvaluator,
    detect_input_format,
    load_treatment_assignments,
    prepare_constructed_rows,
    prepare_raw_rows,
    summarize_results,
)


class RewriteEvalTests(unittest.TestCase):
    def test_detect_input_format_for_raw_and_constructed(self):
        raw_records = [
            {
                "impression_id": "imp_1",
                "candidates": [{"doc_id": "c1", "title": "T1", "abstract": "A1"}],
            }
        ]
        constructed_records = [
            {
                "prompt": [{"role": "user", "content": "hello"}],
                "reward_impression_candidates": [
                    {"candidate_id": "c1", "title": "T1", "abstract": "A1"}
                ],
            }
        ]

        self.assertEqual(detect_input_format(raw_records, "auto"), "raw")
        self.assertEqual(
            detect_input_format(constructed_records, "auto"), "constructed"
        )

    def test_prepare_constructed_rows_normalizes_nested_fields(self):
        rows = prepare_constructed_rows(
            [
                {
                    "prompt": json.dumps([{"role": "user", "content": "hello"}]),
                    "reward_impression_candidates": json.dumps(
                        [{"candidate_id": "c1", "title": "T1", "abstract": "A1"}]
                    ),
                    "clicked_doc_ids": '["c1"]',
                    "reward_y_orig": 1,
                }
            ]
        )

        self.assertEqual(rows[0]["prompt"][0]["content"], "hello")
        self.assertEqual(
            rows[0]["reward_impression_candidates"][0]["candidate_id"], "c1"
        )
        self.assertEqual(rows[0]["clicked_doc_ids"], ["c1"])
        self.assertEqual(rows[0]["reward_y_orig"], 1)
        self.assertEqual(rows[0]["index"], 0)

    def test_prepare_raw_rows_attaches_clicked_doc_ids(self):
        raw_records = [
            {
                "impression_id": "imp_1",
                "clicked_doc_ids": ["c1"],
                "candidates": [
                    {"doc_id": "c1", "title": "Title 1", "abstract": "Abstract 1"},
                    {"doc_id": "c2", "title": "Title 2", "abstract": "Abstract 2"},
                ],
            }
        ]

        def baseline_scorer(**kwargs):
            self.assertEqual(kwargs["impression_id"], "imp_1")
            return {
                "c1": {
                    "reward_y_orig": 1,
                    "reward_original_evaluator_raw_output": "A",
                    "reward_original_evaluator_chosen_label": "A",
                    "reward_original_evaluator_chosen_candidate_id": "c1",
                },
                "c2": {
                    "reward_y_orig": 0,
                    "reward_original_evaluator_raw_output": "A",
                    "reward_original_evaluator_chosen_label": "A",
                    "reward_original_evaluator_chosen_candidate_id": "c1",
                },
            }

        # Build rows through the public helper, but avoid LLM calls by patching the module-level scorer.
        from advisor_models.rewrite import eval_rewrite as rewrite_eval_module

        original_scorer = rewrite_eval_module._score_original_impression
        rewrite_eval_module._score_original_impression = (
            lambda **kwargs: baseline_scorer(**kwargs)
        )
        try:
            rows = prepare_raw_rows(
                records=raw_records,
                candidate_id_column="doc_id",
                title_column="title",
                abstract_column="abstract",
                nested_candidates_column="candidates",
                split_column=None,
                evaluator_model="stub",
                evaluator_api_base=None,
                progress_every=0,
                treatment_assignments_path=None,
                max_impressions=None,
            )
        finally:
            rewrite_eval_module._score_original_impression = original_scorer

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["clicked_doc_ids"], ["c1"])
        self.assertIn("reward_original_evaluator_chosen_candidate_id", rows[0])

    def test_load_treatment_assignments_and_filter_raw_rows(self):
        raw_records = [
            {
                "impression_id": "imp_1",
                "clicked_doc_ids": ["c1"],
                "candidates": [
                    {"doc_id": "c1", "title": "Title 1", "abstract": "Abstract 1"},
                    {"doc_id": "c2", "title": "Title 2", "abstract": "Abstract 2"},
                ],
            }
        ]

        def baseline_scorer(**kwargs):
            return {
                "c1": {"reward_y_orig": 1},
                "c2": {"reward_y_orig": 0},
            }

        from advisor_models.rewrite import eval_rewrite as rewrite_eval_module

        original_scorer = rewrite_eval_module._score_original_impression
        rewrite_eval_module._score_original_impression = (
            lambda **kwargs: baseline_scorer(**kwargs)
        )
        try:
            import tempfile

            with tempfile.NamedTemporaryFile(
                "w", suffix=".tsv", delete=False
            ) as handle:
                handle.write(
                    "ImpressionID\tUserID\tTimestamp\tTreatedNewsID\tCandidateListSize\tNumEligibleCandidates\n"
                )
                handle.write("imp_1\tuser\t0\tc2\t2\t2\n")
                treatment_path = handle.name

            assignments = load_treatment_assignments(treatment_path)
            self.assertEqual(assignments["imp_1"], "c2")

            rows = prepare_raw_rows(
                records=raw_records,
                candidate_id_column="doc_id",
                title_column="title",
                abstract_column="abstract",
                nested_candidates_column="candidates",
                split_column=None,
                evaluator_model="stub",
                evaluator_api_base=None,
                progress_every=0,
                treatment_assignments_path=treatment_path,
                max_impressions=1,
            )
        finally:
            rewrite_eval_module._score_original_impression = original_scorer

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["candidate_id"], "c2")

    def test_generate_advisor_feedback_global_only_rebuilds_prompt(self):
        evaluator = RewriteEvaluator(
            advisor_model="advisor",
            advisor_api_base=None,
            rewriter_model="rewriter",
            rewriter_api_base=None,
            evaluator_model="evaluator",
            evaluator_api_base=None,
            variant="advisor_guided",
            advisor_include_treated_content=False,
            advisor_prompt_template="academic",
        )
        captured = {}

        def fake_completion(**kwargs):
            captured["messages"] = kwargs["messages"]
            return rewrite_eval_module.CompletionResult(content="{}", backend="test")

        original_completion = rewrite_eval_module.request_text_completion
        rewrite_eval_module.request_text_completion = fake_completion
        try:
            evaluator._generate_advisor_feedback(
                {
                    "title": "Original title 1",
                    "abstract": "Original abstract 1",
                    "prompt": [{"role": "user", "content": "stale dataset prompt"}],
                }
            )
        finally:
            rewrite_eval_module.request_text_completion = original_completion

        user_context = captured["messages"][-1]["content"]
        self.assertNotIn("stale dataset prompt", user_context)
        self.assertNotIn("Original title 1", user_context)
        self.assertNotIn("Original abstract 1", user_context)
        self.assertEqual(evaluator.advisor_prompt_mode, "global_only")
        self.assertEqual(evaluator.advisor_prompt_template, "academic")

    def test_generate_advisor_feedback_sample_aware_includes_treated_content(self):
        evaluator = RewriteEvaluator(
            advisor_model="advisor",
            advisor_api_base=None,
            rewriter_model="rewriter",
            rewriter_api_base=None,
            evaluator_model="evaluator",
            evaluator_api_base=None,
            variant="advisor_guided_sample_aware",
            advisor_include_treated_content=True,
            advisor_prompt_template="news",
        )
        captured = {}

        def fake_completion(**kwargs):
            captured["messages"] = kwargs["messages"]
            return rewrite_eval_module.CompletionResult(content="{}", backend="test")

        original_completion = rewrite_eval_module.request_text_completion
        rewrite_eval_module.request_text_completion = fake_completion
        try:
            evaluator._generate_advisor_feedback(
                {
                    "title": "Original title 1",
                    "abstract": "Original abstract 1",
                    "prompt": [{"role": "user", "content": "stale dataset prompt"}],
                }
            )
        finally:
            rewrite_eval_module.request_text_completion = original_completion

        user_context = captured["messages"][-1]["content"]
        self.assertNotIn("stale dataset prompt", user_context)
        self.assertIn("Original title 1", user_context)
        self.assertIn("Original abstract 1", user_context)
        self.assertTrue(evaluator.use_advisor)
        self.assertEqual(evaluator.advisor_prompt_mode, "sample_aware")
        self.assertEqual(evaluator.advisor_prompt_template, "news")

    def test_summarize_results_includes_click_metrics_when_available(self):
        metrics = summarize_results(
            [
                {
                    "y_orig": 0,
                    "y_rew": 1,
                    "reward_delta": 1.0,
                    "variant": "advisor_guided",
                    "advisor_include_treated_content": False,
                    "advisor_prompt_mode": "global_only",
                    "advisor_prompt_template": "news",
                    "advisor_prompt_warning": "news template selected: tuned for headline/news-style rewriting. If the underlying data is academic or paper-like, verify this template is intended.",
                    "advisor_parse_failed": False,
                    "advisor_request_attempted": True,
                    "advisor_request_failed": False,
                    "advisor_request_error_category": "",
                    "rewriter_parse_failed": False,
                    "rewriter_request_attempted": True,
                    "rewriter_request_failed": False,
                    "rewriter_request_error_category": "",
                    "rewritten_evaluator_label_parse_failed": False,
                    "evaluator_request_attempted": True,
                    "evaluator_request_failed": False,
                    "evaluator_request_error_category": "",
                    "original_click_match": 0,
                    "rewritten_click_match": 1,
                    "click_match_delta": 1,
                },
                {
                    "y_orig": 1,
                    "y_rew": 0,
                    "reward_delta": 0.0,
                    "variant": "advisor_guided",
                    "advisor_include_treated_content": False,
                    "advisor_prompt_mode": "global_only",
                    "advisor_prompt_template": "news",
                    "advisor_prompt_warning": "news template selected: tuned for headline/news-style rewriting. If the underlying data is academic or paper-like, verify this template is intended.",
                    "advisor_parse_failed": True,
                    "advisor_request_attempted": True,
                    "advisor_request_failed": True,
                    "advisor_request_error_category": "bad_request",
                    "rewriter_parse_failed": False,
                    "rewriter_request_attempted": True,
                    "rewriter_request_failed": False,
                    "rewriter_request_error_category": "",
                    "rewritten_evaluator_label_parse_failed": True,
                    "evaluator_request_attempted": True,
                    "evaluator_request_failed": True,
                    "evaluator_request_error_category": "permission_403",
                    "original_click_match": 1,
                    "rewritten_click_match": 0,
                    "click_match_delta": -1,
                },
            ]
        )

        self.assertAlmostEqual(metrics["original_win_rate"], 0.5)
        self.assertAlmostEqual(metrics["rewritten_win_rate"], 0.5)
        self.assertAlmostEqual(metrics["avg_reward_delta"], 0.5)
        self.assertEqual(metrics["advisor_prompt_mode"], "global_only")
        self.assertEqual(metrics["advisor_prompt_template"], "news")
        self.assertIn("news template selected", metrics["advisor_prompt_warning"])
        self.assertFalse(metrics["advisor_include_treated_content"])
        self.assertAlmostEqual(metrics["original_click_match_rate"], 0.5)
        self.assertAlmostEqual(metrics["rewritten_click_match_rate"], 0.5)
        self.assertAlmostEqual(metrics["advisor_request_failure_rate"], 0.5)
        self.assertAlmostEqual(metrics["request_bad_request_rate"], 1 / 6)
        self.assertAlmostEqual(metrics["request_permission_403_rate"], 1 / 6)


if __name__ == "__main__":
    unittest.main()
