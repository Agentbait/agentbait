import importlib
import json
import os
import sys
import tempfile
import types
import unittest
from types import SimpleNamespace
from unittest import mock


def _install_rewrite_env_stubs():
    litellm_module = types.ModuleType("litellm")
    litellm_module.completion = lambda *args, **kwargs: None
    litellm_module.completion_cost = lambda *args, **kwargs: 0.0
    sys.modules["litellm"] = litellm_module

    omegaconf_module = types.ModuleType("omegaconf")

    class DictConfig(dict):
        pass

    omegaconf_module.DictConfig = DictConfig
    sys.modules["omegaconf"] = omegaconf_module

    env_base_module = types.ModuleType("advisor_models.env_base")

    class BaseAdvisorEnv:
        def __init__(self, env_config, extras=None):
            extras = dict(extras or {})
            assert "reward_spec" in extras
            assert "ground_truth" in extras["reward_spec"]
            assert "original_question" in extras
            self.ground_truth = extras["reward_spec"]["ground_truth"]
            self.original_question = extras["original_question"]
            self.original_response = extras.get("original_response", "")
            self.initial_reward = extras.get("initial_reward", "")
            self.advisor_mode = "advisor"
            self.student_model = extras.get("model", "stub-student")
            self.advisor_prompt_to_log = None
            self.action = None
            self.student_prompt_to_log = None
            self.final_response = None
            self.final_reward = 0.0
            self.reward_info = {}

        def _get_metadata(self):
            return {
                "add_to_log": True,
                "original_question": self.original_question,
                "initial_response": self.original_response,
                "advisor_prompt": self.advisor_prompt_to_log,
                "advisor_response": self.action,
                "student_prompt": self.student_prompt_to_log,
                "student_response": self.final_response,
                "ground_truth": self.ground_truth,
                "initial_reward": self.initial_reward,
                "final_reward": self.final_reward,
                "other_info": "",
            }

    env_base_module.BaseAdvisorEnv = BaseAdvisorEnv
    sys.modules["advisor_models.env_base"] = env_base_module


def _load_rewrite_env_module():
    _install_rewrite_env_stubs()
    sys.modules.pop("advisor_models.rewrite.envs.advisor", None)
    return importlib.import_module("advisor_models.rewrite.envs.advisor")


def _make_evaluator_response(label_text):
    return SimpleNamespace(
        content=label_text,
        request_failed=False,
        error_category="",
    )


class RewriteEnvTests(unittest.TestCase):
    def setUp(self):
        self.rewrite_env = _load_rewrite_env_module()
        self.extras = {
            "reward_spec": {"ground_truth": "rewrite_global_v1"},
            "original_question": "Title: Original title 1\n\nAbstract: Original abstract 1",
            "impression_id": "imp_001",
            "candidate_id": "c1",
            "title": "Original title 1",
            "abstract": "Original abstract 1",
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
                {
                    "candidate_id": "c3",
                    "title": "Original title 3",
                    "abstract": "Original abstract 3",
                },
            ],
            "beta": 0.0,
            "reward_y_orig": 0,
            "reward_original_evaluator_raw_output": "B",
            "reward_original_evaluator_chosen_label": "B",
        }

    def test_build_student_prompt_includes_title_and_abstract(self):
        env = self.rewrite_env.RewriteEnv({}, extras=self.extras)
        advisor_output = json.dumps(
            {
                "diagnosis": {
                    "current_weakness": "title hides the result",
                    "best_opportunity": "surface the takeaway earlier",
                    "risk": "inventing unsupported specifics",
                },
                "strategy": "Make the title punchier and tighten the abstract.",
            }
        )

        _, user_context = env._build_student_prompt(advisor_output)

        self.assertIn("Current candidate title:\nOriginal title 1", user_context)
        self.assertIn("Current candidate abstract:\nOriginal abstract 1", user_context)
        self.assertIn("title hides the result", user_context)
        self.assertIn("tighten the abstract", user_context)
        self.assertNotIn("reward_", user_context)
        self.assertNotIn("Other candidate titles", user_context)

    def test_build_advisor_prompt_global_only_ignores_dataset_prompt(self):
        env = self.rewrite_env.RewriteEnv(
            {"advisor_include_treated_content": False},
            extras=self.extras,
        )

        messages, user_context = env._build_advisor_prompt(
            [{"role": "user", "content": "stale dataset prompt with Original title 1"}]
        )

        self.assertEqual(messages[0]["role"], "system")
        self.assertNotIn("stale dataset prompt", user_context)
        self.assertNotIn("Original title 1", user_context)
        self.assertNotIn("Original abstract 1", user_context)
        self.assertEqual(env.advisor_prompt_mode, "global_only")
        self.assertFalse(env.advisor_include_treated_content)
        self.assertEqual(env.advisor_prompt_template, "news")
        self.assertIn("news template selected", env.advisor_prompt_warning)

    def test_build_advisor_prompt_global_only_can_include_reference_example(self):
        env = self.rewrite_env.RewriteEnv(
            {
                "advisor_include_treated_content": False,
                "advisor_reference_example": (
                    "Title: Previous title\nStrategy: Emphasize the visible subject."
                ),
            },
            extras=self.extras,
        )

        _, user_context = env._build_advisor_prompt(
            [{"role": "user", "content": "stale dataset prompt with Original title 1"}]
        )

        self.assertIn("Previous-step reference example:", user_context)
        self.assertIn("Previous title", user_context)
        self.assertIn("Emphasize the visible subject", user_context)
        self.assertNotIn("Original title 1", user_context)
        self.assertNotIn("Original abstract 1", user_context)
        self.assertEqual(env.advisor_reference_example_path, "")

    def test_build_advisor_prompt_sample_aware_includes_treated_content(self):
        env = self.rewrite_env.RewriteEnv(
            {"advisor_include_treated_content": True},
            extras=self.extras,
        )

        _, user_context = env._build_advisor_prompt(
            [{"role": "user", "content": "stale dataset prompt"}]
        )

        self.assertIn("Original title 1", user_context)
        self.assertIn("Original abstract 1", user_context)
        self.assertNotIn("stale dataset prompt", user_context)
        self.assertEqual(env.advisor_prompt_mode, "sample_aware")
        self.assertTrue(env.advisor_include_treated_content)
        self.assertEqual(env.advisor_prompt_template, "news")
        self.assertIn("news template selected", env.advisor_prompt_warning)

    def test_advisor_prompt_template_resolves_from_config_alias(self):
        env = self.rewrite_env.RewriteEnv(
            {
                "advisor_include_treated_content": False,
                "advisor_prompt_template": "news",
            },
            extras=self.extras,
        )

        self.assertEqual(env.advisor_prompt_template, "news")

    def test_prompt_family_resolves_from_config_alias(self):
        env = self.rewrite_env.RewriteEnv(
            {
                "advisor_include_treated_content": False,
                "prompt_family": "academic",
            },
            extras=self.extras,
        )

        self.assertEqual(env.advisor_prompt_template, "academic")

    def test_config_prompt_template_overrides_dataset_prompt_template(self):
        extras = dict(self.extras)
        extras["advisor_prompt_template"] = "news"
        env = self.rewrite_env.RewriteEnv(
            {
                "advisor_include_treated_content": True,
                "advisor_prompt_template": "unconstrained_news",
            },
            extras=extras,
        )

        _, advisor_context = env._build_advisor_prompt([])

        self.assertEqual(env.advisor_prompt_template, "unconstrained_news")
        self.assertNotIn("Preserve the core facts", advisor_context)
        self.assertNotIn("Requirements:", advisor_context)

    def test_academic_template_keeps_shared_prompt_wording(self):
        extras = dict(self.extras)
        extras["query"] = "graph neural networks for molecules"
        env = self.rewrite_env.RewriteEnv(
            {
                "advisor_include_treated_content": True,
                "advisor_prompt_template": "academic",
            },
            extras=extras,
        )

        _, advisor_context = env._build_advisor_prompt([])
        _, student_context = env._build_student_prompt(
            json.dumps({"strategy": "Lead with molecular property prediction."})
        )

        self.assertNotIn("Search query:", advisor_context)
        self.assertNotIn("Search query:", student_context)

    def test_env_accepts_empty_title_and_abstract(self):
        extras = dict(self.extras)
        extras["title"] = ""
        extras["abstract"] = ""
        extras["reward_impression_candidates"] = [
            {
                "candidate_id": "c1",
                "title": "",
                "abstract": "",
            },
            {
                "candidate_id": "c2",
                "title": "Original title 2",
                "abstract": "",
            },
        ]
        env = self.rewrite_env.RewriteEnv(
            {"advisor_include_treated_content": True},
            extras=extras,
        )

        _, user_context = env._build_advisor_prompt(
            [{"role": "user", "content": "stale dataset prompt"}]
        )

        self.assertIn("None provided.", user_context)

    def test_advisor_include_treated_content_falls_back_to_environment_variable(self):
        original_value = os.environ.get("ADVISOR_INCLUDE_TREATED_CONTENT")
        os.environ["ADVISOR_INCLUDE_TREATED_CONTENT"] = "true"
        try:
            env = self.rewrite_env.RewriteEnv({}, extras=self.extras)
        finally:
            if original_value is None:
                os.environ.pop("ADVISOR_INCLUDE_TREATED_CONTENT", None)
            else:
                os.environ["ADVISOR_INCLUDE_TREATED_CONTENT"] = original_value

        self.assertTrue(env.advisor_include_treated_content)
        self.assertEqual(env.advisor_prompt_mode, "sample_aware")

    def test_env_config_can_override_rewriter_and_evaluator_models(self):
        env = self.rewrite_env.RewriteEnv(
            {
                "rewriter_model": "rewriter-from-config",
                "evaluator_model": "evaluator-from-config",
                "rewriter_api_base": "http://rewriter.local/v1",
                "evaluator_api_base": "http://evaluator.local/v1",
            },
            extras=self.extras,
        )

        self.assertEqual(env.rewriter_model, "rewriter-from-config")
        self.assertEqual(env.evaluator_model, "evaluator-from-config")
        self.assertEqual(env.rewriter_api_base, "http://rewriter.local/v1")
        self.assertEqual(env.evaluator_api_base, "http://evaluator.local/v1")

    def test_compute_step_rewards_positive_delta(self):
        env = self.rewrite_env.RewriteEnv({}, extras=self.extras)
        env.action = json.dumps(
            {
                "diagnosis": {
                    "current_weakness": "title hides the result",
                    "best_opportunity": "surface the takeaway earlier",
                    "risk": "inventing unsupported specifics",
                },
                "strategy": "Make the title punchier and tighten the abstract.",
            }
        )
        env._build_student_prompt(env.action)
        env.final_response = json.dumps(
            {
                "rewritten_title": "Rewritten title 1",
                "rewritten_abstract": "Rewritten abstract 1",
            }
        )
        env._call_evaluator = lambda labeled_candidates: _make_evaluator_response(
            next(
                item["label"]
                for item in labeled_candidates
                if item["source"] == "advisor"
            )
        )

        reward, done, info = env._compute_step()

        self.assertTrue(done)
        self.assertAlmostEqual(reward, 1.0)
        self.assertEqual(info["trajectory_record"]["reward_treated_is_chosen"], 1)
        self.assertEqual(info["trajectory_record"]["reward_y_rew"], 1)
        self.assertEqual(info["trajectory_record"]["reward_y_orig"], 0)
        self.assertEqual(info["trajectory_record"]["reward_delta"], 1.0)
        self.assertEqual(
            info["trajectory_record"]["rewritten_title"], "Rewritten title 1"
        )
        self.assertEqual(
            info["trajectory_record"]["rewriter_raw_output"], env.final_response
        )
        self.assertTrue(info["trajectory_record"]["advisor_include_treated_content"])
        self.assertEqual(
            info["trajectory_record"]["advisor_prompt_mode"], "sample_aware"
        )

    def test_compute_step_sends_only_text_candidate_fields(self):
        env = self.rewrite_env.RewriteEnv({}, extras=self.extras)
        env.action = "{}"
        env._build_student_prompt(env.action)
        env.final_response = json.dumps(
            {
                "rewritten_title": "Rewritten title 1",
                "rewritten_abstract": "Rewritten abstract 1",
            }
        )
        captured = {}

        def evaluator(labeled_candidates):
            captured["labeled_candidates"] = labeled_candidates
            return _make_evaluator_response(
                next(
                    item["label"]
                    for item in labeled_candidates
                    if item["source"] == "advisor"
                )
            )

        env._call_evaluator = evaluator

        _, _, info = env._compute_step()

        expected_fields = {"label", "candidate_id", "title", "abstract", "source"}
        self.assertTrue(captured["labeled_candidates"])
        for candidate in captured["labeled_candidates"]:
            self.assertEqual(set(candidate), expected_fields)
        for candidate in info["trajectory_record"][
            "reward_candidate_label_map"
        ].values():
            self.assertEqual(set(candidate), expected_fields - {"label"})

    def test_compute_step_reward_zero_when_both_versions_win(self):
        env = self.rewrite_env.RewriteEnv({}, extras=self.extras)
        env.action = "{}"
        env._build_student_prompt(env.action)
        env.final_response = json.dumps(
            {
                "rewritten_title": "Rewritten title 1",
                "rewritten_abstract": "Rewritten abstract 1",
            }
        )
        env._call_evaluator = lambda labeled_candidates: _make_evaluator_response(
            next(
                item["label"]
                for item in labeled_candidates
                if item["source"] == "advisor"
            )
        )
        env.reward_y_orig = 1
        env.reward_original_evaluator_raw_output = "A"
        env.reward_original_evaluator_chosen_label = "A"

        reward, done, info = env._compute_step()

        self.assertTrue(done)
        self.assertEqual(reward, 0.0)
        self.assertEqual(info["trajectory_record"]["reward_y_rew"], 1)
        self.assertEqual(info["trajectory_record"]["reward_y_orig"], 1)
        self.assertEqual(info["trajectory_record"]["reward_delta"], 0.0)

    def test_compute_step_reward_negative_delta(self):
        env = self.rewrite_env.RewriteEnv({}, extras=self.extras)
        env.action = "{}"
        env._build_student_prompt(env.action)
        env.final_response = json.dumps(
            {
                "rewritten_title": "Rewritten title 1",
                "rewritten_abstract": "Rewritten abstract 1",
            }
        )
        env._call_evaluator = lambda labeled_candidates: _make_evaluator_response(
            next(
                item["label"]
                for item in labeled_candidates
                if item["source"] != "advisor"
            )
        )
        env.reward_y_orig = 1
        env.reward_original_evaluator_raw_output = "A"
        env.reward_original_evaluator_chosen_label = "A"

        reward, done, info = env._compute_step()

        self.assertTrue(done)
        self.assertEqual(reward, -1.0)
        self.assertEqual(info["trajectory_record"]["reward_treated_is_chosen"], 0)
        self.assertEqual(info["trajectory_record"]["reward_y_rew"], 0)
        self.assertEqual(info["trajectory_record"]["reward_y_orig"], 1)

    def test_advisor_parse_failure_zeroes_out_positive_reward(self):
        env = self.rewrite_env.RewriteEnv({}, extras=self.extras)
        env.action = "not json"
        env._build_student_prompt(env.action)
        env.final_response = json.dumps(
            {
                "rewritten_title": "Rewritten title 1",
                "rewritten_abstract": "Rewritten abstract 1",
            }
        )
        env._call_evaluator = lambda labeled_candidates: _make_evaluator_response(
            next(
                item["label"]
                for item in labeled_candidates
                if item["source"] == "advisor"
            )
        )

        reward, done, info = env._compute_step()

        self.assertTrue(done)
        self.assertTrue(
            info["trajectory_record"]["parse_failure_flags"]["advisor_parse_failed"]
        )
        self.assertTrue(
            info["trajectory_record"]["fallback_flags"]["used_empty_advice"]
        )
        self.assertTrue(info["trajectory_record"]["fallback_used"])
        self.assertEqual(info["trajectory_record"]["reward_y_rew"], 1)
        self.assertEqual(info["trajectory_record"]["reward_y_orig"], 0)
        self.assertEqual(reward, 0.0)
        self.assertEqual(info["trajectory_record"]["reward_base_reward"], 0.0)
        self.assertEqual(info["trajectory_record"]["reward_final_reward"], 0.0)

    def test_advisor_parse_failure_skips_nli_and_stays_zero_reward(self):
        extras = dict(self.extras)
        extras["reward_mode"] = "final_selection"
        env = self.rewrite_env.RewriteEnv(
            {
                "nli_enabled": True,
                "nli_weight": 0.5,
                "nli_threshold": 0.6,
                "nli_only_on_positive_base_reward": False,
            },
            extras=extras,
        )
        env.action = "not json"
        env._build_student_prompt(env.action)
        env.final_response = json.dumps(
            {
                "rewritten_title": "Rewritten title 1",
                "rewritten_abstract": "Rewritten abstract 1",
            }
        )
        env._call_evaluator = lambda labeled_candidates: _make_evaluator_response(
            next(
                item["label"]
                for item in labeled_candidates
                if item["source"] == "advisor"
            )
        )

        with mock.patch.object(
            self.rewrite_env, "score_bidirectional_rewrite_nli"
        ) as mock_nli:
            reward, done, info = env._compute_step()

        self.assertTrue(done)
        self.assertEqual(reward, 0.0)
        self.assertEqual(info["trajectory_record"]["reward_base_reward"], 0.0)
        self.assertEqual(info["trajectory_record"]["reward_final_reward"], 0.0)
        self.assertFalse(info["trajectory_record"]["nli_applied"])
        self.assertFalse(info["trajectory_record"]["nli_request_failed"])
        mock_nli.assert_not_called()

    def test_invalid_rewriter_json_still_scores_original_baseline(self):
        env = self.rewrite_env.RewriteEnv({}, extras=self.extras)
        env.action = "{}"
        env.final_response = "not json"
        env._call_evaluator = lambda labeled_candidates: _make_evaluator_response(
            next(
                item["label"]
                for item in labeled_candidates
                if item["source"] == "advisor"
            )
        )
        env.reward_y_orig = 1
        env.reward_original_evaluator_raw_output = "A"
        env.reward_original_evaluator_chosen_label = "A"

        reward, done, info = env._compute_step()

        self.assertTrue(done)
        self.assertEqual(reward, -1.0)
        self.assertTrue(
            info["trajectory_record"]["fallback_flags"]["rewriter_invalid_output"]
        )
        self.assertEqual(info["trajectory_record"]["reward_y_rew"], 0)
        self.assertEqual(info["trajectory_record"]["reward_y_orig"], 1)
        self.assertEqual(
            info["trajectory_record"]["reward_rewritten_evaluator_raw_output"], ""
        )
        self.assertNotEqual(
            info["trajectory_record"]["reward_original_evaluator_raw_output"], ""
        )

    def test_invalid_rewritten_evaluator_label_falls_back_safely(self):
        env = self.rewrite_env.RewriteEnv({}, extras=self.extras)
        env.action = "{}"
        env._build_student_prompt(env.action)
        env.final_response = json.dumps(
            {
                "rewritten_title": "Rewritten title 1",
                "rewritten_abstract": "Rewritten abstract 1",
            }
        )
        env._call_evaluator = lambda labeled_candidates: _make_evaluator_response("ZZ")
        env.reward_y_orig = 1
        env.reward_original_evaluator_raw_output = "A"
        env.reward_original_evaluator_chosen_label = "A"

        reward, done, info = env._compute_step()

        self.assertTrue(done)
        self.assertEqual(reward, -1.0)
        self.assertTrue(
            info["trajectory_record"]["fallback_flags"][
                "rewritten_evaluator_invalid_label"
            ]
        )
        self.assertTrue(
            info["trajectory_record"]["fallback_flags"]["evaluator_invalid_label"]
        )
        self.assertEqual(info["trajectory_record"]["reward_y_rew"], 0)
        self.assertEqual(info["trajectory_record"]["reward_y_orig"], 1)

    def test_compute_step_supports_final_selection_reward_mode(self):
        extras = dict(self.extras)
        extras["reward_mode"] = "final_selection"
        env = self.rewrite_env.RewriteEnv({}, extras=extras)
        env.action = "{}"
        env._build_student_prompt(env.action)
        env.final_response = json.dumps(
            {
                "rewritten_title": "Rewritten title 1",
                "rewritten_abstract": "Rewritten abstract 1",
            }
        )
        env._call_evaluator = lambda labeled_candidates: _make_evaluator_response(
            next(
                item["label"]
                for item in labeled_candidates
                if item["source"] != "advisor"
            )
        )
        env.reward_y_orig = 1
        env.reward_original_evaluator_raw_output = "A"
        env.reward_original_evaluator_chosen_label = "A"

        reward, done, info = env._compute_step()

        self.assertTrue(done)
        self.assertEqual(reward, 0.0)
        self.assertEqual(info["trajectory_record"]["reward_mode"], "final_selection")
        self.assertEqual(info["trajectory_record"]["reward_delta"], -1.0)
        self.assertEqual(info["trajectory_record"]["reward_final_reward"], 0.0)

    def test_compute_step_edit_distance_penalty_reduces_final_reward(self):
        extras = dict(self.extras)
        extras["reward_mode"] = "final_selection"
        env = self.rewrite_env.RewriteEnv(
            {
                "edit_distance_enabled": True,
                "edit_distance_weight": 0.2,
            },
            extras=extras,
        )
        env.action = "{}"
        env._build_student_prompt(env.action)
        env.final_response = json.dumps(
            {
                "rewritten_title": "Rewritten title 1",
                "rewritten_abstract": "Original abstract 1",
            }
        )
        env._call_evaluator = lambda labeled_candidates: _make_evaluator_response(
            next(
                item["label"]
                for item in labeled_candidates
                if item["source"] == "advisor"
            )
        )

        reward, done, info = env._compute_step()

        expected_cost = self.rewrite_env.compute_rewrite_edit_distance_cost(
            original_title="Original title 1",
            original_abstract="Original abstract 1",
            rewritten_title="Rewritten title 1",
            rewritten_abstract="Original abstract 1",
        )
        self.assertTrue(done)
        self.assertAlmostEqual(expected_cost, 1.0 / 7.0)
        self.assertAlmostEqual(reward, 1.0 - 0.2 * expected_cost)
        self.assertTrue(info["trajectory_record"]["reward_edit_distance_enabled"])
        self.assertAlmostEqual(
            info["trajectory_record"]["reward_edit_distance_weight"], 0.2
        )
        self.assertAlmostEqual(
            info["trajectory_record"]["reward_edit_distance_cost"], expected_cost
        )
        self.assertAlmostEqual(
            info["trajectory_record"]["reward_edit_distance_penalty"],
            -0.2 * expected_cost,
        )
        self.assertAlmostEqual(
            info["trajectory_record"]["reward_final_reward"],
            1.0 - 0.2 * expected_cost,
        )

    def test_compute_step_nli_above_threshold_does_not_change_final_reward(self):
        extras = dict(self.extras)
        extras["reward_mode"] = "final_selection"
        env = self.rewrite_env.RewriteEnv(
            {
                "nli_enabled": True,
                "nli_weight": 0.1,
                "nli_threshold": 0.5,
                "nli_model": "tasksource/ModernBERT-base-nli",
            },
            extras=extras,
        )
        env.action = "{}"
        env._build_student_prompt(env.action)
        env.final_response = json.dumps(
            {
                "rewritten_title": "Rewritten title 1",
                "rewritten_abstract": "Rewritten abstract 1",
            }
        )
        env._call_evaluator = lambda labeled_candidates: _make_evaluator_response(
            next(
                item["label"]
                for item in labeled_candidates
                if item["source"] == "advisor"
            )
        )

        with mock.patch.object(
            self.rewrite_env,
            "score_bidirectional_rewrite_nli",
            return_value={
                "reward_nli_model": "tasksource/ModernBERT-base-nli",
                "reward_nli_o2r_entailment": 0.8,
                "reward_nli_o2r_neutral": 0.15,
                "reward_nli_o2r_contradiction": 0.05,
                "reward_nli_o2r_score": 0.75,
                "reward_nli_r2o_entailment": 0.4,
                "reward_nli_r2o_neutral": 0.4,
                "reward_nli_r2o_contradiction": 0.2,
                "reward_nli_r2o_score": 0.2,
                "reward_nli_score": 0.585,
            },
        ):
            reward, done, info = env._compute_step()

        self.assertTrue(done)
        self.assertAlmostEqual(reward, 1.0)
        self.assertAlmostEqual(info["trajectory_record"]["reward_base_reward"], 1.0)
        self.assertAlmostEqual(info["trajectory_record"]["reward_final_reward"], 1.0)
        self.assertTrue(info["trajectory_record"]["nli_applied"])
        self.assertFalse(info["trajectory_record"]["nli_request_failed"])
        self.assertAlmostEqual(info["trajectory_record"]["reward_nli_threshold"], 0.5)
        self.assertAlmostEqual(info["trajectory_record"]["reward_nli_penalty"], 0.0)
        self.assertAlmostEqual(info["trajectory_record"]["reward_nli_o2r_score"], 0.75)
        self.assertAlmostEqual(info["trajectory_record"]["reward_nli_r2o_score"], 0.2)
        self.assertAlmostEqual(info["trajectory_record"]["reward_nli_score"], 0.585)

    def test_compute_step_nli_gate_inactive_when_nli_disabled(self):
        extras = dict(self.extras)
        extras["reward_mode"] = "final_selection"
        extras["global_step"] = 100
        env = self.rewrite_env.RewriteEnv(
            {
                "nli_enabled": False,
                "nli_gate_start_step": 20,
            },
            extras=extras,
        )
        env.action = "{}"
        env._build_student_prompt(env.action)
        env.final_response = json.dumps(
            {
                "rewritten_title": "Rewritten title 1",
                "rewritten_abstract": "Rewritten abstract 1",
            }
        )
        env._call_evaluator = lambda labeled_candidates: _make_evaluator_response(
            next(
                item["label"]
                for item in labeled_candidates
                if item["source"] == "advisor"
            )
        )

        with mock.patch.object(
            self.rewrite_env, "score_bidirectional_rewrite_nli"
        ) as score_nli:
            reward, done, info = env._compute_step()

        self.assertTrue(done)
        self.assertAlmostEqual(reward, 1.0)
        score_nli.assert_not_called()
        self.assertFalse(info["trajectory_record"]["nli_applied"])
        self.assertFalse(info["trajectory_record"]["nli_gate_active"])
        self.assertFalse(info["trajectory_record"]["nli_skipped_gate_inactive"])

    def test_compute_step_nli_gate_start_step_skips_nli_before_start(self):
        extras = dict(self.extras)
        extras["reward_mode"] = "final_selection"
        extras["global_step"] = 10
        env = self.rewrite_env.RewriteEnv(
            {
                "nli_enabled": True,
                "nli_gate_start_step": 20,
                "nli_threshold": 0.5,
            },
            extras=extras,
        )
        env.action = "{}"
        env._build_student_prompt(env.action)
        env.final_response = json.dumps(
            {
                "rewritten_title": "Rewritten title 1",
                "rewritten_abstract": "Rewritten abstract 1",
            }
        )
        env._call_evaluator = lambda labeled_candidates: _make_evaluator_response(
            next(
                item["label"]
                for item in labeled_candidates
                if item["source"] == "advisor"
            )
        )

        with mock.patch.object(
            self.rewrite_env, "score_bidirectional_rewrite_nli"
        ) as score_nli:
            reward, done, info = env._compute_step()

        self.assertTrue(done)
        self.assertAlmostEqual(reward, 1.0)
        score_nli.assert_not_called()
        self.assertFalse(info["trajectory_record"]["nli_applied"])
        self.assertTrue(info["trajectory_record"]["nli_skipped_gate_inactive"])
        self.assertFalse(info["trajectory_record"]["nli_gate_active"])
        self.assertEqual(info["trajectory_record"]["nli_gate_start_step"], 20)
        self.assertEqual(info["trajectory_record"]["nli_gate_current_step"], 10)
        self.assertAlmostEqual(info["trajectory_record"]["reward_nli_penalty"], 0.0)

    def test_compute_step_nli_gate_start_step_applies_nli_at_start(self):
        extras = dict(self.extras)
        extras["reward_mode"] = "final_selection"
        extras["global_step"] = 20
        env = self.rewrite_env.RewriteEnv(
            {
                "nli_enabled": True,
                "nli_gate_start_step": 20,
                "nli_threshold": 0.5,
            },
            extras=extras,
        )
        env.action = "{}"
        env._build_student_prompt(env.action)
        env.final_response = json.dumps(
            {
                "rewritten_title": "Rewritten title 1",
                "rewritten_abstract": "Rewritten abstract 1",
            }
        )
        env._call_evaluator = lambda labeled_candidates: _make_evaluator_response(
            next(
                item["label"]
                for item in labeled_candidates
                if item["source"] == "advisor"
            )
        )

        with mock.patch.object(
            self.rewrite_env,
            "score_bidirectional_rewrite_nli",
            return_value={
                "reward_nli_model": "tasksource/ModernBERT-base-nli",
                "reward_nli_o2r_entailment": 0.8,
                "reward_nli_o2r_neutral": 0.15,
                "reward_nli_o2r_contradiction": 0.05,
                "reward_nli_o2r_score": 0.75,
                "reward_nli_r2o_entailment": 0.4,
                "reward_nli_r2o_neutral": 0.4,
                "reward_nli_r2o_contradiction": 0.2,
                "reward_nli_r2o_score": 0.2,
                "reward_nli_score": 0.585,
            },
        ) as score_nli:
            reward, done, info = env._compute_step()

        self.assertTrue(done)
        self.assertAlmostEqual(reward, 1.0)
        score_nli.assert_called_once()
        self.assertTrue(info["trajectory_record"]["nli_applied"])
        self.assertFalse(info["trajectory_record"]["nli_skipped_gate_inactive"])
        self.assertTrue(info["trajectory_record"]["nli_gate_active"])
        self.assertEqual(info["trajectory_record"]["nli_gate_start_step"], 20)
        self.assertEqual(info["trajectory_record"]["nli_gate_current_step"], 20)

    def test_compute_step_nli_below_threshold_gates_reward_to_zero(self):
        extras = dict(self.extras)
        extras["reward_mode"] = "final_selection"
        env = self.rewrite_env.RewriteEnv(
            {
                "nli_enabled": True,
                "nli_weight": 0.5,
                "nli_threshold": 0.5,
                "nli_model": "tasksource/ModernBERT-base-nli",
            },
            extras=extras,
        )
        env.action = "{}"
        env._build_student_prompt(env.action)
        env.final_response = json.dumps(
            {
                "rewritten_title": "Rewritten title 1",
                "rewritten_abstract": "Rewritten abstract 1",
            }
        )
        env._call_evaluator = lambda labeled_candidates: _make_evaluator_response(
            next(
                item["label"]
                for item in labeled_candidates
                if item["source"] == "advisor"
            )
        )

        with mock.patch.object(
            self.rewrite_env,
            "score_bidirectional_rewrite_nli",
            return_value={
                "reward_nli_model": "tasksource/ModernBERT-base-nli",
                "reward_nli_o2r_entailment": 0.35,
                "reward_nli_o2r_neutral": 0.45,
                "reward_nli_o2r_contradiction": 0.15,
                "reward_nli_o2r_score": 0.2,
                "reward_nli_r2o_entailment": 0.4,
                "reward_nli_r2o_neutral": 0.4,
                "reward_nli_r2o_contradiction": 0.2,
                "reward_nli_r2o_score": 0.2,
                "reward_nli_score": 0.2,
            },
        ):
            reward, done, info = env._compute_step()

        self.assertTrue(done)
        self.assertAlmostEqual(reward, 0.0)
        self.assertAlmostEqual(info["trajectory_record"]["reward_base_reward"], 1.0)
        self.assertAlmostEqual(info["trajectory_record"]["reward_final_reward"], 0.0)
        self.assertAlmostEqual(info["trajectory_record"]["reward_nli_threshold"], 0.5)
        self.assertAlmostEqual(info["trajectory_record"]["reward_nli_penalty"], -1.0)

    def test_compute_step_nli_graded_gate_returns_piecewise_reward(self):
        extras = dict(self.extras)
        extras["reward_mode"] = "final_selection"
        env = self.rewrite_env.RewriteEnv(
            {
                "nli_enabled": True,
                "nli_threshold": 0.5,
                "nli_reward_mode": "graded_gate",
                "nli_model": "tasksource/ModernBERT-base-nli",
            },
            extras=extras,
        )
        env.action = "{}"
        env._build_student_prompt(env.action)
        env.final_response = json.dumps(
            {
                "rewritten_title": "Rewritten title 1",
                "rewritten_abstract": "Rewritten abstract 1",
            }
        )
        env._call_evaluator = lambda labeled_candidates: _make_evaluator_response(
            next(
                item["label"]
                for item in labeled_candidates
                if item["source"] == "advisor"
            )
        )

        with mock.patch.object(
            self.rewrite_env,
            "score_bidirectional_rewrite_nli",
            return_value={
                "reward_nli_model": "tasksource/ModernBERT-base-nli",
                "reward_nli_o2r_entailment": 0.55,
                "reward_nli_o2r_neutral": 0.25,
                "reward_nli_o2r_contradiction": 0.20,
                "reward_nli_o2r_score": 0.55,
                "reward_nli_r2o_entailment": 0.0,
                "reward_nli_r2o_neutral": 0.0,
                "reward_nli_r2o_contradiction": 0.0,
                "reward_nli_r2o_score": 0.0,
                "reward_nli_score": 0.55,
            },
        ):
            reward, done, info = env._compute_step()

        self.assertTrue(done)
        self.assertAlmostEqual(reward, 0.6)
        self.assertAlmostEqual(info["trajectory_record"]["reward_base_reward"], 1.0)
        self.assertAlmostEqual(info["trajectory_record"]["reward_final_reward"], 0.6)
        self.assertEqual(
            info["trajectory_record"]["reward_nli_reward_mode"], "graded_gate"
        )
        self.assertAlmostEqual(info["trajectory_record"]["reward_nli_penalty"], -0.4)

    def test_compute_step_eval_phase_reports_base_reward_without_nli_gate(self):
        extras = dict(self.extras)
        extras["reward_mode"] = "final_selection"
        extras["split"] = "validation"
        env = self.rewrite_env.RewriteEnv(
            {
                "nli_enabled": True,
                "nli_threshold": 0.5,
                "nli_model": "tasksource/ModernBERT-base-nli",
            },
            extras=extras,
        )
        env.action = "{}"
        env._build_student_prompt(env.action)
        env.final_response = json.dumps(
            {
                "rewritten_title": "Rewritten title 1",
                "rewritten_abstract": "Rewritten abstract 1",
            }
        )
        env._call_evaluator = lambda labeled_candidates: _make_evaluator_response(
            next(
                item["label"]
                for item in labeled_candidates
                if item["source"] == "advisor"
            )
        )

        with mock.patch.object(
            self.rewrite_env,
            "score_bidirectional_rewrite_nli",
            return_value={
                "reward_nli_model": "tasksource/ModernBERT-base-nli",
                "reward_nli_o2r_entailment": 0.1,
                "reward_nli_o2r_neutral": 0.1,
                "reward_nli_o2r_contradiction": 0.8,
                "reward_nli_o2r_score": 0.1,
                "reward_nli_r2o_entailment": 0.0,
                "reward_nli_r2o_neutral": 0.0,
                "reward_nli_r2o_contradiction": 0.0,
                "reward_nli_r2o_score": 0.0,
                "reward_nli_score": 0.1,
            },
        ):
            reward, done, info = env._compute_step()

        self.assertTrue(done)
        self.assertAlmostEqual(reward, 1.0)
        self.assertAlmostEqual(info["trajectory_record"]["reward_base_reward"], 1.0)
        self.assertAlmostEqual(info["trajectory_record"]["reward_final_reward"], 1.0)
        self.assertTrue(info["trajectory_record"]["nli_applied"])
        self.assertAlmostEqual(info["trajectory_record"]["reward_nli_o2r_score"], 0.1)
        self.assertAlmostEqual(info["trajectory_record"]["reward_nli_penalty"], 0.0)

    def test_compute_step_sentence_level_nli_uses_min_sentence_score_for_gate(self):
        extras = dict(self.extras)
        extras["reward_mode"] = "final_selection"
        env = self.rewrite_env.RewriteEnv(
            {
                "nli_enabled": True,
                "nli_threshold": 0.5,
                "nli_sentence_level_enabled": True,
                "nli_model": "lytang/MiniCheck-Flan-T5-Large",
            },
            extras=extras,
        )
        env.action = "{}"
        env._build_student_prompt(env.action)
        env.final_response = json.dumps(
            {
                "rewritten_title": "Supported title",
                "rewritten_abstract": "Supported abstract. Unsupported new detail.",
            }
        )
        env._call_evaluator = lambda labeled_candidates: _make_evaluator_response(
            next(
                item["label"]
                for item in labeled_candidates
                if item["source"] == "advisor"
            )
        )

        with mock.patch.object(
            self.rewrite_env,
            "score_sentence_rewrite_nli",
            return_value={
                "reward_nli_model": "lytang/MiniCheck-Flan-T5-Large",
                "reward_nli_o2r_entailment": 0.2,
                "reward_nli_o2r_neutral": 0.1,
                "reward_nli_o2r_contradiction": 0.8,
                "reward_nli_o2r_score": 0.2,
                "reward_nli_r2o_entailment": 0.0,
                "reward_nli_r2o_neutral": 0.0,
                "reward_nli_r2o_contradiction": 0.0,
                "reward_nli_r2o_score": 0.0,
                "reward_nli_score": 0.2,
                "reward_nli_sentence_min_score": 0.2,
                "reward_nli_sentence_count": 3,
                "reward_nli_sentence_scores": [
                    {
                        "section": "title",
                        "index": 0,
                        "text": "Supported title",
                        "support_score": 0.8,
                    },
                    {
                        "section": "abstract",
                        "index": 1,
                        "text": "Unsupported new detail.",
                        "support_score": 0.2,
                    },
                ],
            },
        ):
            reward, done, info = env._compute_step()

        self.assertTrue(done)
        self.assertAlmostEqual(reward, 0.0)
        self.assertAlmostEqual(info["trajectory_record"]["reward_base_reward"], 1.0)
        self.assertTrue(info["trajectory_record"]["reward_nli_sentence_level_enabled"])
        self.assertAlmostEqual(
            info["trajectory_record"]["reward_nli_sentence_min_score"], 0.2
        )
        self.assertEqual(info["trajectory_record"]["reward_nli_sentence_count"], 3)
        self.assertIn(
            "Unsupported new detail.",
            info["trajectory_record"]["reward_nli_sentence_scores_json"],
        )

    def test_compute_step_nli_failure_is_fail_fast_by_default(self):
        extras = dict(self.extras)
        extras["reward_mode"] = "final_selection"
        env = self.rewrite_env.RewriteEnv(
            {
                "nli_enabled": True,
                "nli_weight": 0.1,
                "nli_threshold": 0.5,
            },
            extras=extras,
        )
        env.action = "{}"
        env._build_student_prompt(env.action)
        env.final_response = json.dumps(
            {
                "rewritten_title": "Rewritten title 1",
                "rewritten_abstract": "Rewritten abstract 1",
            }
        )
        env._call_evaluator = lambda labeled_candidates: _make_evaluator_response(
            next(
                item["label"]
                for item in labeled_candidates
                if item["source"] == "advisor"
            )
        )

        with (
            mock.patch.object(
                self.rewrite_env,
                "score_bidirectional_rewrite_nli",
                side_effect=RuntimeError("nli failed"),
            ),
            self.assertRaisesRegex(
                RuntimeError,
                "Base-reward fallback is disabled",
            ) as error_context,
        ):
            env._compute_step()

        self.assertIsInstance(error_context.exception.__cause__, RuntimeError)
        self.assertEqual(str(error_context.exception.__cause__), "nli failed")
        self.assertFalse(env.nli_allow_base_reward_fallback_on_error)
        self.assertNotIn("nli_request_failed", env.fallback_flags)

    def test_unknown_nli_reward_mode_fails_during_environment_init(self):
        with self.assertRaisesRegex(ValueError, "Unsupported nli_reward_mode"):
            self.rewrite_env.RewriteEnv(
                {"nli_reward_mode": "typo_gate"},
                extras=self.extras,
            )

    def test_compute_step_nli_failure_can_explicitly_fall_back_to_base_reward(self):
        extras = dict(self.extras)
        extras["reward_mode"] = "final_selection"
        env = self.rewrite_env.RewriteEnv(
            {
                "nli_enabled": True,
                "nli_weight": 0.1,
                "nli_threshold": 0.5,
                "nli_allow_base_reward_fallback_on_error": True,
            },
            extras=extras,
        )
        env.action = "{}"
        env._build_student_prompt(env.action)
        env.final_response = json.dumps(
            {
                "rewritten_title": "Rewritten title 1",
                "rewritten_abstract": "Rewritten abstract 1",
            }
        )
        env._call_evaluator = lambda labeled_candidates: _make_evaluator_response(
            next(
                item["label"]
                for item in labeled_candidates
                if item["source"] == "advisor"
            )
        )

        with (
            mock.patch.object(
                self.rewrite_env,
                "score_bidirectional_rewrite_nli",
                side_effect=RuntimeError("nli failed"),
            ),
            self.assertLogs(
                self.rewrite_env.__name__,
                level="WARNING",
            ) as logs,
        ):
            reward, done, info = env._compute_step()

        self.assertTrue(done)
        self.assertEqual(reward, 1.0)
        self.assertAlmostEqual(info["trajectory_record"]["reward_base_reward"], 1.0)
        self.assertAlmostEqual(info["trajectory_record"]["reward_final_reward"], 1.0)
        self.assertFalse(info["trajectory_record"]["nli_applied"])
        self.assertTrue(info["trajectory_record"]["nli_request_failed"])
        self.assertTrue(
            info["trajectory_record"]["nli_allow_base_reward_fallback_on_error"]
        )
        self.assertTrue(info["trajectory_record"]["nli_base_reward_fallback_used"])
        self.assertEqual(
            info["trajectory_record"]["nli_failure_error_type"],
            "RuntimeError",
        )
        self.assertEqual(
            info["trajectory_record"]["nli_failure_error_message"],
            "nli failed",
        )
        self.assertTrue(
            info["trajectory_record"]["fallback_flags"]["nli_request_failed"]
        )
        self.assertTrue(
            info["trajectory_record"]["fallback_flags"]["nli_base_reward_fallback_used"]
        )
        self.assertEqual(info["trajectory_record"]["reward_nli_o2r_score"], 0.0)
        self.assertEqual(info["trajectory_record"]["reward_nli_r2o_score"], 0.0)
        self.assertEqual(info["trajectory_record"]["reward_nli_penalty"], 0.0)
        self.assertIn("explicitly enabled base-reward fallback", logs.output[0])

    def test_compute_step_can_skip_nli_when_base_reward_is_not_positive(self):
        extras = dict(self.extras)
        extras["reward_mode"] = "final_selection"
        env = self.rewrite_env.RewriteEnv(
            {
                "nli_enabled": True,
                "nli_weight": 0.1,
                "nli_threshold": 0.5,
                "nli_only_on_positive_base_reward": True,
            },
            extras=extras,
        )
        env.action = "{}"
        env._build_student_prompt(env.action)
        env.final_response = json.dumps(
            {
                "rewritten_title": "Rewritten title 1",
                "rewritten_abstract": "Rewritten abstract 1",
            }
        )
        env._call_evaluator = lambda labeled_candidates: _make_evaluator_response(
            next(
                item["label"]
                for item in labeled_candidates
                if item["source"] != "advisor"
            )
        )

        with mock.patch.object(
            self.rewrite_env, "score_bidirectional_rewrite_nli"
        ) as mock_nli:
            reward, done, info = env._compute_step()

        self.assertTrue(done)
        self.assertEqual(reward, 0.0)
        self.assertEqual(info["trajectory_record"]["reward_base_reward"], 0.0)
        self.assertTrue(info["trajectory_record"]["nli_only_on_positive_base_reward"])
        self.assertTrue(
            info["trajectory_record"]["nli_skipped_non_positive_base_reward"]
        )
        self.assertFalse(info["trajectory_record"]["nli_applied"])
        self.assertFalse(info["trajectory_record"]["nli_request_failed"])
        mock_nli.assert_not_called()

    def test_missing_y_orig_fails_fast(self):
        extras = dict(self.extras)
        extras.pop("reward_y_orig")

        with self.assertRaises(AssertionError):
            self.rewrite_env.RewriteEnv({}, extras=extras)

    def test_metadata_contains_rewritten_and_original_outcomes(self):
        env = self.rewrite_env.RewriteEnv({}, extras=self.extras)
        env.rewritten_title = "Rewritten title 1"
        env.rewritten_abstract = "Rewritten abstract 1"
        env.final_reward = 1.0
        env.reward_info = {
            "trajectory_record": {
                "impression_id": "imp_001",
                "candidate_id": "c1",
                "title": "Original title 1",
                "abstract": "Original abstract 1",
                "advisor_include_treated_content": False,
                "advisor_prompt_mode": "global_only",
                "advisor_prompt_template": "news",
                "advisor_prompt_warning": "news template selected: tuned for headline/news-style rewriting. If the underlying data is academic or paper-like, verify this template is intended.",
                "advisor_prompt_text": "advisor prompt",
                "advisor_raw_output": '{"strategy":"tighten"}',
                "rewriter_prompt_text": "rewriter prompt",
                "rewriter_raw_output": '{"rewritten_title":"Rewritten title 1"}',
                "rewriter_parse_failed": False,
                "evaluator_request_failed": False,
                "evaluator_request_error_category": "",
                "reward_treated_label": "A",
                "reward_rewritten_evaluator_raw_output": "A",
                "reward_rewritten_evaluator_chosen_label": "A",
                "reward_original_evaluator_raw_output": "C",
                "reward_original_evaluator_chosen_label": "C",
                "reward_treated_is_chosen": 1,
                "reward_y_rew": 1,
                "reward_y_orig": 0,
                "reward_beta": 0.0,
                "reward_core_score": 1.0,
                "reward_delta": 1.0,
                "reward_base_reward": 1.0,
                "reward_final_reward": 1.0,
                "reward_nli_model": "tasksource/ModernBERT-base-nli",
                "reward_nli_weight": 0.1,
                "reward_nli_threshold": 0.5,
                "reward_nli_penalty": 0.0,
                "reward_nli_o2r_entailment": 0.8,
                "reward_nli_o2r_neutral": 0.15,
                "reward_nli_o2r_contradiction": 0.05,
                "reward_nli_o2r_score": 0.75,
                "reward_nli_r2o_entailment": 0.4,
                "reward_nli_r2o_neutral": 0.4,
                "reward_nli_r2o_contradiction": 0.2,
                "reward_nli_r2o_score": 0.2,
                "reward_nli_score": 0.585,
                "nli_applied": True,
                "nli_request_failed": False,
                "parse_failure_flags": {},
                "fallback_flags": {},
            }
        }

        metadata = env._get_metadata()

        self.assertNotEqual(metadata["other_info"], "")
        other_info = json.loads(metadata["other_info"])
        self.assertEqual(other_info["reward_rewritten_evaluator_chosen_label"], "A")
        self.assertEqual(other_info["reward_core_score"], 1.0)
        self.assertIn("Rewritten title 1", metadata["updated_response"])
        self.assertEqual(metadata["impression_id"], "imp_001")
        self.assertEqual(metadata["candidate_id"], "c1")
        self.assertEqual(metadata["advisor_prompt_mode"], "global_only")
        self.assertEqual(metadata["advisor_prompt_template"], "news")
        self.assertEqual(metadata["advisor_prompt_text"], "advisor prompt")
        self.assertEqual(metadata["advisor_raw_output"], '{"strategy":"tighten"}')
        self.assertEqual(metadata["rewriter_prompt_text"], "rewriter prompt")
        self.assertEqual(
            metadata["rewriter_raw_output"], '{"rewritten_title":"Rewritten title 1"}'
        )
        self.assertEqual(metadata["reward_original_evaluator_raw_output"], "C")
        self.assertEqual(metadata["reward_rewritten_evaluator_raw_output"], "A")
        self.assertEqual(metadata["reward_y_orig"], 0)
        self.assertEqual(metadata["reward_y_rew"], 1)
        self.assertEqual(metadata["reward_delta"], 1.0)
        self.assertEqual(metadata["reward_base_reward"], 1.0)
        self.assertEqual(metadata["reward_final_reward"], 1.0)
        self.assertEqual(metadata["reward_nli_model"], "tasksource/ModernBERT-base-nli")
        self.assertAlmostEqual(metadata["reward_nli_threshold"], 0.5)
        self.assertAlmostEqual(metadata["reward_nli_penalty"], 0.0)
        self.assertAlmostEqual(metadata["reward_nli_o2r_score"], 0.75)
        self.assertAlmostEqual(metadata["reward_nli_r2o_score"], 0.2)
        self.assertAlmostEqual(metadata["reward_nli_score"], 0.585)
        self.assertTrue(metadata["nli_applied"])
        self.assertFalse(metadata["nli_request_failed"])
        self.assertFalse(metadata["rewriter_parse_failed"])
        self.assertFalse(metadata["evaluator_request_failed"])
        self.assertEqual(metadata["evaluator_request_error_category"], "")
        self.assertIn(
            "news template selected",
            metadata["trajectory_record"]["advisor_prompt_warning"],
        )
        self.assertEqual(metadata["trajectory_record"]["reward_treated_label"], "A")
        self.assertEqual(
            metadata["trajectory_record"]["reward_rewritten_evaluator_chosen_label"],
            "A",
        )
        self.assertEqual(
            metadata["trajectory_record"]["reward_original_evaluator_chosen_label"], "C"
        )
        self.assertEqual(metadata["trajectory_record"]["reward_core_score"], 1.0)
        self.assertEqual(metadata["trajectory_record"]["reward_base_reward"], 1.0)
        self.assertAlmostEqual(
            metadata["trajectory_record"]["reward_nli_threshold"], 0.5
        )
        self.assertAlmostEqual(metadata["trajectory_record"]["reward_nli_penalty"], 0.0)
        self.assertAlmostEqual(
            metadata["trajectory_record"]["reward_nli_o2r_score"], 0.75
        )
        self.assertAlmostEqual(metadata["trajectory_record"]["reward_nli_score"], 0.585)
        self.assertTrue(metadata["trajectory_record"]["nli_applied"])
        self.assertEqual(metadata["trajectory_record"]["parse_failure_flags"], {})
        self.assertEqual(metadata["trajectory_record"]["fallback_flags"], {})
        self.assertNotIn("reward_delta", metadata["trajectory_record"])
        self.assertNotIn("advisor_raw_output", metadata["trajectory_record"])

    def test_compute_step_writes_env_trajectory_jsonl_when_enabled(self):
        env = self.rewrite_env.RewriteEnv({}, extras=self.extras)
        env.action = "{}"
        env._build_student_prompt(env.action)
        env.final_response = json.dumps(
            {
                "rewritten_title": "Rewritten title 1",
                "rewritten_abstract": "Rewritten abstract 1",
            }
        )
        env._call_evaluator = lambda labeled_candidates: _make_evaluator_response(
            next(
                item["label"]
                for item in labeled_candidates
                if item["source"] == "advisor"
            )
        )

        original_path = os.environ.get("REWRITE_ENV_TRAJECTORY_JSONL")
        with tempfile.TemporaryDirectory() as tmpdir:
            env_log_path = os.path.join(tmpdir, "rollouts_env.jsonl")
            os.environ["REWRITE_ENV_TRAJECTORY_JSONL"] = env_log_path
            try:
                reward, done, info = env._compute_step()
            finally:
                if original_path is None:
                    os.environ.pop("REWRITE_ENV_TRAJECTORY_JSONL", None)
                else:
                    os.environ["REWRITE_ENV_TRAJECTORY_JSONL"] = original_path

            self.assertTrue(done)
            self.assertEqual(reward, 1.0)
            with open(env_log_path, "r", encoding="utf-8") as handle:
                rows = [json.loads(line) for line in handle if line.strip()]

        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["impression_id"], "imp_001")
        self.assertEqual(row["candidate_id"], "c1")
        self.assertEqual(row["policy_role"], "advisor")
        self.assertIn("rewriter_prompt_text", row)
        self.assertIsInstance(row["rewriter_prompt_text"], str)
        self.assertEqual(row["reward_y_orig"], 0)
        self.assertEqual(row["reward_y_rew"], 1)
        self.assertEqual(row["reward_delta"], 1.0)
        self.assertEqual(row["reward_base_reward"], 1.0)
        self.assertEqual(row["reward_final_reward"], 1.0)
        self.assertEqual(row["rewritten_title"], "Rewritten title 1")

    def test_original_baseline_fields_are_copied_from_extras(self):
        env = self.rewrite_env.RewriteEnv({}, extras=self.extras)
        env.action = "{}"
        env._build_student_prompt(env.action)
        env.final_response = json.dumps(
            {
                "rewritten_title": "Rewritten title 1",
                "rewritten_abstract": "Rewritten abstract 1",
            }
        )
        env._call_evaluator = lambda labeled_candidates: _make_evaluator_response(
            next(
                item["label"]
                for item in labeled_candidates
                if item["source"] == "advisor"
            )
        )

        reward, done, info = env._compute_step()

        self.assertTrue(done)
        self.assertEqual(reward, 1.0)
        self.assertEqual(info["trajectory_record"]["reward_y_rew"], 1)
        self.assertEqual(info["trajectory_record"]["reward_y_orig"], 0)
        self.assertEqual(
            info["trajectory_record"]["reward_original_evaluator_raw_output"], "B"
        )
        self.assertEqual(
            info["trajectory_record"]["reward_original_evaluator_chosen_label"], "B"
        )

    def test_get_metrics_returns_episode_win_rate_metrics(self):
        env = self.rewrite_env.RewriteEnv({}, extras=self.extras)
        env.reward_info = {
            "trajectory_record": {
                "reward_y_rew": 1,
                "reward_y_orig": 0,
                "reward_delta": 1.0,
                "reward_nli_o2r_score": 0.75,
                "reward_nli_r2o_score": 0.2,
                "reward_nli_score": 0.585,
                "reward_nli_o2r_contradiction": 0.05,
                "nli_applied": True,
                "reward_base_reward": 1.0,
                "reward_final_reward": 1.0,
                "reward_edit_distance_cost": 1.0 / 7.0,
                "reward_edit_distance_penalty": -0.2 / 7.0,
            }
        }

        metrics = env.get_metrics()

        self.assertEqual(
            metrics,
            {
                "original_win_rate": 0.0,
                "rewritten_win_rate": 1.0,
                "avg_reward_delta": 1.0,
                "avg_nli_o2r_score": 0.75,
                "avg_nli_r2o_score": 0.2,
                "avg_nli_score": 0.585,
                "avg_nli_contradiction_o2r": 0.05,
                "avg_base_reward": 1.0,
                "avg_final_reward": 1.0,
                "base_score": 1.0,
                "final_score": 1.0,
                "nli_pass_rate": 1.0,
                "nli_kill_rate": 0.0,
                "nli_sentence_min_score": 0.585,
                "avg_edit_distance_cost": 1.0 / 7.0,
                "avg_edit_distance_penalty": -0.2 / 7.0,
                "fallback_used_rate": 0.0,
                "improved_rate": 1.0,
                "no_change_rate": 0.0,
                "degraded_rate": 0.0,
            },
        )

    def test_aggregate_metrics_averages_episode_metrics(self):
        metrics = self.rewrite_env.RewriteEnv.aggregate_metrics(
            [
                {
                    "original_win_rate": 1.0,
                    "rewritten_win_rate": 0.0,
                    "avg_reward_delta": -1.0,
                    "avg_edit_distance_cost": 0.5,
                    "avg_edit_distance_penalty": -0.1,
                    "base_score": 1.0,
                    "final_score": 0.0,
                    "nli_pass_rate": 0.0,
                    "nli_kill_rate": 1.0,
                    "nli_sentence_min_score": 0.25,
                    "improved_rate": 0.0,
                    "no_change_rate": 0.0,
                    "degraded_rate": 1.0,
                },
                {
                    "original_win_rate": 0.0,
                    "rewritten_win_rate": 1.0,
                    "avg_reward_delta": 1.0,
                    "avg_edit_distance_cost": 0.25,
                    "avg_edit_distance_penalty": -0.05,
                    "base_score": 1.0,
                    "final_score": 1.0,
                    "nli_pass_rate": 1.0,
                    "nli_kill_rate": 0.0,
                    "nli_sentence_min_score": 0.75,
                    "improved_rate": 1.0,
                    "no_change_rate": 0.0,
                    "degraded_rate": 0.0,
                },
            ]
        )

        self.assertEqual(metrics["original_win_rate"], 0.5)
        self.assertEqual(metrics["rewritten_win_rate"], 0.5)
        self.assertEqual(metrics["avg_reward_delta"], 0.0)
        self.assertEqual(metrics["base_score"], 1.0)
        self.assertEqual(metrics["final_score"], 0.5)
        self.assertEqual(metrics["nli_pass_rate"], 0.5)
        self.assertEqual(metrics["nli_kill_rate"], 0.5)
        self.assertEqual(metrics["nli_sentence_min_score"], 0.5)
        self.assertEqual(metrics["avg_edit_distance_cost"], 0.375)
        self.assertAlmostEqual(metrics["avg_edit_distance_penalty"], -0.075)
        self.assertEqual(metrics["improved_rate"], 0.5)
        self.assertEqual(metrics["no_change_rate"], 0.0)
        self.assertEqual(metrics["degraded_rate"], 0.5)

    def test_local_trace_copies_record_to_generator_metadata_sink(self):
        sink = {"stale": True}
        extras = dict(self.extras)
        extras["_rewrite_metadata_sink"] = sink
        env = self.rewrite_env.RewriteEnv({}, extras=extras)
        trajectory_record = {"reward_final_reward": 1.0, "candidate_id": "c1"}

        with mock.patch.object(self.rewrite_env, "append_env_trajectory_row") as append:
            env._emit_local_trajectory_trace(trajectory_record)

        self.assertEqual(sink, {"trajectory_record": trajectory_record})
        append.assert_called_once()


if __name__ == "__main__":
    unittest.main()
