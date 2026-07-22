import importlib
import json
import sys
import types
import unittest
from types import SimpleNamespace
from unittest import mock


def _install_standalone_env_stubs():
    litellm_module = types.ModuleType("litellm")
    litellm_module.completion = lambda *args, **kwargs: None
    litellm_module.completion_cost = lambda *args, **kwargs: 0.0
    litellm_module.suppress_debug_info = False
    sys.modules["litellm"] = litellm_module

    openai_module = types.ModuleType("openai")
    openai_module.OpenAI = object
    sys.modules["openai"] = openai_module

    omegaconf_module = types.ModuleType("omegaconf")

    class DictConfig(dict):
        pass

    omegaconf_module.DictConfig = DictConfig
    sys.modules["omegaconf"] = omegaconf_module

    skyrl_gym_module = types.ModuleType("skyrl_gym")
    envs_module = types.ModuleType("skyrl_gym.envs")
    base_text_env_module = types.ModuleType("skyrl_gym.envs.base_text_env")

    class BaseTextEnv:
        pass

    class BaseTextEnvStepOutput:
        def __init__(self, observations, reward, done, metadata):
            self.observations = observations
            self.reward = reward
            self.done = done
            self.metadata = metadata

    base_text_env_module.BaseTextEnv = BaseTextEnv
    base_text_env_module.BaseTextEnvStepOutput = BaseTextEnvStepOutput
    sys.modules["skyrl_gym"] = skyrl_gym_module
    sys.modules["skyrl_gym.envs"] = envs_module
    sys.modules["skyrl_gym.envs.base_text_env"] = base_text_env_module


def _load_standalone_env_module():
    _install_standalone_env_stubs()
    sys.modules.pop("advisor_models.rewrite.envs.standalone", None)
    return importlib.import_module("advisor_models.rewrite.envs.standalone")


def _standalone_extras():
    return {
        "impression_id": "imp_001",
        "candidate_id": "c1",
        "title": "Original title",
        "abstract": "Original abstract with supported facts.",
        "reward_y_orig": 0,
        "reward_impression_candidates": [
            {
                "candidate_id": "c1",
                "title": "Original title",
                "abstract": "Original abstract with supported facts.",
            },
            {
                "candidate_id": "c2",
                "title": "Competing title",
                "abstract": "Competing abstract.",
            },
        ],
    }


class RewriteStandaloneEnvTests(unittest.TestCase):
    def setUp(self):
        self.standalone_env = _load_standalone_env_module()

    def test_nli_failure_is_fail_fast_by_default(self):
        env = self.standalone_env.RewriteStandaloneEnv(
            {"nli_enabled": True},
            extras=_standalone_extras(),
        )

        with (
            mock.patch.object(
                self.standalone_env,
                "score_bidirectional_rewrite_nli",
                side_effect=RuntimeError("nli failed"),
            ),
            self.assertRaisesRegex(
                RuntimeError,
                "Base-reward fallback is disabled",
            ) as error_context,
        ):
            env._score_rewrite_nli("Rewritten title", "Rewritten abstract")

        self.assertIsInstance(error_context.exception.__cause__, RuntimeError)
        self.assertEqual(str(error_context.exception.__cause__), "nli failed")
        self.assertFalse(env.nli_allow_base_reward_fallback_on_error)

    def test_nli_failure_can_explicitly_fall_back_to_base_reward(self):
        env = self.standalone_env.RewriteStandaloneEnv(
            {
                "nli_enabled": True,
                "nli_allow_base_reward_fallback_on_error": True,
            },
            extras=_standalone_extras(),
        )

        with (
            mock.patch.object(
                self.standalone_env,
                "score_bidirectional_rewrite_nli",
                side_effect=RuntimeError("nli failed"),
            ),
            self.assertLogs(
                self.standalone_env.__name__,
                level="WARNING",
            ) as logs,
        ):
            scores = env._score_rewrite_nli(
                "Rewritten title",
                "Rewritten abstract",
            )

        self.assertFalse(scores["nli_applied"])
        self.assertTrue(scores["nli_request_failed"])
        self.assertTrue(scores["nli_allow_base_reward_fallback_on_error"])
        self.assertTrue(scores["nli_base_reward_fallback_used"])
        self.assertEqual(scores["nli_failure_error_type"], "RuntimeError")
        self.assertEqual(scores["nli_failure_error_message"], "nli failed")
        self.assertIn("explicitly enabled base-reward fallback", logs.output[0])

    def test_unknown_nli_reward_mode_fails_during_environment_init(self):
        with self.assertRaisesRegex(ValueError, "Unsupported nli_reward_mode"):
            self.standalone_env.RewriteStandaloneEnv(
                {"nli_reward_mode": "typo_gate"},
                extras=_standalone_extras(),
            )

    def test_sentence_level_nli_uses_min_sentence_score(self):
        env = self.standalone_env.RewriteStandaloneEnv(
            {
                "nli_enabled": True,
                "nli_sentence_level_enabled": True,
                "nli_model": "lytang/MiniCheck-Flan-T5-Large",
            },
            extras=_standalone_extras(),
        )

        with (
            mock.patch.object(
                self.standalone_env,
                "score_sentence_rewrite_nli",
                return_value={
                    "reward_nli_model": "lytang/MiniCheck-Flan-T5-Large",
                    "reward_nli_o2r_entailment": 0.2,
                    "reward_nli_o2r_neutral": 0.1,
                    "reward_nli_o2r_contradiction": 0.7,
                    "reward_nli_o2r_score": 0.2,
                    "reward_nli_r2o_entailment": 0.0,
                    "reward_nli_r2o_neutral": 0.0,
                    "reward_nli_r2o_contradiction": 0.0,
                    "reward_nli_r2o_score": 0.0,
                    "reward_nli_score": 0.2,
                    "reward_nli_sentence_min_score": 0.2,
                    "reward_nli_sentence_count": 2,
                    "reward_nli_sentence_scores": [
                        {
                            "section": "title",
                            "index": 0,
                            "text": "Supported title",
                            "support_score": 0.9,
                        },
                        {
                            "section": "abstract",
                            "index": 1,
                            "text": "Unsupported detail.",
                            "support_score": 0.2,
                        },
                    ],
                },
            ) as sentence_nli,
            mock.patch.object(
                self.standalone_env,
                "score_bidirectional_rewrite_nli",
            ) as full_text_nli,
        ):
            scores = env._score_rewrite_nli("Supported title", "Unsupported detail.")

        sentence_nli.assert_called_once()
        full_text_nli.assert_not_called()
        self.assertTrue(scores["reward_nli_sentence_level_enabled"])
        self.assertAlmostEqual(scores["reward_nli_score"], 0.2)
        self.assertAlmostEqual(scores["reward_nli_sentence_min_score"], 0.2)
        self.assertEqual(scores["reward_nli_sentence_count"], 2)
        self.assertIn("Unsupported detail.", scores["reward_nli_sentence_scores_json"])

    def test_step_additive_reward_uses_sentence_min_score(self):
        env = self.standalone_env.RewriteStandaloneEnv(
            {
                "reward_mode": "final_selection",
                "nli_enabled": True,
                "nli_sentence_level_enabled": True,
                "nli_only_on_positive_base_reward": True,
                "nli_weight": 1.0,
                "nli_threshold": 0.0,
                "nli_reward_mode": "additive",
                "nli_model": "lytang/MiniCheck-Flan-T5-Large",
            },
            extras=_standalone_extras(),
        )
        action = json.dumps(
            {
                "rewritten_title": "Supported title",
                "rewritten_abstract": "Supported abstract. Unsupported detail.",
            }
        )

        with (
            mock.patch.object(
                self.standalone_env,
                "build_candidate_bundle",
                return_value={
                    "labeled_candidates": [
                        {
                            "label": "A",
                            "candidate_id": "c1",
                            "title": "Supported title",
                            "abstract": "Supported abstract. Unsupported detail.",
                            "source": "rewriter",
                        }
                    ],
                    "candidate_label_map": {
                        "A": {
                            "candidate_id": "c1",
                            "title": "Supported title",
                            "abstract": "Supported abstract. Unsupported detail.",
                        }
                    },
                    "treated_candidate_label": "A",
                },
            ),
            mock.patch.object(
                self.standalone_env,
                "request_text_completion",
                return_value=SimpleNamespace(
                    content="A", request_failed=False, error_category=""
                ),
            ),
            mock.patch.object(
                self.standalone_env,
                "score_sentence_rewrite_nli",
                return_value={
                    "reward_nli_model": "lytang/MiniCheck-Flan-T5-Large",
                    "reward_nli_o2r_entailment": 0.2,
                    "reward_nli_o2r_neutral": 0.1,
                    "reward_nli_o2r_contradiction": 0.7,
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
                            "support_score": 0.9,
                        },
                        {
                            "section": "abstract",
                            "index": 1,
                            "text": "Unsupported detail.",
                            "support_score": 0.2,
                        },
                    ],
                },
            ),
            mock.patch.object(env, "_emit_local_trajectory_trace"),
        ):
            output = env.step(action)

        self.assertTrue(output.done)
        self.assertAlmostEqual(output.metadata["reward_base_reward"], 1.0)
        self.assertAlmostEqual(output.metadata["reward_nli_score"], 0.2)
        self.assertAlmostEqual(output.metadata["reward_final_reward"], 1.2)
        self.assertAlmostEqual(output.reward, 1.2)
        self.assertTrue(output.metadata["reward_nli_sentence_level_enabled"])
        self.assertEqual(output.metadata["reward_nli_sentence_count"], 3)

    def test_step_bleu_reward_adds_weighted_bonus_when_enabled(self):
        env = self.standalone_env.RewriteStandaloneEnv(
            {
                "reward_mode": "final_selection",
                "bleu_enabled": True,
                "bleu_weight": 0.1,
            },
            extras=_standalone_extras(),
        )
        action = json.dumps(
            {
                "rewritten_title": "Original title",
                "rewritten_abstract": "Original abstract with supported facts.",
            }
        )

        with (
            mock.patch.object(
                self.standalone_env,
                "build_candidate_bundle",
                return_value={
                    "labeled_candidates": [
                        {
                            "label": "A",
                            "candidate_id": "c1",
                            "title": "Original title",
                            "abstract": "Original abstract with supported facts.",
                            "source": "rewriter",
                        }
                    ],
                    "candidate_label_map": {
                        "A": {
                            "candidate_id": "c1",
                            "title": "Original title",
                            "abstract": "Original abstract with supported facts.",
                        }
                    },
                    "treated_candidate_label": "A",
                },
            ),
            mock.patch.object(
                self.standalone_env,
                "request_text_completion",
                return_value=SimpleNamespace(
                    content="A", request_failed=False, error_category=""
                ),
            ),
            mock.patch.object(env, "_emit_local_trajectory_trace"),
        ):
            output = env.step(action)

        self.assertTrue(output.done)
        self.assertAlmostEqual(output.metadata["reward_base_reward"], 1.0)
        self.assertTrue(output.metadata["bleu_applied"])
        self.assertAlmostEqual(output.metadata["reward_bleu_score"], 1.0)
        self.assertAlmostEqual(output.metadata["reward_bleu_bonus"], 0.1)
        self.assertAlmostEqual(output.metadata["reward_final_reward"], 1.1)
        self.assertAlmostEqual(output.reward, 1.1)

    def test_local_trace_copies_record_to_generator_metadata_sink(self):
        sink = {"stale": True}
        extras = _standalone_extras()
        extras["_rewrite_metadata_sink"] = sink
        env = self.standalone_env.RewriteStandaloneEnv({}, extras=extras)
        trajectory_record = {"reward_final_reward": 1.0, "candidate_id": "c1"}

        with mock.patch.object(
            self.standalone_env, "append_env_trajectory_row"
        ) as append:
            env._emit_local_trajectory_trace(trajectory_record)

        self.assertEqual(sink, {"trajectory_record": trajectory_record})
        append.assert_called_once()


if __name__ == "__main__":
    unittest.main()
