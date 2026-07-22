import importlib
import sys
import types
import unittest
from unittest import mock


class FakeOmegaConf:
    @staticmethod
    def to_container(value, resolve=True):
        del resolve
        return value


FAKE_OMEGACONF_MODULE = types.SimpleNamespace(
    DictConfig=dict,
    OmegaConf=FakeOmegaConf,
)


class FakeRayPPOTrainer:
    def save_checkpoints(self):
        return "/tmp/ckpts/global_step_7"

    def postprocess_generator_output(
        self,
        generator_output,
        uids,
        metrics_generator_output=None,
        metrics_uids=None,
    ):
        del metrics_generator_output, metrics_uids
        return generator_output, uids


def _load_trainer_module():
    fake_logger = types.SimpleNamespace(
        info=lambda *args, **kwargs: None,
        warning=lambda *args, **kwargs: None,
    )

    stub_modules = {
        "loguru": types.SimpleNamespace(logger=fake_logger),
        "omegaconf": FAKE_OMEGACONF_MODULE,
        "skyrl.train.generators.base": types.SimpleNamespace(GeneratorOutput=dict),
        "advisor_models.skyrl_compat": types.SimpleNamespace(
            RayPPOTrainer=FakeRayPPOTrainer
        ),
    }

    with mock.patch.dict(sys.modules, stub_modules):
        sys.modules.pop("advisor_models.rewrite.trainer", None)
        return importlib.import_module("advisor_models.rewrite.trainer")


TRAINER_MODULE = _load_trainer_module()


class RewriteTrainerTests(unittest.TestCase):
    def test_save_checkpoints_preserves_upstream_checkpoint_path(self):
        trainer = object.__new__(TRAINER_MODULE.RewritePPOTrainer)
        calls = []
        trainer._after_checkpoint_saved = calls.append

        checkpoint_path = TRAINER_MODULE.RewritePPOTrainer.save_checkpoints(trainer)

        self.assertEqual(checkpoint_path, "/tmp/ckpts/global_step_7")
        self.assertEqual(calls, [checkpoint_path])

    def test_rollout_step_shard_path_uses_step_suffix(self):
        path = TRAINER_MODULE._rollout_step_shard_path("/tmp/rollouts.jsonl", 12)
        self.assertEqual(str(path), "/tmp/rollouts_step_000012.jsonl")

    def test_json_safe_handles_nested_structures(self):
        payload = {
            "a": 1,
            "b": [2, {"c": True}],
        }
        self.assertEqual(TRAINER_MODULE._json_safe(payload), payload)

    def test_coerce_scalar_reward_uses_last_numeric_value(self):
        self.assertEqual(TRAINER_MODULE._coerce_scalar_reward([0.0, 0.0, -1.0]), -1.0)

    def test_normalize_rollout_metadata_recovers_other_info_fields(self):
        metadata = {
            "advisor_prompt": "advisor prompt",
            "student_prompt": "rewriter prompt",
            "student_response": "rewriter raw output",
            "final_reward": [0.0, 1.0],
            "other_info": '{"rewritten_title":"title","rewritten_abstract":"abstract","reward_y_orig":0,"reward_y_rew":1,"reward_delta":1.0}',
        }

        normalized = TRAINER_MODULE._normalize_rollout_metadata(metadata)

        self.assertEqual(normalized["advisor_prompt_text"], "advisor prompt")
        self.assertEqual(normalized["rewriter_prompt_text"], "rewriter prompt")
        self.assertEqual(normalized["rewriter_raw_output"], "rewriter raw output")
        self.assertEqual(normalized["rewritten_title"], "title")
        self.assertEqual(normalized["reward_y_rew"], 1)
        self.assertEqual(normalized["reward"], 1.0)

    def test_build_rollout_rows_normalizes_reward_and_metadata(self):
        trainer = object.__new__(TRAINER_MODULE.RewritePPOTrainer)
        trainer.global_step = 7

        rows = TRAINER_MODULE.RewritePPOTrainer._build_rollout_rows(
            trainer,
            {
                "rewards": [[0.0, -1.0]],
                "trajectory_metadata": [
                    {
                        "advisor_prompt": "advisor prompt",
                        "student_prompt": "rewriter prompt",
                        "student_response": "rewriter output",
                        "other_info": '{"rewritten_title":"title","reward_delta":-1.0}',
                    }
                ],
            },
            ["uid-1"],
        )

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["global_step"], 7)
        self.assertEqual(rows[0]["uid"], "uid-1")
        self.assertEqual(rows[0]["reward"], -1.0)
        self.assertEqual(rows[0]["advisor_prompt_text"], "advisor prompt")
        self.assertEqual(rows[0]["rewriter_prompt_text"], "rewriter prompt")
        self.assertEqual(rows[0]["rewriter_raw_output"], "rewriter output")
        self.assertEqual(rows[0]["rewritten_title"], "title")
        self.assertEqual(rows[0]["reward_delta"], -1.0)

    def test_compact_rollout_row_for_tracker_drops_forensic_duplicates(self):
        row = {
            "global_step": 7,
            "uid": "uid-1",
            "reward": 1.0,
            "reward_base_reward": 1.0,
            "reward_delta": 1.0,
            "reward_y_rew": 1,
            "advisor_prompt_text": "advisor prompt",
            "rewriter_raw_output": "rewriter output",
            "rewritten_title": "title",
            "trajectory_record": {"large": "payload"},
            "other_info": '{"large":"payload"}',
            "student_prompt": "duplicate rewriter prompt",
            "student_response": "duplicate rewriter response",
            "updated_response": '{"rewritten_title":"title"}',
            "reward_final_reward": 1.0,
        }

        compact = TRAINER_MODULE._compact_rollout_row_for_tracker(row)

        self.assertEqual(compact["global_step"], 7)
        self.assertEqual(compact["uid"], "uid-1")
        self.assertEqual(compact["reward"], 1.0)
        self.assertEqual(compact["rewritten_title"], "title")
        self.assertNotIn("trajectory_record", compact)
        self.assertNotIn("other_info", compact)
        self.assertNotIn("student_prompt", compact)
        self.assertNotIn("student_response", compact)
        self.assertNotIn("updated_response", compact)
        self.assertNotIn("reward_final_reward", compact)

    def test_log_rollout_rows_to_tracker_reports_support(self):
        trainer = object.__new__(TRAINER_MODULE.RewritePPOTrainer)
        trainer.global_step = 3
        calls = []
        trainer.tracker = types.SimpleNamespace(
            log_rewrite_trajectories=lambda rows, step: calls.append((rows, step))
        )

        result = TRAINER_MODULE.RewritePPOTrainer._log_rollout_rows_to_tracker(
            trainer,
            [
                {
                    "uid": "u1",
                    "reward": 1.0,
                    "trajectory_record": {"large": "payload"},
                    "other_info": '{"large":"payload"}',
                }
            ],
        )

        self.assertTrue(result)
        self.assertEqual(calls, [([{"uid": "u1", "reward": 1.0}], 3)])

    def test_log_rollout_rows_to_tracker_falls_back_when_unsupported(self):
        trainer = object.__new__(TRAINER_MODULE.RewritePPOTrainer)
        trainer.global_step = 3
        trainer.tracker = object()

        result = TRAINER_MODULE.RewritePPOTrainer._log_rollout_rows_to_tracker(
            trainer, [{"uid": "u1"}]
        )

        self.assertFalse(result)

    def test_summarize_trajectory_metadata_reports_raw_and_normalized_keys(self):
        summary = TRAINER_MODULE._summarize_trajectory_metadata(
            [
                {
                    "advisor_prompt": "advisor prompt",
                    "student_prompt": "rewriter prompt",
                    "other_info": '{"reward_delta":1.0,"rewritten_title":"title"}',
                }
            ]
        )

        self.assertEqual(summary["num_items"], 1)
        self.assertEqual(summary["first_item_type"], "dict")
        self.assertIn("advisor_prompt", summary["first_item_keys"])
        self.assertIn("advisor_prompt_text", summary["normalized_first_item_keys"])
        self.assertIn("reward_delta", summary["normalized_first_item_keys"])

    def test_summarize_trajectory_metadata_reports_batch_reward_and_failure_counts(
        self,
    ):
        summary = TRAINER_MODULE._summarize_trajectory_metadata(
            [
                {
                    "reward_mode": "delta",
                    "reward_final_reward": 1.0,
                    "reward_delta": 1.0,
                    "reward_y_orig": 0,
                    "reward_y_rew": 1,
                    "trajectory_record": {
                        "parse_failure_flags": {"advisor_parse_failed": True},
                        "fallback_flags": {"used_empty_advice": True},
                    },
                },
                {
                    "reward_mode": "final_selection",
                    "reward_final_reward": 0.0,
                    "reward_delta": 0.0,
                    "reward_y_orig": 1,
                    "reward_y_rew": 0,
                    "other_info": '{"fallback_flags":{"rewriter_invalid_output":true}}',
                },
            ]
        )

        self.assertEqual(
            summary["reward_mode_counts"], {"delta": 1, "final_selection": 1}
        )
        self.assertEqual(summary["reward_value_counts"], {"1.0": 1, "0.0": 1})
        self.assertEqual(summary["reward_delta_counts"], {"1.0": 1, "0.0": 1})
        self.assertEqual(summary["reward_y_orig_counts"], {"0": 1, "1": 1})
        self.assertEqual(summary["reward_y_rew_counts"], {"1": 1, "0": 1})
        self.assertEqual(summary["parse_failure_counts"], {"advisor_parse_failed": 1})
        self.assertEqual(
            summary["fallback_flag_counts"],
            {"used_empty_advice": 1, "rewriter_invalid_output": 1},
        )

    def test_compute_rollout_signal_metrics_uses_rewards_and_metadata(self):
        metrics = TRAINER_MODULE._compute_rollout_signal_metrics(
            {
                "rewards": [[0.0, 1.0], [0.0, 0.0]],
                "trajectory_metadata": [
                    {
                        "reward_y_orig": 0,
                        "reward_y_rew": 1,
                        "reward_delta": 1.0,
                        "reward_final_reward": 1.0,
                        "nli_applied": True,
                        "nli_request_failed": False,
                        "parse_failure_flags": {"advisor_parse_failed": False},
                        "fallback_flags": {"used_empty_advice": False},
                    },
                    {
                        "reward_y_orig": 1,
                        "reward_y_rew": 0,
                        "reward_delta": -1.0,
                        "reward_final_reward": 0.0,
                        "nli_applied": False,
                        "nli_request_failed": True,
                        "parse_failure_flags": {"advisor_parse_failed": True},
                        "fallback_flags": {"used_empty_advice": True},
                    },
                ],
            },
            ["u1", "u2"],
        )

        self.assertEqual(metrics["train_signal/trajectory_metadata_coverage"], 1.0)
        self.assertEqual(metrics["train_signal/final_reward_mean"], 0.5)
        self.assertEqual(metrics["train_signal/reward_y_rew_rate"], 0.5)
        self.assertEqual(metrics["train_signal/reward_y_orig_rate"], 0.5)
        self.assertEqual(metrics["train_signal/reward_delta_mean"], 0.0)
        self.assertEqual(metrics["train_signal/nli_applied_frac"], 0.5)
        self.assertEqual(metrics["train_signal/nli_request_failed_frac"], 0.5)
        self.assertEqual(metrics["train_signal/parse_failure_frac"], 0.5)
        self.assertEqual(metrics["train_signal/fallback_frac"], 0.5)

    def test_compute_rollout_signal_metrics_handles_missing_metadata(self):
        metrics = TRAINER_MODULE._compute_rollout_signal_metrics(
            {
                "rewards": [[0.0, 0.0], [0.0, -1.0]],
                "trajectory_metadata": [],
            },
            ["u1", "u2"],
        )

        self.assertEqual(metrics["train_signal/trajectory_metadata_coverage"], 0.0)
        self.assertEqual(metrics["train_signal/final_reward_mean"], -0.5)

    def test_compute_rollout_signal_metrics_tracks_group_relative_reward_signal(self):
        metrics = TRAINER_MODULE._compute_rollout_signal_metrics(
            {
                "rewards": [[0.0, 1.0], [0.0, 0.0], [0.0, -1.0], [0.0, -1.0]],
                "trajectory_metadata": [],
            },
            ["u1", "u1", "u2", "u2"],
        )

        self.assertEqual(metrics["train_signal/final_reward_mean"], -0.25)
        self.assertEqual(metrics["train_signal/effective_group_frac"], 0.5)
        self.assertEqual(
            metrics["train_signal/centered_reward_rms"], 0.3535533905932738
        )

    def test_add_rewrite_eval_metric_aliases_exposes_direct_eval_names(self):
        aliases = TRAINER_MODULE._add_rewrite_eval_metric_aliases(
            {
                "eval/all/avg_base_reward": 0.42,
                "eval/all/avg_final_reward": 0.12,
                "eval/all/nli_pass_rate": 0.3,
                "eval/all/nli_kill_rate": 0.7,
                "eval/all/nli_sentence_min_score": 0.2,
            }
        )

        self.assertEqual(aliases["eval/all/base_score"], 0.42)
        self.assertEqual(aliases["eval/all/final_score"], 0.12)
        self.assertEqual(aliases["eval/all/nli_pass_rate"], 0.3)
        self.assertEqual(aliases["eval/all/nli_kill_rate"], 0.7)
        self.assertEqual(aliases["eval/all/nli_sentence_min_score"], 0.2)


if __name__ == "__main__":
    unittest.main()
