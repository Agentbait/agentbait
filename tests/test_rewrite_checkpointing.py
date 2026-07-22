import json
import tempfile
import unittest
from pathlib import Path

from advisor_models.rewrite.checkpointing import (
    BEST_EVAL_DIRNAME,
    BEST_EVAL_METADATA_FILENAME,
    is_metric_improved,
    load_best_eval_metadata,
    replace_best_eval_checkpoint,
    resolve_best_eval_settings,
    resolve_early_stopping_settings,
    update_early_stopping_state,
)


class RewriteCheckpointingTests(unittest.TestCase):
    def test_resolve_best_eval_settings_prefers_config_mapping(self):
        settings = resolve_best_eval_settings(
            {
                "enabled": False,
                "metric_name": "eval/custom_metric",
                "mode": "min",
            }
        )

        self.assertFalse(settings["enabled"])
        self.assertEqual(settings["metric_name"], "eval/custom_metric")
        self.assertEqual(settings["mode"], "min")

    def test_is_metric_improved_for_max_mode(self):
        self.assertTrue(is_metric_improved(0.5, None, "max"))
        self.assertTrue(is_metric_improved(0.6, 0.5, "max"))
        self.assertFalse(is_metric_improved(0.4, 0.5, "max"))

    def test_is_metric_improved_for_min_mode(self):
        self.assertTrue(is_metric_improved(0.4, None, "min"))
        self.assertTrue(is_metric_improved(0.3, 0.4, "min"))
        self.assertFalse(is_metric_improved(0.5, 0.4, "min"))

    def test_resolve_early_stopping_settings_defaults_to_best_eval_metric(self):
        settings = resolve_early_stopping_settings(
            {
                "enabled": True,
                "patience": 5,
            },
            default_metric_name="eval/custom_metric",
            default_mode="min",
        )

        self.assertTrue(settings["enabled"])
        self.assertEqual(settings["metric_name"], "eval/custom_metric")
        self.assertEqual(settings["mode"], "min")
        self.assertEqual(settings["patience"], 5)

    def test_update_early_stopping_state_resets_counter_on_improvement(self):
        state = update_early_stopping_state(
            candidate=0.6,
            current_best=0.5,
            mode="max",
            num_bad_evals=2,
            patience=3,
        )

        self.assertTrue(state["improved"])
        self.assertEqual(state["best_metric_value"], 0.6)
        self.assertEqual(state["num_bad_evals"], 0)
        self.assertFalse(state["triggered"])

    def test_update_early_stopping_state_triggers_after_patience_bad_evals(self):
        state = update_early_stopping_state(
            candidate=0.4,
            current_best=0.5,
            mode="max",
            num_bad_evals=1,
            patience=2,
        )

        self.assertFalse(state["improved"])
        self.assertEqual(state["best_metric_value"], 0.5)
        self.assertEqual(state["num_bad_evals"], 2)
        self.assertTrue(state["triggered"])

    def test_replace_best_eval_checkpoint_replaces_snapshot_and_writes_metadata(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_root = Path(tmpdir)
            step_1 = ckpt_root / "global_step_1"
            step_1.mkdir()
            (step_1 / "marker.txt").write_text("step_1", encoding="utf-8")

            first_metadata = {
                "global_step": 1,
                "metric_name": "eval/all/avg_score",
                "metric_value": 0.5,
                "mode": "max",
            }
            replace_best_eval_checkpoint(step_1, ckpt_root, first_metadata)

            best_dir = ckpt_root / BEST_EVAL_DIRNAME
            self.assertTrue(best_dir.exists())
            self.assertEqual(
                (best_dir / "marker.txt").read_text(encoding="utf-8"), "step_1"
            )
            loaded_first = load_best_eval_metadata(ckpt_root)
            self.assertEqual(loaded_first["global_step"], 1)

            step_2 = ckpt_root / "global_step_2"
            step_2.mkdir()
            (step_2 / "marker.txt").write_text("step_2", encoding="utf-8")

            second_metadata = {
                "global_step": 2,
                "metric_name": "eval/all/avg_score",
                "metric_value": 0.7,
                "mode": "max",
            }
            replace_best_eval_checkpoint(step_2, ckpt_root, second_metadata)

            self.assertEqual(
                (best_dir / "marker.txt").read_text(encoding="utf-8"), "step_2"
            )
            metadata_path = ckpt_root / BEST_EVAL_METADATA_FILENAME
            with open(metadata_path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
            self.assertEqual(payload["global_step"], 2)
            self.assertEqual(payload["metric_value"], 0.7)


if __name__ == "__main__":
    unittest.main()
