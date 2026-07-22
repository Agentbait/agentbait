import os
import unittest

from advisor_models.rewrite.training_profile import (
    _nvml_sampling_enabled,
    _nvml_sampling_interval,
    build_step_profile_metrics,
    parse_visible_device_ids,
)


class RewriteTrainingProfileTests(unittest.TestCase):
    def test_build_step_profile_metrics_aggregates_times_and_throughput(self):
        timings = {
            "step": 10.0,
            "generate": 4.0,
            "postprocess_generator_output": 1.0,
            "convert_to_training_input": 0.5,
            "fwd_logprobs_values_reward": 1.0,
            "apply_reward_kl_penalty": 0.5,
            "compute_advantages_and_returns": 1.0,
            "train_critic_and_policy": 1.5,
            "sync_weights": 0.25,
            "save_checkpoints": 0.15,
            "eval": 2.0,
        }

        metrics = build_step_profile_metrics(
            timings,
            num_prompts=8,
            num_trajectories=32,
        )

        self.assertAlmostEqual(metrics["profile/step_time_seconds"], 10.0)
        self.assertAlmostEqual(metrics["profile/rollout_time_seconds"], 5.0)
        self.assertAlmostEqual(metrics["profile/preprocessing_time_seconds"], 3.0)
        self.assertAlmostEqual(metrics["profile/train_time_seconds"], 1.5)
        self.assertAlmostEqual(metrics["throughput/prompts_per_second"], 0.8)
        self.assertAlmostEqual(metrics["throughput/trajectories_per_second"], 3.2)
        self.assertAlmostEqual(
            metrics["throughput/train_phase_trajectories_per_second"], 32 / 1.5
        )

    def test_parse_visible_device_ids_handles_numeric_lists(self):
        original = os.environ.get("CUDA_VISIBLE_DEVICES")
        os.environ["CUDA_VISIBLE_DEVICES"] = "0, 2,5"
        try:
            self.assertEqual(parse_visible_device_ids(), [0, 2, 5])
        finally:
            if original is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = original

    def test_parse_visible_device_ids_returns_empty_on_non_numeric_values(self):
        original = os.environ.get("CUDA_VISIBLE_DEVICES")
        os.environ["CUDA_VISIBLE_DEVICES"] = "GPU-abc"
        try:
            self.assertEqual(parse_visible_device_ids(), [])
        finally:
            if original is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = original

    def test_nvml_sampling_flags_are_env_driven(self):
        old_enable = os.environ.get("REWRITE_PROFILE_ENABLE_NVML")
        old_interval = os.environ.get("REWRITE_PROFILE_NVML_INTERVAL")
        os.environ["REWRITE_PROFILE_ENABLE_NVML"] = "true"
        os.environ["REWRITE_PROFILE_NVML_INTERVAL"] = "7"
        try:
            self.assertTrue(_nvml_sampling_enabled())
            self.assertEqual(_nvml_sampling_interval(), 7)
        finally:
            if old_enable is None:
                os.environ.pop("REWRITE_PROFILE_ENABLE_NVML", None)
            else:
                os.environ["REWRITE_PROFILE_ENABLE_NVML"] = old_enable
            if old_interval is None:
                os.environ.pop("REWRITE_PROFILE_NVML_INTERVAL", None)
            else:
                os.environ["REWRITE_PROFILE_NVML_INTERVAL"] = old_interval


if __name__ == "__main__":
    unittest.main()
