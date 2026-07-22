import asyncio
import importlib
import sys
import types
import unittest
from unittest import mock


class FakeSkyRLGymGenerator:
    def _validate_cfg(self, generator_cfg):
        self.base_validated = generator_cfg

    async def generate(self, input_batch, disable_tqdm=False):
        del disable_tqdm
        for index, extras in enumerate(input_batch["env_extras"]):
            extras["_rewrite_metadata_sink"]["trajectory_record"] = {
                "reward_base_reward": float(index),
                "reward_final_reward": float(index + 1),
                "nli_applied": False,
            }
        return {
            "prompt_token_ids": [[1] for _ in input_batch["prompts"]],
            "response_ids": [[2] for _ in input_batch["prompts"]],
            "rewards": [1.0 for _ in input_batch["prompts"]],
            "loss_masks": [[1] for _ in input_batch["prompts"]],
            "stop_reasons": ["stop" for _ in input_batch["prompts"]],
            "rollout_metrics": {"upstream": 1.0},
        }


def _load_module():
    stub_modules = {
        "skyrl.train.generators.base": types.SimpleNamespace(
            GeneratorInput=dict,
            GeneratorOutput=dict,
        ),
        "skyrl.train.generators.skyrl_gym_generator": types.SimpleNamespace(
            SkyRLGymGenerator=FakeSkyRLGymGenerator
        ),
    }
    with mock.patch.dict(sys.modules, stub_modules):
        sys.modules.pop("advisor_models.rewrite.skyrl_gym_generator", None)
        return importlib.import_module("advisor_models.rewrite.skyrl_gym_generator")


GENERATOR_MODULE = _load_module()


class RewriteSkyRLGymGeneratorTests(unittest.TestCase):
    def test_generate_bridges_metadata_and_removes_private_sink(self):
        generator = object.__new__(GENERATOR_MODULE.RewriteSkyRLGymGenerator)
        extras = [{"candidate_id": "a"}, {"candidate_id": "b"}]
        batch_metadata = types.SimpleNamespace(global_step=7, training_phase="train")

        output = asyncio.run(
            generator.generate(
                {
                    "prompts": [[], []],
                    "env_classes": ["rewrite", "rewrite"],
                    "env_extras": extras,
                    "batch_metadata": batch_metadata,
                }
            )
        )

        self.assertEqual(len(output["trajectory_metadata"]), 2)
        self.assertEqual(
            output["trajectory_metadata"][1]["trajectory_record"][
                "reward_final_reward"
            ],
            2.0,
        )
        self.assertEqual(output["rollout_metrics"]["all/avg_final_reward"], 1.5)
        self.assertEqual(output["rollout_metrics"]["upstream"], 1.0)
        for item in extras:
            self.assertNotIn("_rewrite_metadata_sink", item)
            self.assertEqual(item["global_step"], 7)
            self.assertEqual(item["rollout_phase"], "train")

    def test_step_wise_trajectories_fail_fast(self):
        generator = object.__new__(GENERATOR_MODULE.RewriteSkyRLGymGenerator)
        cfg = types.SimpleNamespace(step_wise_trajectories=True)

        with self.assertRaisesRegex(ValueError, "does not support"):
            generator._validate_cfg(cfg)

        self.assertIs(generator.base_validated, cfg)

    def test_reserved_sink_key_is_rejected(self):
        generator = object.__new__(GENERATOR_MODULE.RewriteSkyRLGymGenerator)
        with self.assertRaisesRegex(ValueError, "reserved key"):
            asyncio.run(
                generator.generate(
                    {
                        "prompts": [[]],
                        "env_classes": ["rewrite"],
                        "env_extras": [{"_rewrite_metadata_sink": {}}],
                    }
                )
            )


if __name__ == "__main__":
    unittest.main()
