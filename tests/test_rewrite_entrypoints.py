import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class RewriteEntrypointTests(unittest.TestCase):
    def test_runner_preflights_hf_model_cache_before_ray_launch(self):
        content = (ROOT / "advisor_models" / "rewrite" / "runner.py").read_text()
        self.assertIn("REWRITE_PREFLIGHT_POLICY_MODEL_CACHE", content)
        self.assertIn("def _prefight_policy_model_caches(", content)
        self.assertIn("_prefight_policy_model_caches(cfg)", content)
        self.assertIn("AutoModelForCausalLM.from_pretrained(model_path)", content)

    def test_main_rewrite_uses_shared_runner(self):
        content = (
            ROOT / "advisor_models" / "rewrite" / "entrypoints" / "main_rewrite.py"
        ).read_text()
        self.assertIn(
            "from advisor_models.rewrite.runner import RewriteRunSpec, launch_rewrite_training",
            content,
        )
        self.assertIn('policy_role="advisor"', content)
        self.assertIn('env_id="rewrite"', content)
        self.assertIn(
            'env_entrypoint="advisor_models.rewrite.envs.advisor:RewriteEnv"', content
        )
        self.assertIn("RewriteSkyRLTrainConfig.from_cli_overrides(", content)
        self.assertIn("launch_rewrite_training(cfg, RUN_SPEC)", content)
        self.assertNotIn("hydra", content)

    def test_main_standalone_uses_shared_runner(self):
        content = (
            ROOT / "advisor_models" / "rewrite" / "entrypoints" / "main_standalone.py"
        ).read_text()
        self.assertIn(
            "from advisor_models.rewrite.runner import RewriteRunSpec, launch_rewrite_training",
            content,
        )
        self.assertIn('policy_role="rewriter"', content)
        self.assertIn('rewriter_mode="standalone"', content)
        self.assertIn('env_id="rewrite_standalone"', content)
        self.assertIn(
            'env_entrypoint="advisor_models.rewrite.envs.standalone:RewriteStandaloneEnv"',
            content,
        )
        self.assertIn("RewriteSkyRLTrainConfig.from_cli_overrides(", content)
        self.assertIn("launch_rewrite_training(cfg, RUN_SPEC)", content)
        self.assertNotIn("hydra", content)

    def test_skyrl_compat_requires_unified_layout(self):
        content = (ROOT / "advisor_models" / "skyrl_compat.py").read_text()
        self.assertIn(
            "from skyrl.train.entrypoints.main_base import BasePPOExp",
            content,
        )
        self.assertIn("from skyrl.train.trainer import RayPPOTrainer", content)
        self.assertNotIn("config.legacy", content)
        self.assertNotIn("normalize_cfg", content)
        self.assertNotIn("patch_skyrl_config_helpers", content)
        self.assertNotIn("except ImportError", content)
        self.assertNotIn("from skyrl_train", content)
        self.assertNotIn("USING_UPSTREAM_SKYRL", content)

    def test_skyrl_launch_surfaces_do_not_fall_back_to_standalone_package(self):
        paths = [
            ROOT / "advisor_models" / "rewrite" / "runner.py",
            ROOT / "scripts" / "_skyrl_env.sh",
            ROOT / "scripts" / "check_skyrl_runtime.sh",
            ROOT / "scripts" / "export_ckpt_to_hf.py",
            ROOT / "docs" / "setup_skyrl.md",
        ]
        for path in paths:
            with self.subTest(path=path):
                content = path.read_text()
                self.assertNotIn("from skyrl_train", content)
                self.assertNotIn("skyrl-train/", content)
                self.assertNotIn("legacy_skyrl_train", content)

    def test_skyrl_derived_files_have_pinned_attribution(self):
        pinned_commit = "4033b9703b06c58067f2ea1d3d2b0ca73c4d227d"
        for relative_path in (
            "advisor_models/rewrite/trainer.py",
            "advisor_models/rewrite/skyrl_gym_generator.py",
            "NOTICE",
        ):
            with self.subTest(path=relative_path):
                content = (ROOT / relative_path).read_text()
                self.assertIn("NovaSky-AI/SkyRL", content)
                self.assertIn(pinned_commit, content)
                self.assertIn("Apache-2.0", content)


if __name__ == "__main__":
    unittest.main()
