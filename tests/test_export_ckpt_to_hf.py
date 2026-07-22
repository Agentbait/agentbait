import importlib.util
import json
import os
import pickle
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

MODULE_PATH = (
    Path(__file__).resolve().parent.parent / "scripts" / "export_ckpt_to_hf.py"
)


class FakeDictConfig(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name, value):
        self[name] = _wrap_config_value(value)


def _wrap_config_value(value):
    if isinstance(value, FakeDictConfig):
        return value
    if isinstance(value, dict):
        return FakeDictConfig(
            {key: _wrap_config_value(child) for key, child in value.items()}
        )
    if isinstance(value, list):
        return [_wrap_config_value(child) for child in value]
    return value


def _unwrap_config_value(value):
    if isinstance(value, FakeDictConfig):
        return {key: _unwrap_config_value(child) for key, child in value.items()}
    if isinstance(value, list):
        return [_unwrap_config_value(child) for child in value]
    return value


class FakeOmegaConf:
    @staticmethod
    def create(value):
        return _wrap_config_value(value)

    @staticmethod
    def to_container(value, resolve=False):
        del resolve
        return _unwrap_config_value(value)

    @staticmethod
    def to_yaml(value, resolve=True):
        del resolve
        return json.dumps(
            _unwrap_config_value(value), ensure_ascii=True, indent=2, sort_keys=True
        )

    @staticmethod
    def select(cfg, path):
        current = cfg
        for part in path.split("."):
            if isinstance(current, FakeDictConfig) and part in current:
                current = current[part]
            elif isinstance(current, dict) and part in current:
                current = current[part]
            else:
                return None
        return current


FAKE_OMEGACONF_MODULE = types.SimpleNamespace(
    DictConfig=FakeDictConfig, OmegaConf=FakeOmegaConf
)
with mock.patch.dict(sys.modules, {"omegaconf": FAKE_OMEGACONF_MODULE}):
    SPEC = importlib.util.spec_from_file_location("export_ckpt_to_hf", MODULE_PATH)
    EXPORT_MODULE = importlib.util.module_from_spec(SPEC)
    assert SPEC.loader is not None
    SPEC.loader.exec_module(EXPORT_MODULE)


def _make_cfg():
    return FakeOmegaConf.create(
        {
            "trainer": {
                "strategy": "fsdp",
                "disable_fast_tokenizer": False,
                "resume_mode": "latest",
                "logger": "wandb",
                "ckpt_path": "/tmp/ckpts",
                "export_path": "/tmp/exports",
                "policy": {
                    "model": {
                        "path": "Qwen/Qwen3.5-4B",
                        "lora": {
                            "rank": 0,
                            "target_modules": "all-linear",
                        },
                    },
                    "sequence_parallel_size": 1,
                    "record_memory": False,
                    "optimizer_config": {
                        "lr": 1e-6,
                        "adam_betas": [0.9, 0.999],
                        "weight_decay": 0.01,
                        "max_grad_norm": 1.0,
                        "offload_after_step": True,
                        "num_warmup_steps": 0,
                        "scheduler": "constant_with_warmup",
                    },
                    "fsdp_config": {
                        "cpu_offload": False,
                        "reshard_after_forward": True,
                        "fsdp_size": -1,
                    },
                },
                "critic": {
                    "model": {"path": "critic-model"},
                },
                "reward": {
                    "model": {"path": None},
                },
                "placement": {
                    "colocate_all": True,
                    "colocate_policy_ref": True,
                    "colocate_critic_reward": True,
                    "policy_num_nodes": 2,
                    "policy_num_gpus_per_node": 2,
                },
            },
            "generator": {
                "n_samples_per_prompt": 2,
                "weight_sync_backend": "nccl",
            },
        }
    )


class ExportCkptToHfTests(unittest.TestCase):
    def test_direct_cli_requires_verified_pinned_runtime(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(
                RuntimeError, "bash scripts/export_ckpt_to_hf.sh"
            ):
                EXPORT_MODULE.main([])

    def _fake_torch_module(self):
        module = types.SimpleNamespace()

        def save(obj, path):
            with open(path, "wb") as handle:
                pickle.dump(obj, handle)

        def load(path, map_location=None, weights_only=False):
            del map_location, weights_only
            with open(path, "rb") as handle:
                return pickle.load(handle)

        module.save = save
        module.load = load
        return module

    def test_parse_args_defaults_to_saving_tokenizer(self):
        args = EXPORT_MODULE.parse_args(
            [
                "--checkpoint-dir",
                "/tmp/ckpt/global_step_10",
                "--export-root",
                "/tmp/export",
            ]
        )

        self.assertTrue(args.save_tokenizer)
        self.assertEqual(args.export_mode, "both")

    def test_parse_args_supports_no_save_tokenizer(self):
        args = EXPORT_MODULE.parse_args(
            [
                "--checkpoint-dir",
                "/tmp/ckpt/global_step_10",
                "--export-root",
                "/tmp/export",
                "--no-save-tokenizer",
            ]
        )

        self.assertFalse(args.save_tokenizer)

    def test_parse_args_allows_adapter_export_mode(self):
        args = EXPORT_MODULE.parse_args(
            [
                "--checkpoint-dir",
                "/tmp/ckpt/global_step_10",
                "--export-root",
                "/tmp/export",
                "--export-mode",
                "adapter",
            ]
        )

        self.assertEqual(args.export_mode, "adapter")

    def test_load_trainer_state_reads_config_and_step(self):
        cfg = _make_cfg()
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_dir = Path(tmpdir) / "global_step_12"
            checkpoint_dir.mkdir()
            with mock.patch.dict("sys.modules", {"torch": self._fake_torch_module()}):
                import torch

                torch.save(
                    {"global_step": 12, "config": cfg},
                    checkpoint_dir / "trainer_state.pt",
                )

                loaded_cfg, global_step = EXPORT_MODULE.load_trainer_state(
                    checkpoint_dir
                )

        self.assertEqual(global_step, 12)
        self.assertEqual(
            FakeOmegaConf.select(loaded_cfg, "trainer.policy.model.path"),
            "Qwen/Qwen3.5-4B",
        )

    def test_resolve_model_path_prefers_override(self):
        cfg = _make_cfg()

        model_path = EXPORT_MODULE.resolve_model_path(cfg, "/tmp/override-model")

        self.assertEqual(model_path, "/tmp/override-model")

    def test_discover_policy_world_size_from_shards(self):
        cfg = _make_cfg()
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_dir = Path(tmpdir) / "global_step_9"
            policy_dir = checkpoint_dir / "policy"
            policy_dir.mkdir(parents=True)
            for rank in range(4):
                (policy_dir / f"model_world_size_4_rank_{rank}.pt").touch()

            world_size = EXPORT_MODULE.discover_policy_world_size(checkpoint_dir, cfg)

        self.assertEqual(world_size, 4)

    def test_discover_policy_world_size_rejects_missing_rank(self):
        cfg = _make_cfg()
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_dir = Path(tmpdir) / "global_step_9"
            policy_dir = checkpoint_dir / "policy"
            policy_dir.mkdir(parents=True)
            for rank in (0, 1, 3):
                (policy_dir / f"model_world_size_4_rank_{rank}.pt").touch()

            with self.assertRaisesRegex(
                ValueError, "Incomplete policy checkpoint shards"
            ):
                EXPORT_MODULE.discover_policy_world_size(checkpoint_dir, cfg)

    def test_discover_policy_world_size_falls_back_to_config(self):
        cfg = _make_cfg()
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_dir = Path(tmpdir) / "global_step_9"
            policy_dir = checkpoint_dir / "policy"
            policy_dir.mkdir(parents=True)

            world_size = EXPORT_MODULE.discover_policy_world_size(checkpoint_dir, cfg)

        self.assertEqual(world_size, 4)

    def test_resolve_checkpoint_step_rejects_mismatch(self):
        with self.assertRaisesRegex(ValueError, "Checkpoint step mismatch"):
            EXPORT_MODULE.resolve_checkpoint_step(Path("/tmp/global_step_4"), 5)

    def test_validate_visible_gpu_count_rejects_mismatch(self):
        with mock.patch.object(EXPORT_MODULE, "_get_visible_gpu_count", return_value=2):
            with self.assertRaisesRegex(
                RuntimeError, "checkpoint requires world_size=4"
            ):
                EXPORT_MODULE.validate_visible_gpu_count(4)

    def test_resolve_policy_layout_falls_back_to_single_node(self):
        cfg = _make_cfg()
        cfg.trainer.placement.policy_num_nodes = 3
        cfg.trainer.placement.policy_num_gpus_per_node = 2

        num_nodes, num_gpus_per_node = EXPORT_MODULE.resolve_policy_layout(cfg, 4)

        self.assertEqual((num_nodes, num_gpus_per_node), (1, 4))

    def test_build_export_cfg_disables_training_only_components(self):
        cfg = _make_cfg()
        export_cfg = EXPORT_MODULE.build_export_cfg(
            cfg,
            checkpoint_dir=Path("/tmp/ckpts/run/global_step_7"),
            export_root=Path("/tmp/exports/run"),
            model_path="/tmp/override-model",
            policy_num_nodes=1,
            policy_num_gpus_per_node=4,
        )

        self.assertEqual(export_cfg.trainer.policy.model.path, "/tmp/override-model")
        self.assertEqual(export_cfg.trainer.logger, "console")
        self.assertEqual(export_cfg.trainer.resume_mode, "none")
        self.assertFalse(export_cfg.trainer.placement.colocate_all)
        self.assertIsNone(export_cfg.trainer.critic.model.path)
        self.assertEqual(export_cfg.trainer.placement.policy_num_nodes, 1)
        self.assertEqual(export_cfg.trainer.placement.policy_num_gpus_per_node, 4)

    def test_export_checkpoint_rejects_adapter_export_for_non_lora_ckpt(self):
        cfg = _make_cfg()
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_dir = Path(tmpdir) / "global_step_7"
            policy_dir = checkpoint_dir / "policy"
            policy_dir.mkdir(parents=True)
            export_root = Path(tmpdir) / "exports"
            with mock.patch.dict("sys.modules", {"torch": self._fake_torch_module()}):
                import torch

                torch.save(
                    {"global_step": 7, "config": cfg},
                    checkpoint_dir / "trainer_state.pt",
                )

                with self.assertRaisesRegex(
                    ValueError, "Checkpoint does not enable LoRA"
                ):
                    EXPORT_MODULE.export_checkpoint(
                        checkpoint_dir,
                        export_root,
                        export_mode="adapter",
                    )

    def test_export_checkpoint_writes_adapter_only_export_when_lora_enabled(self):
        cfg = _make_cfg()
        cfg.trainer.policy.model.lora.rank = 16
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_dir = Path(tmpdir) / "global_step_8"
            policy_dir = checkpoint_dir / "policy"
            adapter_dir = policy_dir / "lora_adapter"
            adapter_dir.mkdir(parents=True)
            (adapter_dir / "adapter_config.json").write_text("{}")
            (adapter_dir / "adapter_model.safetensors").write_text("adapter")
            export_root = Path(tmpdir) / "exports"
            with mock.patch.dict("sys.modules", {"torch": self._fake_torch_module()}):
                import torch

                torch.save(
                    {"global_step": 8, "config": cfg},
                    checkpoint_dir / "trainer_state.pt",
                )

                export_step_dir = EXPORT_MODULE.export_checkpoint(
                    checkpoint_dir,
                    export_root,
                    export_mode="adapter",
                )

                self.assertTrue(
                    (
                        export_step_dir / "policy_adapter" / "adapter_model.safetensors"
                    ).exists()
                )
                self.assertTrue((export_step_dir / "export_manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
