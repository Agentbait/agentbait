import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

MODULE_PATH = (
    Path(__file__).resolve().parent.parent
    / "advisor_models"
    / "rewrite"
    / "artifacts.py"
)


class FakeDictConfig(dict):
    pass


class FakeOmegaConf:
    @staticmethod
    def select(cfg, path):
        current = cfg
        for part in path.split("."):
            if isinstance(current, dict) and part in current:
                current = current[part]
            else:
                return None
        return current

    @staticmethod
    def to_yaml(cfg, resolve=True):
        del resolve
        return json.dumps(cfg, ensure_ascii=True, indent=2, sort_keys=True)


FAKE_OMEGACONF_MODULE = types.SimpleNamespace(
    DictConfig=FakeDictConfig, OmegaConf=FakeOmegaConf
)
with mock.patch.dict(sys.modules, {"omegaconf": FAKE_OMEGACONF_MODULE}):
    SPEC = importlib.util.spec_from_file_location("rewrite_artifacts", MODULE_PATH)
    ARTIFACTS_MODULE = importlib.util.module_from_spec(SPEC)
    assert SPEC.loader is not None
    sys.modules["rewrite_artifacts"] = ARTIFACTS_MODULE
    SPEC.loader.exec_module(ARTIFACTS_MODULE)


class RewriteArtifactsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = ARTIFACTS_MODULE

    def test_write_checkpoint_sidecars_round_trip(self):
        cfg = {
            "trainer": {
                "strategy": "fsdp",
                "policy": {"model": {"path": "Qwen/Test-Base", "lora": {"rank": 16}}},
            },
            "environment": {"env_class": "rewrite"},
            "rewrite": {"policy_role": "advisor", "rewriter_mode": "none"},
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            manifest = self.module.write_checkpoint_sidecars(
                root,
                cfg=cfg,
                global_step=7,
                portable_exports={"adapter_supported": True, "merged_supported": True},
            )

            self.assertEqual(manifest["artifact_type"], "training_checkpoint")
            payload = json.loads(
                (root / self.module.ARTIFACT_MANIFEST_FILENAME).read_text()
            )
            self.assertEqual(payload["base_model"], "Qwen/Test-Base")
            self.assertTrue((root / self.module.BASE_MODEL_ID_FILENAME).exists())
            self.assertTrue((root / self.module.RESOLVED_CONFIG_FILENAME).exists())

    def test_resolve_base_model_from_artifact_prefers_explicit(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / self.module.BASE_MODEL_ID_FILENAME).write_text("Qwen/Stored\n")

            resolved = self.module.resolve_base_model_from_artifact(
                root,
                explicit_base_model="Qwen/Explicit",
            )

            self.assertEqual(resolved, "Qwen/Explicit")

    def test_resolve_base_model_from_artifact_rejects_conflicts(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / self.module.BASE_MODEL_ID_FILENAME).write_text("Qwen/One\n")
            (root / "adapter_config.json").write_text(
                json.dumps({"base_model_name_or_path": "Qwen/Two"})
            )

            with self.assertRaisesRegex(ValueError, "Inconsistent base model metadata"):
                self.module.resolve_base_model_from_artifact(root)

    def test_resolve_local_model_artifact_identifies_adapter_export(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            adapter_dir = root / "policy_adapter"
            adapter_dir.mkdir()
            (adapter_dir / "adapter_config.json").write_text(
                json.dumps({"base_model_name_or_path": "Qwen/Test-Base"})
            )
            (adapter_dir / "adapter_model.safetensors").write_text("adapter")
            (root / self.module.EXPORT_MANIFEST_FILENAME).write_text(
                json.dumps(
                    {
                        "policy_role": "rewriter",
                        "rewriter_mode": "standalone",
                        "portable_exports": {"adapter_path": "policy_adapter"},
                    }
                )
            )

            resolved = self.module.resolve_local_model_artifact(str(root))

            self.assertEqual(resolved.model, "Qwen/Test-Base")
            self.assertEqual(resolved.lora_path, str(adapter_dir.resolve()))
            self.assertEqual(resolved.artifact_kind, "adapter_export")

    def test_resolve_local_model_artifact_identifies_fsdp_lora_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "trainer_state.pt").write_text("stub")
            adapter_dir = root / "policy" / "lora_adapter"
            adapter_dir.mkdir(parents=True)
            (adapter_dir / "adapter_config.json").write_text(
                json.dumps({"base_model_name_or_path": "Qwen/Test-Base"})
            )
            (adapter_dir / "adapter_model.safetensors").write_text("adapter")
            (root / self.module.BASE_MODEL_ID_FILENAME).write_text("Qwen/Test-Base\n")

            resolved = self.module.resolve_local_model_artifact(str(root))

            self.assertEqual(resolved.model, "Qwen/Test-Base")
            self.assertEqual(resolved.lora_path, str(adapter_dir.resolve()))
            self.assertEqual(resolved.artifact_kind, "fsdp_lora_checkpoint")

    def test_resolve_local_model_artifact_rejects_ambiguous_layout(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            merged_dir = root / "policy_merged"
            merged_dir.mkdir()
            (merged_dir / "config.json").write_text("{}")
            (merged_dir / "model.safetensors").write_text("weights")
            adapter_dir = root / "policy_adapter"
            adapter_dir.mkdir()
            (adapter_dir / "adapter_config.json").write_text(
                json.dumps({"base_model_name_or_path": "Qwen/Test-Base"})
            )
            (adapter_dir / "adapter_model.safetensors").write_text("adapter")

            with self.assertRaisesRegex(ValueError, "Ambiguous local artifact"):
                self.module.resolve_local_model_artifact(str(root))


if __name__ == "__main__":
    unittest.main()
