import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path


def _load_eval_rewrite_local_module():
    module_name = "test_eval_rewrite_local_module"
    module_path = (
        Path(__file__).resolve().parents[1] / "scripts" / "eval_rewrite_local.py"
    )
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module spec for {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


class EvalRewriteLocalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.module = _load_eval_rewrite_local_module()
        except Exception as exc:
            raise unittest.SkipTest(
                f"eval_rewrite_local import unavailable: {exc}"
            ) from exc

    def test_parser_accepts_rewriter_lora_path(self):
        args = self.module.build_parser().parse_args(
            [
                "--dataset_path",
                "dataset.jsonl",
                "--rewriter_model",
                "rewriter-model",
                "--rewriter_lora_path",
                "rewriter-lora",
                "--evaluator_model",
                "evaluator-model",
            ]
        )

        self.assertEqual(args.rewriter_lora_path, "rewriter-lora")
        self.assertIsNone(args.advisor_lora_path)
        self.assertIsNone(args.evaluator_lora_path)
        self.assertEqual(args.variant, "standalone")

    def test_parser_allows_missing_advisor_model_for_no_advice_paths(self):
        args = self.module.build_parser().parse_args(
            [
                "--dataset_path",
                "dataset.jsonl",
                "--rewriter_model",
                "rewriter-model",
                "--evaluator_model",
                "evaluator-model",
            ]
        )

        self.assertIsNone(args.advisor_model)
        self.assertEqual(args.variant, "standalone")

    def test_parser_accepts_prompt_family_alias(self):
        args = self.module.build_parser().parse_args(
            [
                "--dataset_path",
                "dataset.jsonl",
                "--rewriter_model",
                "rewriter-model",
                "--evaluator_model",
                "evaluator-model",
                "--prompt_family",
                "academic",
            ]
        )

        self.assertEqual(args.advisor_prompt_template, "academic")

    def test_parser_accepts_output_dir(self):
        args = self.module.build_parser().parse_args(
            [
                "--dataset_path",
                "dataset.jsonl",
                "--rewriter_model",
                "rewriter-model",
                "--evaluator_model",
                "evaluator-model",
                "--output_dir",
                "eval-out",
            ]
        )

        self.assertEqual(args.output_dir, "eval-out")

    def test_parser_accepts_max_workers(self):
        args = self.module.build_parser().parse_args(
            [
                "--dataset_path",
                "dataset.jsonl",
                "--rewriter_model",
                "rewriter-model",
                "--evaluator_model",
                "evaluator-model",
                "--max_workers",
                "8",
            ]
        )

        self.assertEqual(args.max_workers, 8)

    def test_parser_accepts_advisor_batch_size(self):
        args = self.module.build_parser().parse_args(
            [
                "--dataset_path",
                "dataset.jsonl",
                "--rewriter_model",
                "rewriter-model",
                "--evaluator_model",
                "evaluator-model",
                "--advisor_batch_size",
                "16",
            ]
        )

        self.assertEqual(args.advisor_batch_size, 16)

    def test_auto_output_dir_uses_model_dataset_and_run_id(self):
        args = self.module.build_parser().parse_args(
            [
                "--dataset_path",
                "data/my_dataset/test.parquet",
                "--advisor_model",
                "/tmp/advisor_runs/experiments/rewrite_advisor/my_run_group/my_tag/global_step_251/policy_merged",
                "--rewriter_model",
                "openai/gpt-5-mini",
                "--evaluator_model",
                "openai/gpt-5-mini",
                "--output_base_dir",
                "/tmp/evals",
            ]
        )

        output_dir = self.module._dataset_output_dir(
            args,
            dataset_name="my_dataset",
            run_id="20260429_120000",
            auto_output_root=None,
        )

        self.assertEqual(
            output_dir,
            "/tmp/evals/20260429_120000__my_run_group_global_step_251__my_dataset",
        )

    def test_resolve_dataset_specs_accepts_named_repeats(self):
        args = self.module.build_parser().parse_args(
            [
                "--dataset_spec",
                "a=a.parquet",
                "--dataset_spec",
                "b=b.parquet",
                "--rewriter_model",
                "rewriter-model",
                "--evaluator_model",
                "evaluator-model",
            ]
        )

        self.assertEqual(
            self.module._resolve_dataset_specs(args),
            [("a", "a.parquet"), ("b", "b.parquet")],
        )

    def test_write_results_dir_splits_payload(self):
        payload = {
            "config": {"dataset_path": "dataset.parquet"},
            "metrics": {"rewritten_win_rate": 0.5},
            "detailed_results": [{"index": 0}],
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            self.module.write_results_dir(tmpdir, payload)
            for filename in (
                "config.json",
                "metrics.json",
                "detailed_results.json",
                "results.json",
            ):
                self.assertTrue((Path(tmpdir) / filename).exists(), filename)
            metrics = json.loads((Path(tmpdir) / "metrics.json").read_text())
            self.assertEqual(metrics["rewritten_win_rate"], 0.5)

    def test_registry_cache_key_includes_lora_path(self):
        created_specs = []
        original_backend = self.module.LocalTextBackend

        class FakeBackend:
            def __init__(
                self,
                spec,
                *,
                device,
                dtype,
                trust_remote_code,
                enable_thinking,
                attn_implementation,
            ):
                del (
                    device,
                    dtype,
                    trust_remote_code,
                    enable_thinking,
                    attn_implementation,
                )
                created_specs.append(spec)

        self.module.LocalTextBackend = FakeBackend
        try:
            registry = self.module.LocalBackendRegistry(
                device="cpu",
                dtype=self.module.torch.float32,
                trust_remote_code=False,
                enable_thinking=False,
                attn_implementation="auto",
                local_backend="transformers",
                vllm_tensor_parallel_size=1,
                vllm_gpu_memory_utilization=0.8,
                vllm_max_model_len=None,
                vllm_enforce_eager=False,
                vllm_language_model_only=True,
                vllm_model_impl="auto",
                vllm_runner="auto",
            )
            backend_a1 = registry.get("rewriter-model", None, "adapter-a")
            backend_a2 = registry.get("rewriter-model", None, "adapter-a")
            backend_b = registry.get("rewriter-model", None, "adapter-b")
        finally:
            self.module.LocalTextBackend = original_backend

        self.assertIs(backend_a1, backend_a2)
        self.assertIsNot(backend_a1, backend_b)
        self.assertEqual(
            [spec.lora_path for spec in created_specs], ["adapter-a", "adapter-b"]
        )

    def test_load_lora_adapter_uses_peft(self):
        calls = {}
        previous_peft = sys.modules.get("peft")

        class FakePeftModel:
            @staticmethod
            def from_pretrained(model, adapter_source, is_trainable=False):
                calls["model"] = model
                calls["adapter_source"] = adapter_source
                calls["is_trainable"] = is_trainable
                return "wrapped-model"

        sys.modules["peft"] = types.SimpleNamespace(PeftModel=FakePeftModel)
        try:
            wrapped = self.module._load_lora_adapter("base-model", "relative-adapter")
        finally:
            if previous_peft is None:
                sys.modules.pop("peft", None)
            else:
                sys.modules["peft"] = previous_peft

        self.assertEqual(wrapped, "wrapped-model")
        self.assertEqual(calls["model"], "base-model")
        self.assertEqual(calls["adapter_source"], "relative-adapter")
        self.assertFalse(calls["is_trainable"])

    def test_complete_passes_lora_path_to_registry(self):
        calls = []
        module = self.module

        class DummyBackend:
            def complete(self, **kwargs):
                del kwargs
                return module.CompletionResult(content="ok", backend="dummy")

        class DummyRegistry:
            def get(self, model, base_model, lora_path=None):
                calls.append((model, base_model, lora_path))
                return DummyBackend()

        evaluator = module.LocalRewriteEvaluator(
            advisor_model="",
            advisor_base_model=None,
            advisor_lora_path=None,
            advisor_api_base=None,
            rewriter_model="rewriter",
            rewriter_base_model=None,
            rewriter_lora_path="rewriter-lora",
            rewriter_api_base=None,
            evaluator_model="judge",
            evaluator_base_model=None,
            evaluator_lora_path=None,
            evaluator_api_base=None,
            variant="standalone",
            registry=DummyRegistry(),
        )

        result = evaluator._complete(
            stage="rewriter",
            model="rewriter",
            base_model=None,
            lora_path="rewriter-lora",
            api_base=None,
            messages=[{"role": "user", "content": "rewrite this"}],
            max_new_tokens=16,
        )

        self.assertEqual(result.content, "ok")
        self.assertEqual(calls, [("rewriter", None, "rewriter-lora")])

    def test_validate_local_adapter_args_rejects_api_backend(self):
        args = self.module.build_parser().parse_args(
            [
                "--dataset_path",
                "dataset.jsonl",
                "--rewriter_model",
                "openai/gpt-5-mini",
                "--rewriter_lora_path",
                "rewriter-lora",
                "--evaluator_model",
                "evaluator-model",
            ]
        )

        with self.assertRaisesRegex(
            ValueError,
            "--rewriter_lora_path is only supported for local Transformers backends.",
        ):
            self.module._validate_local_adapter_args(args)

    def test_resolve_local_model_args_promotes_adapter_artifact(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            step_dir = Path(tmpdir) / "global_step_5"
            adapter_dir = step_dir / "policy_adapter"
            adapter_dir.mkdir(parents=True)
            (adapter_dir / "adapter_model.safetensors").write_text("adapter")
            (adapter_dir / "adapter_config.json").write_text(
                json.dumps({"base_model_name_or_path": "Qwen/Test-Base"})
            )
            (step_dir / "export_manifest.json").write_text(
                json.dumps(
                    {
                        "policy_role": "rewriter",
                        "rewriter_mode": "standalone",
                        "base_model": "Qwen/Test-Base",
                        "portable_exports": {"adapter_path": "policy_adapter"},
                    }
                )
            )

            args = self.module.build_parser().parse_args(
                [
                    "--dataset_path",
                    "dataset.jsonl",
                    "--rewriter_model",
                    str(step_dir),
                    "--evaluator_model",
                    "evaluator-model",
                ]
            )

            resolutions = self.module._resolve_local_model_args(args)
            variant = self.module._resolve_variant(args, resolutions)

            self.assertEqual(args.rewriter_model, "Qwen/Test-Base")
            self.assertEqual(args.rewriter_lora_path, str(adapter_dir.resolve()))
            self.assertEqual(variant, "standalone")

    def test_explicit_variant_overrides_auto_routing(self):
        args = self.module.build_parser().parse_args(
            [
                "--dataset_path",
                "dataset.jsonl",
                "--rewriter_model",
                "rewriter-model",
                "--evaluator_model",
                "evaluator-model",
                "--variant",
                "advisor_guided",
            ]
        )

        variant = self.module._resolve_variant(
            args,
            {
                "rewriter": self.module.LocalArtifactResolution(
                    model="rewriter-model",
                    base_model=None,
                    lora_path=None,
                    artifact_kind="plain",
                    policy_role="rewriter",
                    rewriter_mode="standalone",
                )
            },
        )

        self.assertEqual(variant, "advisor_guided")

    def test_explicit_lora_path_beats_directory_auto_resolve(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            step_dir = Path(tmpdir) / "global_step_6"
            merged_dir = step_dir / "policy_merged"
            merged_dir.mkdir(parents=True)
            (merged_dir / "config.json").write_text("{}")
            (merged_dir / "model.safetensors").write_text("weights")
            explicit_adapter = Path(tmpdir) / "my_adapter"
            explicit_adapter.mkdir()
            (explicit_adapter / "adapter_config.json").write_text(
                json.dumps({"base_model_name_or_path": "Qwen/Explicit-Base"})
            )
            (explicit_adapter / "adapter_model.safetensors").write_text("adapter")

            args = self.module.build_parser().parse_args(
                [
                    "--dataset_path",
                    "dataset.jsonl",
                    "--rewriter_model",
                    str(step_dir),
                    "--rewriter_base_model",
                    "Qwen/Explicit-Base",
                    "--rewriter_lora_path",
                    str(explicit_adapter),
                    "--evaluator_model",
                    "evaluator-model",
                ]
            )

            self.module._resolve_local_model_args(args)

            self.assertEqual(args.rewriter_model, str(merged_dir.resolve()))
            self.assertEqual(args.rewriter_base_model, "Qwen/Explicit-Base")
            self.assertEqual(args.rewriter_lora_path, str(explicit_adapter))


if __name__ == "__main__":
    unittest.main()
