import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class TrainRewriteScriptsTests(unittest.TestCase):
    def test_train_rewrite_advisor_script_exposes_enable_thinking(self):
        content = (ROOT / "scripts" / "train_rewrite_advisor.sh").read_text()
        self.assertIn('export ENABLE_THINKING="${ENABLE_THINKING:-false}"', content)
        self.assertIn('export PROJECT_NAME="${PROJECT_NAME:-advisor-models}"', content)
        self.assertIn(
            'export NUM_INFERENCE_ENGINES="${NUM_INFERENCE_ENGINES:-$NUM_GPUS}"',
            content,
        )
        self.assertIn(
            'export INFERENCE_ENGINE_TENSOR_PARALLEL_SIZE="${INFERENCE_ENGINE_TENSOR_PARALLEL_SIZE:-1}"',
            content,
        )
        self.assertIn(
            'generator.chat_template_kwargs.enable_thinking="${ENABLE_THINKING}"',
            content,
        )
        self.assertIn('export PROMPT_FAMILY="${PROMPT_FAMILY:-}"', content)
        self.assertIn(
            'export ADVISOR_REFERENCE_EXAMPLE="${ADVISOR_REFERENCE_EXAMPLE:-}"', content
        )
        self.assertIn(
            'export ADVISOR_REFERENCE_EXAMPLE_PATH="${ADVISOR_REFERENCE_EXAMPLE_PATH:-}"',
            content,
        )
        self.assertIn('export REWRITE_REWARD_MODE="${REWRITE_REWARD_MODE:-}"', content)
        self.assertIn(
            'export REWRITE_ENV_TRAJECTORY_JSONL="${REWRITE_ENV_TRAJECTORY_JSONL:-',
            content,
        )
        self.assertIn("environment.skyrl_gym.rewrite.prompt_family=", content)
        self.assertIn(
            'rewrite_env_args+=("environment.skyrl_gym.rewrite.reward_mode=$REWRITE_REWARD_MODE")',
            content,
        )
        self.assertIn(
            "environment.skyrl_gym.rewrite.advisor_reference_example=", content
        )
        self.assertIn(
            "environment.skyrl_gym.rewrite.advisor_reference_example_path=", content
        )
        self.assertIn("import litellm", content)
        self.assertNotIn(': > "${REWRITE_ROLLOUT_JSONL}"', content)
        self.assertIn(
            'export REWRITE_NLI_GATE_START_STEP="${REWRITE_NLI_GATE_START_STEP:-0}"',
            content,
        )
        self.assertIn('export RESUME_MODE="${RESUME_MODE:-null}"', content)
        self.assertIn('export RESUME_PATH="${RESUME_PATH:-}"', content)
        self.assertIn('trainer.resume_mode="$RESUME_MODE"', content)
        self.assertIn('resume_args+=("trainer.resume_path=$RESUME_PATH")', content)
        self.assertIn("environment.skyrl_gym.rewrite.nli_gate_start_step=", content)
        self.assertNotIn("normalize_rewrite_override", content)
        self.assertIn("Unsupported Hydra-style override", content)

    def test_train_rewrite_standalone_script_exists_and_targets_main_standalone(self):
        content = (ROOT / "scripts" / "train_rewrite_standalone.sh").read_text()
        self.assertIn("-m advisor_models.rewrite.entrypoints.main_standalone", content)
        self.assertIn('export ENABLE_THINKING="${ENABLE_THINKING:-false}"', content)
        self.assertIn(
            'trainer.policy.model.lora.target_modules="${LORA_TARGET_MODULES}"', content
        )
        self.assertIn('export MAX_CKPTS_TO_KEEP="${MAX_CKPTS_TO_KEEP:-1}"', content)
        self.assertIn('trainer.max_ckpts_to_keep="${MAX_CKPTS_TO_KEEP}"', content)
        self.assertIn("Unsupported Hydra-style override", content)
        self.assertIn(
            "environment.skyrl_gym.rewrite_standalone.evaluator_model", content
        )
        self.assertIn(
            "environment.skyrl_gym.rewrite_standalone.evaluator_api_base", content
        )
        self.assertIn(
            "environment.skyrl_gym.rewrite_standalone.evaluator_max_new_tokens", content
        )
        self.assertNotIn("environment.skyrl_gym.rewrite.evaluator_model", content)

    def test_check_skyrl_runtime_script_requires_pinned_unified_layout(self):
        content = (ROOT / "scripts" / "check_skyrl_runtime.sh").read_text()
        self.assertIn('source "${ROOT_DIR}/scripts/_skyrl_env.sh"', content)
        self.assertIn('"skyrl.train.entrypoints.main_base"', content)
        self.assertNotIn('"skyrl_train.entrypoints.main_base"', content)
        self.assertIn("selected_layout=pinned_unified_skyrl", content)
        self.assertIn("advisor_models.skyrl_compat.import=ok", content)
        self.assertIn("typed_config_contract=ok", content)
        self.assertIn("inference_servers", content)
        self.assertIn("skyrl_gym_import_root", content)
        self.assertIn("generator.vision_language_generator=true", content)
        self.assertIn('"advisor_models.rewrite.runner"', content)
        self.assertIn("issubclass(RewriteSkyRLGymGenerator", content)
        self.assertIn("assert_parameter_names(", content)

        guard = (ROOT / "scripts" / "_skyrl_env.sh").read_text()
        self.assertIn("4033b9703b06c58067f2ea1d3d2b0ca73c4d227d", guard)
        self.assertIn('git -C "${SKYRL_ROOT}" diff --quiet HEAD --', guard)
        self.assertIn("--untracked-files=all --ignored=no", guard)

    def test_checkpoint_export_uses_the_verified_skyrl_runtime(self):
        wrapper = (ROOT / "scripts" / "export_ckpt_to_hf.sh").read_text()
        self.assertIn('source "${ROOT_DIR}/scripts/_skyrl_env.sh"', wrapper)
        self.assertIn('"${ROOT_DIR}/scripts/check_skyrl_runtime.sh"', wrapper)
        self.assertIn('exec "${TRAIN_ENV_PYTHON}"', wrapper)

        implementation = (ROOT / "scripts" / "export_ckpt_to_hf.py").read_text()
        self.assertIn("_require_verified_skyrl_runtime()", implementation)
        self.assertIn("ADVISOR_SKYRL_RUNTIME_VERIFIED", implementation)

    def test_generic_experiment_launchers_exist(self):
        advisor_launcher = (
            ROOT / "scripts" / "experiments" / "run_rewrite_advisor_experiment.sh"
        ).read_text()
        self.assertIn(
            'CONFIG_ROOT="$ROOT_DIR/configs/experiments/advisor"', advisor_launcher
        )
        self.assertIn('VARS_FILE="$EXPERIMENT_DIR/vars.sh"', advisor_launcher)
        self.assertIn('ARGS_FILE="$EXPERIMENT_DIR/overrides.args"', advisor_launcher)
        self.assertIn(
            'bash "$ROOT_DIR/scripts/train_rewrite_advisor.sh"', advisor_launcher
        )

        advisor_resume_launcher = (
            ROOT / "scripts" / "experiments" / "resume_rewrite_advisor_experiment.sh"
        ).read_text()
        self.assertIn('resume_mode="${RESUME_MODE:-latest}"', advisor_resume_launcher)
        self.assertIn(
            'latest_ckpt_file="$CKPT_PATH/latest_ckpt_global_step.txt"',
            advisor_resume_launcher,
        )
        self.assertIn(
            'bash "$ROOT_DIR/scripts/train_rewrite_advisor.sh"', advisor_resume_launcher
        )

        standalone_launcher = (
            ROOT / "scripts" / "experiments" / "run_rewrite_standalone_experiment.sh"
        ).read_text()
        self.assertIn(
            'CONFIG_ROOT="$ROOT_DIR/configs/experiments/standalone"',
            standalone_launcher,
        )
        self.assertIn(
            'bash "$ROOT_DIR/scripts/train_rewrite_standalone.sh"', standalone_launcher
        )

    def test_release_experiment_surface_is_curated(self):
        config_root = ROOT / "configs" / "experiments"
        actual = {
            path.parent.relative_to(config_root).as_posix()
            for path in config_root.rglob("*")
            if path.is_file()
        }
        expected = {
            "advisor/smoke/rewrite_advisor_smoke_qwen35_0p8b_gpt54nano",
            "advisor/template/rewrite_advisor_template",
            "advisor/train/rwadv_mindlarge_max15_8k_cap2_unconstrained_news_final_selection_noaux_polqwen3_5_4b_rwgpt_5_mini_evgpt_5_mini",
            "standalone/smoke/rewrite_standalone_cpu_init",
            "standalone/template/rewrite_standalone_template",
        }
        self.assertEqual(actual, expected)

    def test_smoke_override_forces_console_logger(self):
        content = (
            ROOT
            / "configs"
            / "experiments"
            / "advisor"
            / "smoke"
            / "rewrite_advisor_smoke_qwen35_0p8b_gpt54nano"
            / "overrides.args"
        ).read_text()
        self.assertIn("trainer.logger=console", content)

    def test_rewrite_trainer_avoids_known_upstream_compat_footguns(self):
        content = (ROOT / "advisor_models" / "rewrite" / "trainer.py").read_text()
        self.assertNotIn("_reset_gpu_peak_memory_stats(", content)
        self.assertNotIn("_build_step_profile_metrics(", content)
        self.assertNotIn("prompt_label=", content)
        self.assertNotIn("self.log_train_trajectories(", content)
        self.assertIn("self._log_train_trajectories_if_supported(", content)
        self.assertNotIn("async def train(", content)
        self.assertIn("return super().postprocess_generator_output(", content)
        self.assertIn(
            "rows = self._build_rollout_rows(generator_output, uids)", content
        )
        self.assertIn("if not self._log_rollout_rows_to_tracker(rows):", content)
        self.assertIn("self._write_rollout_step_shard(rows)", content)
        self.assertIn("def _rollout_step_shard_path(", content)

    def test_final_selection_noaux_advisor_config_uses_dynamic_naming(self):
        config_dir = (
            ROOT
            / "configs"
            / "experiments"
            / "advisor"
            / "train"
            / "rwadv_mindlarge_max15_8k_cap2_unconstrained_news_final_selection_noaux_polqwen3_5_4b_rwgpt_5_mini_evgpt_5_mini"
        )
        vars_content = (config_dir / "vars.sh").read_text()
        self.assertIn('NUM_GPUS="${NUM_GPUS:-2}"', vars_content)
        self.assertIn(
            'CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"', vars_content
        )
        self.assertIn(
            'NUM_INFERENCE_ENGINES="${NUM_INFERENCE_ENGINES:-2}"', vars_content
        )
        self.assertIn(
            'INFERENCE_ENGINE_TENSOR_PARALLEL_SIZE="${INFERENCE_ENGINE_TENSOR_PARALLEL_SIZE:-1}"',
            vars_content,
        )
        self.assertIn(
            'POLICY_MODEL_PATH="${POLICY_MODEL_PATH:-Qwen/Qwen3.5-4B}"', vars_content
        )
        self.assertIn('REWRITER_MODEL="openai/gpt-5-mini"', vars_content)
        self.assertIn('EVALUATOR_MODEL="openai/gpt-5-mini"', vars_content)
        self.assertIn(
            'REWRITER_API_BASE="${REWRITER_API_BASE:-https://api.openai.com/v1}"',
            vars_content,
        )
        self.assertIn(
            'EVALUATOR_API_BASE="${EVALUATOR_API_BASE:-https://api.openai.com/v1}"',
            vars_content,
        )
        self.assertIn('PROJECT_NAME="${PROJECT_NAME:-advisor-models}"', vars_content)
        self.assertIn('REWRITER_REASONING_EFFORT="minimal"', vars_content)
        self.assertIn('EVALUATOR_REASONING_EFFORT="minimal"', vars_content)
        self.assertIn(
            'DISTRIBUTED_EXECUTOR_BACKEND="${DISTRIBUTED_EXECUTOR_BACKEND:-mp}"',
            vars_content,
        )
        self.assertIn(
            'DATA_DIR="${DATA_DIR:-$ROOT_DIR/data/rewrite_mindlarge_max15_final_selection_8k_random_treated_cap2}"',
            vars_content,
        )
        self.assertIn(
            'DATASET_RUN_SLUG="${DATASET_RUN_SLUG:-mindlarge_max15_8k_cap2}"',
            vars_content,
        )
        self.assertIn(
            'source "$ROOT_DIR/scripts/experiments/_rewrite_advisor_dynamic_paths.sh"',
            vars_content,
        )
        self.assertIn("refresh_rewrite_advisor_paths", vars_content)
        self.assertIn(
            'TRAINER_EVAL_BATCH_SIZE="${TRAINER_EVAL_BATCH_SIZE:-128}"', vars_content
        )
        self.assertIn(
            'TRAINER_TRAIN_BATCH_SIZE="${TRAINER_TRAIN_BATCH_SIZE:-32}"', vars_content
        )
        self.assertIn(
            'TRAINER_POLICY_MINI_BATCH_SIZE="${TRAINER_POLICY_MINI_BATCH_SIZE:-8}"',
            vars_content,
        )
        self.assertIn(
            'TRAINER_MICRO_TRAIN_BATCH_SIZE_PER_GPU="${TRAINER_MICRO_TRAIN_BATCH_SIZE_PER_GPU:-4}"',
            vars_content,
        )
        self.assertIn(
            'TRAINER_MICRO_FORWARD_BATCH_SIZE_PER_GPU="${TRAINER_MICRO_FORWARD_BATCH_SIZE_PER_GPU:-4}"',
            vars_content,
        )
        self.assertIn(
            'TRAINER_GRPO_NORM_BY_STD="${TRAINER_GRPO_NORM_BY_STD:-true}"', vars_content
        )
        self.assertIn('TRAINER_POLICY_LR="${TRAINER_POLICY_LR:-3e-7}"', vars_content)
        self.assertIn(
            'TRAINER_KL_LOSS_COEF="${TRAINER_KL_LOSS_COEF:-0.0075}"', vars_content
        )

        self.assertIn(
            'GENERATOR_N_SAMPLES_PER_PROMPT="${GENERATOR_N_SAMPLES_PER_PROMPT:-4}"',
            vars_content,
        )
        self.assertIn(
            'GENERATOR_TEMPERATURE="${GENERATOR_TEMPERATURE:-1}"', vars_content
        )
        self.assertIn(
            'REWRITE_REWARD_MODE="${REWRITE_REWARD_MODE:-final_selection}"',
            vars_content,
        )
        self.assertIn(
            'REWRITE_NLI_ENABLED="${REWRITE_NLI_ENABLED:-false}"', vars_content
        )
        self.assertIn(
            'REWRITE_EDIT_DISTANCE_ENABLED="${REWRITE_EDIT_DISTANCE_ENABLED:-false}"',
            vars_content,
        )

        args_content = (config_dir / "overrides.args").read_text()
        self.assertIn(
            "generator.chat_template_kwargs.enable_thinking=false", args_content
        )
        self.assertIn(
            "generator.inference_engine.distributed_executor_backend=mp", args_content
        )
        self.assertIn("trainer.seed=", args_content)
        self.assertIn("trainer.algorithm.grpo_norm_by_std=", args_content)
        self.assertIn("trainer.update_epochs_per_batch=", args_content)
        self.assertIn("trainer.eval_batch_size=", args_content)
        self.assertIn("trainer.train_batch_size=", args_content)
        self.assertIn("trainer.policy_mini_batch_size=", args_content)
        self.assertIn("trainer.micro_train_batch_size_per_gpu=", args_content)
        self.assertIn("trainer.micro_forward_batch_size_per_gpu=", args_content)
        self.assertIn("trainer.max_prompt_length=", args_content)
        self.assertIn("generator.sampling_params.max_generate_length=", args_content)
        self.assertIn("generator.sampling_params.temperature=1", args_content)
        self.assertIn("generator.n_samples_per_prompt=", args_content)
        self.assertIn(
            "generator.inference_engine.gpu_memory_utilization=", args_content
        )
        self.assertIn("environment.skyrl_gym.max_env_workers=", args_content)
        self.assertIn(
            "environment.skyrl_gym.rewrite.reward_mode=final_selection", args_content
        )
        self.assertIn("environment.skyrl_gym.rewrite.nli_enabled=", args_content)
        self.assertIn(
            "environment.skyrl_gym.rewrite.nli_only_on_positive_base_reward=false",
            args_content,
        )
        self.assertIn("environment.skyrl_gym.rewrite.nli_threshold=0.6", args_content)
        self.assertIn(
            "environment.skyrl_gym.rewrite.edit_distance_enabled=", args_content
        )
        self.assertIn(
            "environment.skyrl_gym.rewrite.edit_distance_weight=", args_content
        )

    def test_final_selection_noaux_advisor_config_uses_portable_model_path(self):
        vars_content = (
            ROOT
            / "configs"
            / "experiments"
            / "advisor"
            / "train"
            / "rwadv_mindlarge_max15_8k_cap2_unconstrained_news_final_selection_noaux_polqwen3_5_4b_rwgpt_5_mini_evgpt_5_mini"
            / "vars.sh"
        ).read_text()
        model_path_line = next(
            line
            for line in vars_content.splitlines()
            if line.startswith("export POLICY_MODEL_PATH=")
        )

        self.assertEqual(
            model_path_line,
            'export POLICY_MODEL_PATH="${POLICY_MODEL_PATH:-Qwen/Qwen3.5-4B}"',
        )

    def test_rewrite_advisor_dynamic_naming_helper_is_shared(self):
        helper_content = (
            ROOT / "scripts" / "experiments" / "_rewrite_advisor_dynamic_paths.sh"
        ).read_text()
        self.assertIn("rewrite_advisor_dataset_slug", helper_content)
        self.assertIn("DATASET_RUN_SLUG:-${DATA_DIR:-unknown}", helper_content)
        self.assertIn(
            'source "$_REWRITE_ADVISOR_HELPER_DIR/_advisor_runs_root.sh"',
            helper_content,
        )
        self.assertIn("advisor_resolve_runs_root", helper_content)
        self.assertIn("policy_slug", helper_content)
        self.assertIn("rewriter_slug", helper_content)
        self.assertIn("evaluator_slug", helper_content)
        self.assertIn('RUN_TAG="${RUN_TAG:-${EXPERIMENT_SIGNATURE}}"', helper_content)
        self.assertIn(
            "rwadv_${dataset_slug}_${prompt_slug}_${reward_slug}_${aux_slug}_pol${policy_slug}_rw${rewriter_slug}_ev${evaluator_slug}",
            helper_content,
        )
        self.assertIn(
            'EXPERIMENT_ROOT="${ADVISOR_RUNS_ROOT}/experiments/${EXPERIMENT_FAMILY}/${RUN_DIR}"',
            helper_content,
        )

        apply_content = (
            ROOT
            / "scripts"
            / "experiments"
            / "_apply_rewrite_advisor_name_overrides.sh"
        ).read_text()
        self.assertIn("trainer.epochs) export TRAINER_EPOCHS", apply_content)
        self.assertIn(
            "trainer.eval_batch_size) export TRAINER_EVAL_BATCH_SIZE", apply_content
        )
        self.assertIn(
            "generator.inference_engine.num_engines) export NUM_INFERENCE_ENGINES",
            apply_content,
        )
        self.assertIn(
            "environment.skyrl_gym.rewrite.rewriter_model) export REWRITER_MODEL",
            apply_content,
        )
        self.assertIn(
            "environment.skyrl_gym.rewrite.nli_gate_start_step) export REWRITE_NLI_GATE_START_STEP",
            apply_content,
        )
        self.assertNotIn("environment.nli_gate_start_step|", apply_content)
        self.assertIn("Unsupported Hydra-style override", apply_content)
        self.assertIn(
            "environment.skyrl_gym.rewrite.bleu_enabled) export REWRITE_BLEU_ENABLED",
            apply_content,
        )
        self.assertIn(
            "environment.skyrl_gym.rewrite_standalone.bleu_enabled) export REWRITE_BLEU_ENABLED",
            (
                ROOT
                / "scripts"
                / "experiments"
                / "_apply_rewrite_standalone_name_overrides.sh"
            ).read_text(),
        )

        launcher_content = (
            ROOT / "scripts" / "experiments" / "run_rewrite_advisor_experiment.sh"
        ).read_text()
        self.assertIn(
            'CONFIG_ROOT="$ROOT_DIR/configs/experiments/advisor"', launcher_content
        )
        self.assertIn('VARS_FILE="$EXPERIMENT_DIR/vars.sh"', launcher_content)
        self.assertIn('ARGS_FILE="$EXPERIMENT_DIR/overrides.args"', launcher_content)
        self.assertIn(
            'source "$ROOT_DIR/scripts/experiments/_apply_rewrite_advisor_name_overrides.sh"',
            launcher_content,
        )
        self.assertIn(
            'apply_rewrite_advisor_name_overrides "${EXPERIMENT_ARGS[@]}" "$@"',
            launcher_content,
        )
        self.assertIn("unset RUN_GROUP", launcher_content)
        self.assertIn("unset RUN_DIR", launcher_content)
        self.assertIn("refresh_rewrite_advisor_paths", launcher_content)

    def test_experiment_args_loader_strips_line_continuation_backslashes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            args_path = Path(tmpdir) / "overrides.args"
            args_path.write_text(
                "\n".join(
                    [
                        "# comment",
                        "++foo.bar=1 \\",
                        "++baz.qux=true",
                    ]
                ),
                encoding="utf-8",
            )

            result = subprocess.run(
                [
                    "bash",
                    "-c",
                    'source "$1" "$2"; printf "<%s>\\n" "${EXPERIMENT_ARGS[@]}"',
                    "_",
                    str(ROOT / "scripts" / "experiments" / "_load_experiment_args.sh"),
                    str(args_path),
                ],
                cwd=ROOT,
                check=True,
                text=True,
                capture_output=True,
            )

        self.assertEqual(
            result.stdout.splitlines(), ["<++foo.bar=1>", "<++baz.qux=true>"]
        )

    def test_train_configs_resolve_dynamic_run_groups(self):
        env = os.environ.copy()
        env.update(
            {
                "HOME": "/root",
                "ROOT_DIR": str(ROOT),
                "REWRITER_API_BASE": "https://rewriter.example.invalid/v1",
            }
        )
        for group in ("advisor", "standalone"):
            train_root = ROOT / "configs" / "experiments" / group / "train"
            if not train_root.is_dir():
                continue
            for config_dir in sorted(
                path for path in train_root.iterdir() if path.is_dir()
            ):
                vars_path = config_dir / "vars.sh"
                if not vars_path.exists():
                    continue
                result = subprocess.run(
                    [
                        "bash",
                        "-c",
                        'source "$1"; printf "%s" "$RUN_GROUP"',
                        "_",
                        str(vars_path),
                    ],
                    cwd=ROOT,
                    env=env,
                    check=True,
                    text=True,
                    capture_output=True,
                )
                self.assertTrue(result.stdout, f"RUN_GROUP is empty for {config_dir}")

    def test_rewrite_runner_uses_exact_typed_skyrl_contract(self):
        content = (ROOT / "advisor_models" / "rewrite" / "runner.py").read_text()
        self.assertNotIn("class _WandbTracker", content)
        self.assertIn("RewriteSkyRLTrainConfig", content)
        self.assertIn("resolve_policy_model_name", content)
        self.assertIn("policy_model_name=resolve_policy_model_name(cfg)", content)
        self.assertIn("validate_rewrite_release_contract(cfg)", content)
        self.assertIn("return RewriteSkyRLGymGenerator(", content)

    def test_retained_overrides_use_only_plain_typed_keys(self):
        legacy_fragments = (
            "generator.num_inference_engines",
            "generator.inference_engine_tensor_parallel_size",
            "generator.gpu_memory_utilization",
            "generator.async_engine",
            "fsdp2",
        )
        for path in sorted((ROOT / "configs" / "experiments").rglob("overrides.args")):
            with self.subTest(path=path):
                for line in path.read_text().splitlines():
                    stripped = line.strip()
                    if not stripped or stripped.startswith("#"):
                        continue
                    self.assertFalse(stripped.startswith("+"), stripped)
                    for fragment in legacy_fragments:
                        self.assertNotIn(fragment, stripped)

    def test_override_helpers_reject_hydra_prefixes(self):
        for helper, function_name in (
            (
                "_apply_rewrite_advisor_name_overrides.sh",
                "apply_rewrite_advisor_name_overrides",
            ),
            (
                "_apply_rewrite_standalone_name_overrides.sh",
                "apply_rewrite_standalone_name_overrides",
            ),
        ):
            with self.subTest(helper=helper):
                result = subprocess.run(
                    [
                        "/bin/bash",
                        "-c",
                        'source "$1"; "$2" "+trainer.epochs=1"',
                        "_",
                        str(ROOT / "scripts" / "experiments" / helper),
                        function_name,
                    ],
                    cwd=ROOT,
                    text=True,
                    capture_output=True,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn("Unsupported Hydra-style override", result.stderr)
