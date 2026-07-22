#!/usr/bin/env bash

# Verify that the selected interpreter exposes the release-pinned SkyRL layout.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT_DIR}/scripts/_skyrl_env.sh"

echo "SKYRL_ROOT=${SKYRL_ROOT}"
echo "SKYRL_PINNED_COMMIT=${SKYRL_PINNED_COMMIT}"
echo "SKYRL_ACTUAL_COMMIT=$(git -C "${SKYRL_ROOT}" rev-parse HEAD)"
echo "TRAIN_ENV_PYTHON=${TRAIN_ENV_PYTHON}"
echo "PYTHONPATH=${PYTHONPATH:-}"

"${TRAIN_ENV_PYTHON}" - <<'PY'
from __future__ import annotations

import importlib
import importlib.metadata
import inspect
import os
import sys
from pathlib import Path


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


print(f"python {sys.executable}")
for package in ("skyrl", "skyrl-gym", "torch", "transformers", "vllm"):
    print(f"package {package} {package_version(package)}")

required_modules = [
    "skyrl.train.config",
    "skyrl.train",
    "skyrl.train.entrypoints",
    "skyrl.train.entrypoints.main_base",
    "skyrl.train.trainer",
    "skyrl.train.dataset",
    "skyrl.train.generators.skyrl_gym_generator",
    "skyrl.backends.skyrl_train",
    "skyrl.backends.skyrl_train.inference_servers.base",
    "skyrl.backends.skyrl_train.inference_servers.engine_utils",
]

ok = {}
for module_name in required_modules:
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:
        ok[module_name] = False
        print(f"FAIL {module_name} {type(exc).__name__}: {exc}")
    else:
        ok[module_name] = True
        print(f"OK {module_name} {getattr(module, '__file__', None)}")

missing = [module_name for module_name in required_modules if not ok[module_name]]
if missing:
    raise SystemExit(
        "Pinned unified SkyRL layout is incomplete; missing: " + ", ".join(missing)
    )
print("selected_layout=pinned_unified_skyrl")

skyrl_module = importlib.import_module("skyrl")
skyrl_file = Path(skyrl_module.__file__).resolve()
skyrl_root = Path(os.environ["SKYRL_ROOT"]).resolve()
if skyrl_root not in skyrl_file.parents:
    raise SystemExit(
        f"Imported skyrl from {skyrl_file}, outside verified SKYRL_ROOT={skyrl_root}"
    )
print(f"skyrl_import_root={skyrl_file}")

fsdp_worker_name = "skyrl.backends.skyrl_train.workers.fsdp.fsdp_worker"
fsdp_worker_path = (
    skyrl_root
    / "skyrl"
    / "backends"
    / "skyrl_train"
    / "workers"
    / "fsdp"
    / "fsdp_worker.py"
)
if not fsdp_worker_path.is_file():
    raise SystemExit(f"Pinned FSDP worker source is missing: {fsdp_worker_path}")
if package_version("vllm") == "not-installed":
    print(
        "SKIP "
        + fsdp_worker_name
        + " import (CPU contract: vLLM/flash-attn are GPU-only); source="
        + str(fsdp_worker_path)
    )
else:
    try:
        fsdp_worker = importlib.import_module(fsdp_worker_name)
    except Exception as exc:
        raise SystemExit(
            f"GPU SkyRL surface import failed for {fsdp_worker_name}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    print(f"OK {fsdp_worker_name} {getattr(fsdp_worker, '__file__', None)}")

skyrl_gym_module = importlib.import_module("skyrl_gym")
skyrl_gym_file_raw = getattr(skyrl_gym_module, "__file__", None)
if skyrl_gym_file_raw is None:
    raise SystemExit("Imported skyrl_gym has no filesystem origin")
skyrl_gym_file = Path(skyrl_gym_file_raw).resolve()
skyrl_gym_root = (skyrl_root / "skyrl-gym").resolve()
if skyrl_gym_root not in skyrl_gym_file.parents:
    raise SystemExit(
        f"Imported skyrl_gym from {skyrl_gym_file}, outside pinned source={skyrl_gym_root}"
    )
if package_version("skyrl-gym") != "0.4.0":
    raise SystemExit(
        "Pinned skyrl-gym distribution version must be 0.4.0, got "
        + package_version("skyrl-gym")
    )
print(f"skyrl_gym_import_root={skyrl_gym_file}")

try:
    from advisor_models import skyrl_compat
except Exception as exc:
    raise SystemExit(f"advisor_models.skyrl_compat import failed: {type(exc).__name__}: {exc}") from exc

print("advisor_models.skyrl_compat.import=ok")

project_modules = [
    "advisor_models.rewrite.skyrl_gym_generator",
    "advisor_models.rewrite.trainer",
    "advisor_models.rewrite.trainer_artifacts",
    "advisor_models.rewrite.runner",
    "advisor_models.rewrite.entrypoints.main_rewrite",
    "advisor_models.rewrite.entrypoints.main_standalone",
]
for module_name in project_modules:
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:
        raise SystemExit(
            f"Project SkyRL surface import failed for {module_name}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    print(f"OK {module_name} {getattr(module, '__file__', None)}")

from advisor_models.rewrite.skyrl_config import (
    RewriteSkyRLTrainConfig,
    validate_rewrite_release_contract,
)
from advisor_models.rewrite.skyrl_gym_generator import RewriteSkyRLGymGenerator
from advisor_models.rewrite.trainer import RewritePPOTrainer
from advisor_models.rewrite.trainer_artifacts import RewriteArtifactPPOTrainer
from skyrl.train.generators.skyrl_gym_generator import SkyRLGymGenerator
from skyrl.train.trainer import RayPPOTrainer
from skyrl.train.utils import validate_cfg

if not issubclass(RewriteSkyRLGymGenerator, SkyRLGymGenerator):
    raise SystemExit("Project rewrite generator is not a pinned SkyRLGymGenerator subclass")
if not issubclass(RewritePPOTrainer, RayPPOTrainer):
    raise SystemExit("Project rewrite trainer is not a pinned RayPPOTrainer subclass")
if not issubclass(RewriteArtifactPPOTrainer, RewritePPOTrainer):
    raise SystemExit("Artifact trainer is not a RewritePPOTrainer subclass")


def assert_parameter_names(project_method, upstream_method, label: str) -> None:
    project_names = tuple(inspect.signature(project_method).parameters)
    upstream_names = tuple(inspect.signature(upstream_method).parameters)
    if project_names != upstream_names:
        raise SystemExit(
            f"{label} signature drift: project={project_names}, upstream={upstream_names}"
        )


assert_parameter_names(
    RewriteSkyRLGymGenerator.generate,
    SkyRLGymGenerator.generate,
    "generator.generate",
)
assert_parameter_names(
    RewritePPOTrainer.postprocess_generator_output,
    RayPPOTrainer.postprocess_generator_output,
    "trainer.postprocess_generator_output",
)
assert_parameter_names(RewritePPOTrainer.eval, RayPPOTrainer.eval, "trainer.eval")
assert_parameter_names(
    RewritePPOTrainer.save_checkpoints,
    RayPPOTrainer.save_checkpoints,
    "trainer.save_checkpoints",
)

generator_init = inspect.signature(SkyRLGymGenerator.__init__)
if "policy_model_name" not in generator_init.parameters:
    raise SystemExit("Pinned generator constructor is missing policy_model_name")
postprocess = inspect.signature(RayPPOTrainer.postprocess_generator_output)
for name in ("metrics_generator_output", "metrics_uids"):
    if name not in postprocess.parameters:
        raise SystemExit(f"Pinned trainer postprocess signature is missing {name}")

common_overrides = [
    "trainer.logger=console",
    "trainer.strategy=fsdp",
    "trainer.policy.model.path=Qwen/Qwen3.5-0.8B",
    "trainer.policy.language_model_only=true",
    "trainer.ref.language_model_only=true",
    "trainer.train_batch_size=2",
    "trainer.policy_mini_batch_size=1",
    "trainer.micro_train_batch_size_per_gpu=1",
    "trainer.micro_forward_batch_size_per_gpu=1",
    "trainer.placement.policy_num_gpus_per_node=1",
    "trainer.placement.ref_num_gpus_per_node=1",
    "generator.n_samples_per_prompt=2",
    "generator.inference_engine.num_engines=1",
    "generator.inference_engine.tensor_parallel_size=1",
    "generator.inference_engine.language_model_only=true",
]

advisor_cfg = RewriteSkyRLTrainConfig.from_cli_overrides(
    common_overrides
    + [
        "environment.env_class=rewrite",
        "environment.skyrl_gym.rewrite.reward_mode=final_selection",
        "environment.skyrl_gym.rewrite.nli_enabled=false",
    ]
)
validate_cfg(advisor_cfg)
if advisor_cfg.environment.skyrl_gym.rewrite.reward_mode != "final_selection":
    raise SystemExit("Typed advisor config did not retain rewrite settings")

standalone_cfg = RewriteSkyRLTrainConfig.from_cli_overrides(
    common_overrides
    + [
        "environment.env_class=rewrite_standalone",
        "environment.skyrl_gym.rewrite_standalone.reward_mode=delta",
        "environment.skyrl_gym.rewrite_standalone.nli_enabled=false",
    ]
)
validate_cfg(standalone_cfg)
if standalone_cfg.environment.skyrl_gym.rewrite_standalone.reward_mode != "delta":
    raise SystemExit("Typed standalone config did not retain rewrite settings")

for unsupported_mode in (
    "generator.vision_language_generator=true",
    "generator.step_wise_trajectories=true",
):
    unsupported_cfg = RewriteSkyRLTrainConfig.from_cli_overrides(
        common_overrides + [unsupported_mode]
    )
    try:
        validate_rewrite_release_contract(unsupported_cfg)
    except ValueError:
        continue
    raise SystemExit(f"Rewrite release unexpectedly accepted mode: {unsupported_mode}")

rejected_overrides = [
    "+environment.skyrl_gym.rewrite.nli_enabled=false",
    "generator.num_inference_engines=1",
    "environment.skyrl_gym.rewrite.reward_mdoe=delta",
    "rewrite_checkpointing.metirc_name=eval/all/avg_score",
]
for bad_override in rejected_overrides:
    try:
        RewriteSkyRLTrainConfig.from_cli_overrides([bad_override])
    except ValueError:
        continue
    raise SystemExit(f"Typed config unexpectedly accepted invalid override: {bad_override}")

print("typed_config_contract=ok")
PY
