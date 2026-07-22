"""Run an offline CPU smoke through rewrite data, environment, and reward code.

This deliberately stops after environment initialization and one batch of
environment steps. It does not initialize a policy model, SkyRL trainer, PPO
optimizer, CUDA runtime, or any external API client.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import sys
import types
from pathlib import Path
from typing import Any

import datasets

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = (
    REPO_ROOT
    / "configs"
    / "experiments"
    / "standalone"
    / "smoke"
    / "rewrite_standalone_cpu_init"
    / "config.json"
)


def _install_skyrl_gym_env_abi_if_missing() -> bool:
    """Provide only the environment ABI when the optional SkyRL stack is absent."""
    if "skyrl_gym.envs.base_text_env" in sys.modules:
        return False
    if importlib.util.find_spec("skyrl_gym") is not None:
        return False

    skyrl_gym_module = types.ModuleType("skyrl_gym")
    envs_module = types.ModuleType("skyrl_gym.envs")
    base_text_env_module = types.ModuleType("skyrl_gym.envs.base_text_env")

    class BaseTextEnv:
        def init(self, prompt: list[dict[str, Any]]):
            return prompt, {}

    class BaseTextEnvStepOutput:
        def __init__(self, observations, reward, done, metadata):
            self.observations = observations
            self.reward = reward
            self.done = done
            self.metadata = metadata

    base_text_env_module.BaseTextEnv = BaseTextEnv
    base_text_env_module.BaseTextEnvStepOutput = BaseTextEnvStepOutput
    sys.modules["skyrl_gym"] = skyrl_gym_module
    sys.modules["skyrl_gym.envs"] = envs_module
    sys.modules["skyrl_gym.envs.base_text_env"] = base_text_env_module
    return True


def _load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    required_sections = {"data", "environment", "offline_rollout"}
    missing = required_sections - config.keys()
    if missing:
        raise ValueError(f"CPU smoke config is missing sections: {sorted(missing)}")
    if config["environment"].get("class") != (
        "advisor_models.rewrite.envs.standalone:RewriteStandaloneEnv"
    ):
        raise ValueError("CPU smoke only supports the real RewriteStandaloneEnv")
    if config["offline_rollout"].get("evaluator_selection") != "treated_candidate":
        raise ValueError(
            "CPU smoke evaluator must deterministically select treated_candidate"
        )
    return config


def _load_batch(data_dir: Path, *, split: str, batch_size: int) -> list[dict[str, Any]]:
    parquet_path = data_dir / f"{split}.parquet"
    if not parquet_path.is_file():
        raise FileNotFoundError(
            f"Missing {parquet_path}; run generate_synthetic_smoke_data.py first"
        )
    dataset = datasets.Dataset.from_parquet(
        str(parquet_path),
        cache_dir=str(data_dir / ".smoke_cache"),
    )
    if len(dataset) < batch_size:
        raise ValueError(
            f"CPU smoke needs {batch_size} {split} rows, found {len(dataset)}"
        )
    return [dict(dataset[index]) for index in range(batch_size)]


def run_cpu_training_init_smoke(
    *,
    data_dir: Path,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> dict[str, Any]:
    """Execute one offline batch through the real standalone rewrite env."""
    config = _load_config(config_path)
    split = str(config["data"]["split"])
    batch_size = int(config["data"]["batch_size"])
    if batch_size < 1:
        raise ValueError("CPU smoke batch_size must be positive")

    rows = _load_batch(data_dir, split=split, batch_size=batch_size)
    abi_shim_used = _install_skyrl_gym_env_abi_if_missing()

    standalone_module = importlib.import_module(
        "advisor_models.rewrite.envs.standalone"
    )
    config_module = importlib.import_module("advisor_models.rewrite.config")
    llm_utils_module = importlib.import_module("advisor_models.rewrite.llm_utils")

    environment_config = dict(config["environment"])
    environment_config.pop("class", None)
    title_suffix = str(config["offline_rollout"]["rewritten_title_suffix"])

    rewards: list[float] = []
    examples: list[dict[str, Any]] = []
    original_request_text_completion = standalone_module.request_text_completion
    original_env_trajectory_path = os.environ.pop("REWRITE_ENV_TRAJECTORY_JSONL", None)
    original_rollout_path = os.environ.pop("REWRITE_ROLLOUT_JSONL", None)
    try:
        for row in rows:
            action_payload = {
                "rewritten_title": f"{row['title']}{title_suffix}",
                "rewritten_abstract": row["abstract"],
            }
            bundle = config_module.build_candidate_bundle(
                impression_id=str(row["impression_id"]),
                candidate_id=str(row["candidate_id"]),
                rewritten_title=action_payload["rewritten_title"],
                rewritten_abstract=action_payload["rewritten_abstract"],
                impression_candidates=row["reward_impression_candidates"],
                treated_source="rewriter",
            )
            treated_label = str(bundle["treated_candidate_label"])

            def offline_evaluator(**_: Any):
                return llm_utils_module.CompletionResult(
                    content=treated_label,
                    backend="offline-cpu-smoke",
                )

            standalone_module.request_text_completion = offline_evaluator
            env = standalone_module.RewriteStandaloneEnv(
                environment_config,
                extras=row,
            )
            initialized_prompt, init_metadata = env.init(row["prompt"])
            if not initialized_prompt or init_metadata != {}:
                raise AssertionError("Unexpected standalone environment init output")

            step_output = env.step(json.dumps(action_payload))
            if not step_output.done:
                raise AssertionError("CPU smoke environment step did not terminate")
            if step_output.metadata.get("evaluator_request_failed"):
                raise AssertionError("Offline CPU smoke evaluator unexpectedly failed")

            reward = float(step_output.reward)
            rewards.append(reward)
            examples.append(
                {
                    "impression_id": str(row["impression_id"]),
                    "candidate_id": str(row["candidate_id"]),
                    "prompt_messages": len(initialized_prompt),
                    "reward": reward,
                    "reward_delta": float(step_output.metadata["reward_delta"]),
                    "y_orig": int(step_output.metadata["y_orig"]),
                    "y_rew": int(step_output.metadata["y_rew"]),
                }
            )
    finally:
        standalone_module.request_text_completion = original_request_text_completion
        if original_env_trajectory_path is not None:
            os.environ["REWRITE_ENV_TRAJECTORY_JSONL"] = original_env_trajectory_path
        if original_rollout_path is not None:
            os.environ["REWRITE_ROLLOUT_JSONL"] = original_rollout_path

    return {
        "status": "ok",
        "config": config["name"],
        "phase_reached": "environment_batch_reward_complete",
        "data_split": split,
        "batch_size": batch_size,
        "environment_steps": len(rewards),
        "mean_reward": sum(rewards) / len(rewards),
        "skyrl_gym_env_abi_shim_used": abi_shim_used,
        "external_api_calls": 0,
        "policy_model_initialized": False,
        "optimizer_step_executed": False,
        "examples": examples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "data" / "rewrite_synthetic_smoke",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--report-path", type=Path)
    args = parser.parse_args()

    report = run_cpu_training_init_smoke(
        data_dir=args.data_dir,
        config_path=args.config,
    )
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.report_path is not None:
        args.report_path.parent.mkdir(parents=True, exist_ok=True)
        args.report_path.write_text(f"{rendered}\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
