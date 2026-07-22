from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_cpu_training_init_smoke_reaches_environment_reward(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    report_path = tmp_path / "report.json"

    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/datasets/generate_synthetic_smoke_data.py"),
            "--output-dir",
            str(data_dir),
        ],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/smoke_training_init_cpu.py"),
            "--data-dir",
            str(data_dir),
            "--report-path",
            str(report_path),
        ],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["status"] == "ok"
    assert report["phase_reached"] == "environment_batch_reward_complete"
    assert report["batch_size"] == 2
    assert report["environment_steps"] == 2
    assert report["external_api_calls"] == 0
    assert report["policy_model_initialized"] is False
    assert report["optimizer_step_executed"] is False
    assert all(example["prompt_messages"] >= 1 for example in report["examples"])
    assert all(example["y_rew"] == 1 for example in report["examples"])
    assert all(example["reward"] == 1.0 for example in report["examples"])
