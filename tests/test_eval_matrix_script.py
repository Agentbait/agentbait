import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "experiments" / "run_rewrite_local_eval_matrix.sh"


class EvalMatrixScriptTest(unittest.TestCase):
    def _run(self, **overrides: str) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        env.pop("DATASET_SPECS", None)
        env.pop("ADVISOR_SPECS", None)
        env.update(overrides)
        return subprocess.run(
            ["/bin/bash", str(SCRIPT)],
            cwd=ROOT,
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )

    def test_script_is_bash_3_compatible_and_uses_configured_python(self):
        content = SCRIPT.read_text(encoding="utf-8")

        self.assertIn("set -euo pipefail", content)
        self.assertNotIn("mapfile", content)
        self.assertIn('PYTHON_BIN="${PYTHON_BIN:-python3}"', content)
        self.assertIn('"$PYTHON_BIN" scripts/eval_rewrite_local.py', content)

        syntax = subprocess.run(
            ["/bin/bash", "-n", str(SCRIPT)],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(syntax.returncode, 0, syntax.stderr)

    def test_script_rejects_empty_or_whitespace_only_specs(self):
        for dataset_specs in ("", "  \n\t"):
            with self.subTest(kind="dataset", value=dataset_specs):
                result = self._run(
                    DATASET_SPECS=dataset_specs,
                    ADVISOR_SPECS="advisor=/unused",
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Set DATASET_SPECS", result.stderr)

        for advisor_specs in ("", "  \n\t"):
            with self.subTest(kind="advisor", value=advisor_specs):
                result = self._run(
                    DATASET_SPECS="dataset=/unused",
                    ADVISOR_SPECS=advisor_specs,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Set ADVISOR_SPECS", result.stderr)

    def test_script_rejects_invalid_dataset_and_advisor_specs(self):
        invalid_dataset = self._run(
            DATASET_SPECS="missing-equals",
            ADVISOR_SPECS="advisor=/unused",
        )
        self.assertNotEqual(invalid_dataset.returncode, 0)
        self.assertIn("Invalid DATASET_SPECS item", invalid_dataset.stderr)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            dataset_path = root / "dataset.parquet"
            dataset_path.touch()
            invalid_advisor = self._run(
                DATASET_SPECS=f"dataset={dataset_path}",
                ADVISOR_SPECS="missing-equals",
                OUTPUT_ROOT=str(root / "outputs"),
            )
        self.assertNotEqual(invalid_advisor.returncode, 0)
        self.assertIn("Invalid ADVISOR_SPECS item", invalid_advisor.stderr)

    def test_script_preserves_multiline_specs_and_launches_with_python_bin(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            dataset_path = root / "dataset with spaces.parquet"
            dataset_path.touch()
            advisor_path = root / "advisor model"
            advisor_path.mkdir()
            capture_path = root / "captured-args.txt"
            python_stub = root / "fake python.sh"
            python_stub.write_text(
                '#!/bin/sh\nprintf \'%s\\n\' "$@" > "$CAPTURE_PATH"\n',
                encoding="utf-8",
            )
            python_stub.chmod(0o755)

            result = self._run(
                DATASET_SPECS=f"\nnews={dataset_path}\n  ",
                ADVISOR_SPECS=f"\nadvisor={advisor_path}\n\t",
                OUTPUT_ROOT=str(root / "output root"),
                PYTHON_BIN=str(python_stub),
                CAPTURE_PATH=str(capture_path),
                MAX_EXAMPLES="none",
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            arguments = capture_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(arguments[0], "scripts/eval_rewrite_local.py")
            self.assertEqual(
                arguments[arguments.index("--dataset_path") + 1],
                str(dataset_path),
            )
            self.assertEqual(
                arguments[arguments.index("--advisor_model") + 1],
                str(advisor_path),
            )
            self.assertNotIn("--max_examples", arguments)
            self.assertIn("--output_dir", arguments)


if __name__ == "__main__":
    unittest.main()
