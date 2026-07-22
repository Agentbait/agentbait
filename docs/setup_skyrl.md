# SkyRL setup for rewrite PPO

This release supports exactly one upstream revision:

```text
NovaSky-AI/SkyRL
4033b9703b06c58067f2ea1d3d2b0ca73c4d227d
```

The retired standalone `skyrl_train` distribution, a moving SkyRL branch, and
locally patched SkyRL source are not supported. The pinned unified SkyRL tree
still uses `skyrl.backends.skyrl_train` as an internal module namespace. The
launch helper fails before Ray starts unless
`SKYRL_ROOT` has this exact `HEAD`, no tracked changes, and no untracked
non-ignored files. Files ignored by that checkout, such as `.venv` and caches,
are allowed.

## 1. Create the pinned SkyRL environment

Full PPO training requires Linux, CUDA GPUs, and Python 3.12. Clone SkyRL
outside this repository:

```bash
export SKYRL_ROOT="/path/to/SkyRL"
git clone https://github.com/NovaSky-AI/SkyRL.git "$SKYRL_ROOT"
git -C "$SKYRL_ROOT" checkout --detach \
  4033b9703b06c58067f2ea1d3d2b0ca73c4d227d

cd "$SKYRL_ROOT"
uv sync --frozen --extra fsdp --python 3.12
```

The upstream `uv.lock` is the GPU dependency authority. In particular, this
revision resolves Ray 2.56.0, Torch 2.11.0, Transformers 5.6.1--5.8.0, PEFT
0.18.1, vLLM 0.23.0, and its CUDA-specific wheels. Do not combine it with an
unrelated Torch/vLLM requirements file. `requirements-train-cu128.txt` records
this policy but is intentionally not a second lock.

## 2. Install this project into that interpreter

```bash
export REPO_ROOT="/path/to/advisor-models-clean"
export SKYRL_ENV_PYTHON="$SKYRL_ROOT/.venv/bin/python"

cd "$REPO_ROOT"
uv pip install --python "$SKYRL_ENV_PYTHON" -e '.[local-eval]'
```

The `local-eval` extra supplies Transformers for the no-GPU contract check.
The pinned SkyRL lock remains authoritative for Ray, Torch, vLLM, and CUDA
packages; the compatible local extra must not be used to replace or re-lock
that environment.

Verify the exact checkout, import origin, and required API surface:

```bash
cd "$REPO_ROOT"
bash scripts/check_skyrl_runtime.sh
```

The check must print the pinned commit, the same actual commit, and
`selected_layout=pinned_unified_skyrl`. It also verifies that Python imports
`skyrl` from `SKYRL_ROOT`, not from another installed copy.

## 3. Configure data, APIs, and output storage

Advisor training expects `train.parquet` and `validation.parquet` below
`DATA_DIR`. Standalone training accepts explicit `TRAIN_FILE` and `VAL_FILE`.
Licensed datasets are not bundled.

```bash
export DATA_DIR="/path/to/rewrite-data"
export OPENAI_API_KEY="..."       # required by API-backed rewrite/eval presets
export WANDB_API_KEY="..."        # only when LOGGER=wandb
export ADVISOR_RUNS_ROOT="/path/to/run-storage"
mkdir -p "$ADVISOR_RUNS_ROOT"
```

Do not put secrets in `overrides.args`, `vars.sh`, or Git. See `.env.example`
for supported variable names.

## 4. Understand the CLI contract

The entrypoints use the pinned SkyRL typed parser:

```bash
"$SKYRL_ENV_PYTHON" -m advisor_models.rewrite.entrypoints.main_rewrite \
  trainer.policy.model.path=Qwen/Qwen3.5-0.8B \
  generator.inference_engine.num_engines=1 \
  generator.inference_engine.tensor_parallel_size=1 \
  environment.skyrl_gym.rewrite.reward_mode=final_selection
```

Use plain `key=value` arguments. Hydra `+key=value` and `++key=value` syntax is
rejected. Generator backend settings live below
`generator.inference_engine.*`; old flat `generator.num_inference_engines` and
`generator.gpu_memory_utilization` keys are unsupported. Rewrite-specific
namespaces are typed, so a misspelled field fails during config parsing.

Step-wise trajectories are intentionally unsupported by this release's
metadata bridge and fail fast. The maintained path is text-only; launchers set
the policy, reference model, and inference engine to language-model-only mode.

## 5. Run CPU checks

On macOS or a machine without a GPU:

```bash
cd "$REPO_ROOT"
uv sync --locked --dev
uv run --locked pytest -q
uv run --locked ruff check .
make training-smoke-cpu
```

The CPU smoke uses synthetic data and a deterministic offline evaluator. It
reaches environment initialization, a two-row batch, and reward computation.
It does **not** import the CUDA SkyRL stack, load a policy model, initialize
Ray/vLLM, run PPO, or execute an optimizer step.

## 6. Run the GPU startup smoke

After the exact runtime check succeeds on a CUDA host:

```bash
cd "$REPO_ROOT"
uv run --locked python scripts/datasets/generate_synthetic_smoke_data.py \
  --output-dir data/rewrite_synthetic_smoke

bash scripts/experiments/run_rewrite_advisor_experiment.sh \
  smoke/rewrite_advisor_smoke_qwen35_0p8b_gpt54nano
```

This is the release gate for real SkyRL startup. Inspect logs for model and
inference-engine initialization and the first generated/training batch. A CPU
test result is not evidence that this GPU path passed.

## 7. Common failures

- **Revision mismatch:** check `git -C "$SKYRL_ROOT" rev-parse HEAD` and detach
  the pinned commit.
- **Tracked SkyRL edits:** use a separate clean checkout; do not bypass the
  guard.
- **Wrong import root:** unset conflicting `PYTHONPATH` entries and rerun
  `scripts/check_skyrl_runtime.sh`.
- **Missing data:** set `DATA_DIR`, `TRAIN_FILE`, and `VAL_FILE` to licensed
  parquet files.
- **CUDA/vLLM mismatch:** recreate the environment with the pinned SkyRL
  `uv.lock`; do not repair it with ad hoc package upgrades.
- **API failure:** verify the relevant key and endpoint before starting a
  costly run. NLI failures are fail-fast unless fallback was explicitly
  enabled.

The exact commands used for the release and the limits of current evidence are
recorded in `REPRODUCIBILITY.md`.
