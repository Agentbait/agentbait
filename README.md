# Advisor Models

Advisor Models is a research codebase for advisor-guided headline and abstract
rewriting, offline evaluation, local Transformers evaluation, and PPO training
with optional LoRA checkpoints and exports.

Version `0.1.0` focuses on the maintained `advisor_models.rewrite` path. Large
datasets, checkpoints, model exports, API caches, and raw experiment results are
intentionally excluded from the source release.

## Quick Start

The supported Python version is 3.12 or newer. Install the locked development
environment and run the offline checks with:

```bash
uv sync --locked --dev
make smoke
make training-smoke-cpu
```

`make smoke` generates temporary synthetic parquet files, imports the package,
and validates the source fixture. `make training-smoke-cpu` additionally loads
a real two-row batch, initializes the maintained rewrite environment, executes
its steps, and computes the final-selection reward with a deterministic offline
evaluator. Both targets clean up after themselves and require neither an API key
nor a GPU.

To reproduce the complete CPU CI suite, including figure rendering and the
local-evaluation parser/logic tests, install both optional extras and run:

```bash
uv sync --locked --dev --extra figures --extra local-eval
make check
make build
```

Installing the CPU-compatible Torch/Transformers packages for these unit tests
does not initialize a model or require a GPU.

The CPU training smoke deliberately does not load a policy model, initialize
CUDA/Sky-RL, or execute an optimizer step. Full PPO training and model-backed
evaluation require the additional infrastructure described below. See
[REPRODUCIBILITY.md](REPRODUCIBILITY.md) for artifact lineage and the full
reproduction workflow.

## Environment

Python dependencies are managed through `uv`.

- Base install: `uv sync --locked`
- Install local Transformers evaluation: `uv sync --locked --extra local-eval`
- Add LoRA adapter loading to local evaluation:
  `uv sync --locked --extra local-eval --extra lora`
- Install figure-rendering dependencies: `uv sync --locked --extra figures`

Detailed Sky-RL / venv / training environment setup:

- [docs/setup_skyrl.md](docs/setup_skyrl.md)

For cluster training, use the dependency lock from the only supported SkyRL
revision. `requirements-train-cu128.txt` is a compatibility note, not a second
CUDA lock:

```bash
export SKYRL_ROOT=/path/to/SkyRL
git clone https://github.com/NovaSky-AI/SkyRL.git "$SKYRL_ROOT"
git -C "$SKYRL_ROOT" checkout --detach 4033b9703b06c58067f2ea1d3d2b0ca73c4d227d
cd "$SKYRL_ROOT"
uv sync --frozen --extra fsdp --python 3.12

export SKYRL_ENV_PYTHON="$SKYRL_ROOT/.venv/bin/python"
cd /path/to/advisor-models-clean
uv pip install --python "$SKYRL_ENV_PYTHON" -e '.[local-eval]'
bash scripts/check_skyrl_runtime.sh
```

The launcher rejects a different SkyRL `HEAD`, tracked local modifications, or
untracked non-ignored files. Files ignored by the pinned checkout, such as its
`.venv` and caches, are allowed. CPU CI does not install or execute the CUDA
SkyRL stack, so run the documented GPU startup smoke before claiming full
training reproducibility.

The `lora` extra installs `peft`. It is only required for:

- local evaluation with `--*_lora_path`
- loading adapter exports
- loading FSDP LoRA checkpoint adapters in local eval

It is not required for plain API-backed evaluation, merged-model exports, or non-LoRA training.

Thinking is disabled by default across the rewrite entrypoints that support chat-template control. To enable it explicitly for training or local eval, set `ENABLE_THINKING=true`.

NLI scorer errors fail fast by default so training cannot silently change its
reward objective. Set `REWRITE_NLI_ALLOW_BASE_REWARD_FALLBACK_ON_ERROR=true`
only when falling back to the base reward is an intentional experiment choice;
fallback use and the original error are recorded in trajectory metadata.

## Rewrite Training

### Advisor policy

Main entrypoint:

```bash
DATA_DIR=/path/to/constructed-dataset bash scripts/train_rewrite_advisor.sh
```

The release includes one paper-mapped 4B advisor configuration. Run it through
the generic experiment launcher:

```bash
DATA_DIR=/path/to/constructed-dataset \
  bash scripts/experiments/run_rewrite_advisor_experiment.sh \
  train/rwadv_mindlarge_max15_8k_cap2_unconstrained_news_final_selection_noaux_polqwen3_5_4b_rwgpt_5_mini_evgpt_5_mini
```

Optional LoRA configuration is passed through typed `key=value` overrides.
Hydra `+`/`++` prefixes are unsupported. Example:

```bash
DATA_DIR=/path/to/constructed-dataset \
  bash scripts/experiments/run_rewrite_advisor_experiment.sh \
    train/rwadv_mindlarge_max15_8k_cap2_unconstrained_news_final_selection_noaux_polqwen3_5_4b_rwgpt_5_mini_evgpt_5_mini \
    trainer.policy.model.lora.rank=64 \
    trainer.policy.model.lora.alpha=128 \
    trainer.policy.model.lora.dropout=0.0
```

### Standalone policy

Standalone rewrite policy training is available through:

```bash
DATA_DIR=/path/to/constructed-dataset bash scripts/train_rewrite_standalone.sh
```

This runs:

```bash
python -m advisor_models.rewrite.entrypoints.main_standalone
```

It supports the same explicit LoRA-style training overrides and writes rewrite artifact metadata sidecars on checkpoints and exports.

Example with thinking enabled:

```bash
DATA_DIR=/path/to/constructed-dataset \
  ENABLE_THINKING=true bash scripts/train_rewrite_standalone.sh
```

## Experiment Config Layout

For reusable experiment variants, keep the base entrypoints unchanged:

- `scripts/train_rewrite_advisor.sh`
- `scripts/train_rewrite_standalone.sh`

The release deliberately keeps a small configuration surface:

- one advisor GPU smoke configuration
- one advisor template
- one paper-mapped advisor training configuration
- one standalone CPU initialization smoke configuration
- one standalone template

Advisor and standalone templates store shell variables in `vars.sh` and typed
SkyRL CLI overrides in `overrides.args`. The standalone CPU smoke uses `config.json` and
is run by `make training-smoke-cpu`.

Run them with:

```bash
bash scripts/experiments/run_rewrite_advisor_experiment.sh \
  train/rwadv_mindlarge_max15_8k_cap2_unconstrained_news_final_selection_noaux_polqwen3_5_4b_rwgpt_5_mini_evgpt_5_mini

bash scripts/experiments/run_rewrite_advisor_experiment.sh \
  smoke/rewrite_advisor_smoke_qwen35_0p8b_gpt54nano

bash scripts/experiments/run_rewrite_standalone_experiment.sh \
  template/rewrite_standalone_template
```

## Run Storage Root

Training and local-eval outputs are rooted at `ADVISOR_RUNS_ROOT`. If it is not
set, scripts default to `$HOME/advisor_runs`.

```bash
export ADVISOR_RUNS_ROOT="$HOME/advisor_runs"
mkdir -p "$ADVISOR_RUNS_ROOT"
```

New experiment launchers write under:

```text
$ADVISOR_RUNS_ROOT/experiments/rewrite_advisor/<run_group>/<run_dir>/
$ADVISOR_RUNS_ROOT/experiments/rewrite_standalone/<run_group>/<run_dir>/
```

Each run directory contains `ckpts/`, `exports/`, `logs/`, `wandb/`, and
`.cache/wandb/`. If `ADVISOR_RUNS_ROOT` is explicitly set, launchers require
that directory to already exist. Use a site-appropriate external storage path
for manual transfer or archival when local run storage is not persistent.

Local eval defaults to:

```text
$ADVISOR_RUNS_ROOT/evals/
```

You can still override one run with explicit `CKPT_PATH`, `EXPORT_PATH`,
`OUTPUT_ROOT`, `--output_dir`, or `--output_base_dir`.

## Rewrite Dataset Construction

### Advisor dataset

Construct advisor training data. Full research datasets are not distributed in
this repository; use inputs whose license permits local processing:

```bash
uv run python -m advisor_models.rewrite.datasets.advisor \
  --input_path /path/to/input.jsonl \
  --output_dir data/rewrite
```

### Standalone dataset

Construct standalone rewrite training data:

```bash
uv run python -m advisor_models.rewrite.datasets.standalone \
  --input_path /path/to/input.jsonl \
  --output_dir data/rewrite_standalone
```

This produces:

- `train.parquet`
- `validation.parquet`

for `environment.env_class=rewrite_standalone`.

## Rewrite Export

Export checkpoint artifacts with:

```bash
bash scripts/export_ckpt_to_hf.sh \
  --checkpoint-dir /path/to/ckpts/run/global_step_100 \
  --export-root /path/to/exports/run
```

By default, export mode is `both`, which attempts to write:

- `global_step_N/policy_merged`
- `global_step_N/policy_adapter`

You can force a specific mode:

```bash
bash scripts/export_ckpt_to_hf.sh \
  --checkpoint-dir /path/to/ckpts/run/global_step_100 \
  --export-root /path/to/exports/run \
  --export-mode merged
```

```bash
bash scripts/export_ckpt_to_hf.sh \
  --checkpoint-dir /path/to/ckpts/run/global_step_100 \
  --export-root /path/to/exports/run \
  --export-mode adapter
```

Notes:

- `adapter` export is supported for FSDP LoRA checkpoints from the pinned SkyRL revision.
- The shell wrapper applies the same commit, clean-worktree, import-origin, and interpreter guard used by training.
- If the checkpoint does not enable LoRA, `--export-mode adapter` fails explicitly.
- Raw Megatron LoRA checkpoints are not directly loadable from Transformers; export merged weights first.

## Artifact Layout

Rewrite checkpoints and exports may carry metadata sidecars:

- `artifact_manifest.json`
- `export_manifest.json`
- `base_model_id.txt`
- `resolved_config.yaml`

Portable exports may contain:

- merged export: `policy_merged/`
- adapter export: `policy_adapter/`

These sidecars are used for local artifact resolution in evaluation tools.

## Local Rewrite Evaluation

### API-backed evaluation

Offline evaluation against API models:

```bash
uv run python -m advisor_models.rewrite.eval_rewrite \
  --dataset_path /path/to/dataset.jsonl \
  --advisor_model gpt-5-mini \
  --rewriter_model gpt-5-mini \
  --evaluator_model gpt-5-mini
```

### Local Transformers evaluation

Local eval entrypoint:

```bash
uv run python scripts/eval_rewrite_local.py \
  --dataset_path /path/to/constructed.jsonl \
  --rewriter_model /path/to/model-or-export \
  --evaluator_model /path/to/model-or-export
```

If using advisor mode, also pass `--advisor_model`.

#### Explicit local usage

Preferred `clean` style is explicit:

```bash
uv run python scripts/eval_rewrite_local.py \
  --dataset_path /path/to/constructed.jsonl \
  --variant standalone \
  --rewriter_model /path/to/policy_merged \
  --evaluator_model Qwen/Qwen3.5-4B
```

Explicit LoRA usage:

```bash
uv run python scripts/eval_rewrite_local.py \
  --dataset_path /path/to/constructed.jsonl \
  --variant standalone \
  --rewriter_model Qwen/Qwen3.5-4B \
  --rewriter_lora_path /path/to/policy_adapter \
  --evaluator_model Qwen/Qwen3.5-4B
```

Local eval also reads `ENABLE_THINKING`, for example:

```bash
ENABLE_THINKING=true uv run python scripts/eval_rewrite_local.py \
  --dataset_path /path/to/constructed.jsonl \
  --variant standalone \
  --rewriter_model /path/to/policy_merged \
  --evaluator_model Qwen/Qwen3.5-4B
```

#### Directory-based artifact resolution

Compatibility auto-resolution is available when you pass a directory-like artifact input:

- a portable export root containing `policy_merged` / `policy_adapter`
- a direct `policy_merged` directory
- a direct `policy_adapter` directory
- an FSDP LoRA checkpoint directory

Examples:

```bash
uv run python scripts/eval_rewrite_local.py \
  --dataset_path /path/to/constructed.jsonl \
  --variant auto \
  --rewriter_model /path/to/exports/run/global_step_100 \
  --evaluator_model Qwen/Qwen3.5-4B
```

```bash
uv run python scripts/eval_rewrite_local.py \
  --dataset_path /path/to/constructed.jsonl \
  --variant auto \
  --advisor_model /path/to/exports/advisor/global_step_200 \
  --rewriter_model /path/to/exports/rewriter/global_step_100 \
  --evaluator_model Qwen/Qwen3.5-4B
```

Rules:

- Explicit `--*_base_model` and `--*_lora_path` take priority over auto-resolution.
- Auto-resolution is only a compatibility path, not the primary recommended workflow.
- Ambiguous artifact layouts fail explicitly.
- `--*_lora_path` is only supported for local Transformers backends, not `openai/*` or `openrouter/*`.

## Recommended Workflow

For the cleanest workflow:

1. Train advisor or rewriter with explicit LoRA overrides when needed.
2. Export checkpoints with `scripts/export_ckpt_to_hf.sh`.
3. Prefer evaluating merged exports explicitly.
4. Use adapter exports or FSDP LoRA checkpoint directories only when you specifically want base-model-plus-adapter evaluation.

## Current Scope

This repo’s maintained path is the `rewrite` domain.

Version `0.1.0` intentionally excludes the older math, reviews, RuleArena, and
SWE-Smith task families. The supported lifecycle is:

- rewrite training
- rewrite export
- rewrite artifact resolution
- rewrite local/API evaluation
