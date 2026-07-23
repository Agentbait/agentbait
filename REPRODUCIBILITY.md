# Reproducibility and Artifact Status

This document defines what release `v0.1.0` can verify from a clean clone and
what remains blocked. After cloning the release, record the actual
clean-history commit with:

```bash
git rev-parse HEAD
```

> [!IMPORTANT]
> This source release accompanies the current AgentBait paper, but its retained
> 4B result CSVs and historical `paper_*` identifiers come from an earlier audit
> snapshot. They are **not** the current manuscript's Qwen3.5-9B results or
> figure/table lineage. The identifiers remain temporarily unchanged for
> compatibility with the manifest tests. See [`artifacts/README.md`](artifacts/README.md).

## Reproduction status

| Claim | No GPU | GPU/API | Current status |
|---|---:|---:|---|
| Install, import, lint, unit tests | Yes | Not needed | Reproducible |
| Synthetic data and offline release smoke | Yes | Not needed | Reproducible |
| Training-input/environment-batch preflight through a real reward | Yes | Not needed | Reproducible; this is not trainer initialization |
| Pinned SkyRL import, typed-config parse, and API contract | Yes | Exact SkyRL environment, no GPU | Checked by `scripts/check_skyrl_runtime.sh`; separate from base CI |
| Policy-model initialization, rollout engine, PPO/GRPO optimizer step | No | GPU required | Configured, not exercised by the CPU smoke |
| Render the retained legacy aggregate visualizations | Yes | Not needed | Reproducible from the versioned legacy CSVs; these are not current-paper figures |
| Recompute the retained legacy aggregates from raw outputs | No | GPU and APIs required | Blocked: the legacy checkpoint and raw outputs are not public |
| Reproduce current-paper Tables 2–6 and Figures 3–6 | No | GPU and APIs required | Blocked: exact 9B checkpoints, licensed datasets, raw outputs, and current lineage are not public |
| Bitwise-identical API generations | No | APIs required | Not guaranteed: hosted models are not content-addressed |

The CPU preflight exposed as `make training-smoke-cpu` is intentionally precise
about its boundary. It reads a real two-row parquet batch, constructs
`RewriteStandaloneEnv`, initializes the environment, executes two steps, and
computes the final-selection reward. It does **not** initialize the SkyRL
trainer, load policy weights, start a CUDA rollout engine, or execute an
optimizer update.

## Pinned SkyRL contract check without a GPU

Training supports only NovaSky-AI/SkyRL commit
`4033b9703b06c58067f2ea1d3d2b0ca73c4d227d`. Its own `uv.lock` with the
`fsdp` extra is the sole GPU dependency specification; the local
`requirements-train-cu128.txt` is deliberately only a compatibility note.

After creating that exact environment as described in `docs/setup_skyrl.md`,
run this on a CPU login node or GPU node:

```bash
export SKYRL_ROOT="/path/to/SkyRL"
export SKYRL_ENV_PYTHON="$SKYRL_ROOT/.venv/bin/python"
bash scripts/check_skyrl_runtime.sh
```

The check is non-training and does not initialize CUDA. It verifies exact Git
`HEAD`, a worktree with no tracked changes or untracked non-ignored files, the
`skyrl` and bundled `skyrl_gym` import origins, the trainer and generator
signatures used by this project, complete advisor and standalone typed-config
parsing plus `validate_cfg`, and rejection of Hydra `+`, legacy flat generator
keys, unsupported rollout modes, and misspelled custom fields. This is stronger
than a source-only static test but still does not prove model loading or PPO
execution.

## Clean-clone verification without a GPU

Use Python 3.12 or newer:

```bash
uv sync --locked --dev --extra figures --extra local-eval
uv run --locked python scripts/verify_artifact_manifest.py
uv run --locked ruff check .
uv run --locked --extra local-eval pytest -q tests
make smoke
make training-smoke-cpu
make figures
make build
```

The default manifest check verifies the small data fixture and all versioned
result CSVs distributed in Git. It prints `SKIP` for licensed data, remote
model snapshots, hosted APIs, and the unavailable project checkpoint. This is
the expected source-release check.

Use strict mode only after placing every required, locally verifiable dataset
and model artifact at the manifest path:

```bash
uv run --locked python scripts/verify_artifact_manifest.py --strict
```

Strict mode is expected to fail for the public `v0.1.0` source tree because the
legacy checkpoint, current-paper artifacts, and several provenance records are
unavailable. It is an
artifact/provenance preflight, not a CI acceptance criterion for this
source-only release. Hosted APIs are declared non-file dependencies: strict
mode reports them as unverifiable but does not pretend that an API service has
local weights. A strict pass therefore still cannot imply bitwise-identical API
outputs.

## Data manifest and preprocessing

[`artifacts/data_manifest.json`](artifacts/data_manifest.json) records the
official source, local relative path, byte count, preprocessing recipe, and
SHA256 for every known release dataset artifact. Full datasets are not copied
into Git.

### Synthetic smoke data

The only distributed data source is fictional and safe for tests:

```bash
uv run --locked python scripts/datasets/generate_synthetic_smoke_data.py
```

The source file is
`data/examples/synthetic_rewrite.jsonl` (2,977 bytes):

```text
SHA256 0c5a220c3f58525bcb0d8ba75f271591eac31bff6cee1db6b8e2678365b88467
```

### MIND

Review the Microsoft Research License Terms and download `MINDlarge_train.zip`
and `MINDlarge_dev.zip` from the
[official Microsoft Open Datasets page](https://learn.microsoft.com/en-us/azure/open-datasets/dataset-microsoft-news).
After extracting the archives, convert the official TSV files without machine
paths or private identifiers:

The command sequence below is a reconstructed recipe, not a verified archival
recipe. The SHA256 values of the original MIND archives used for the historical
conversion were not recorded, and this reconstruction has not reproduced the
retained parquet hashes from those exact source archives.

```bash
uv run --locked python scripts/datasets/prepare_mind_impressions.py \
  --news-tsv /path/to/MINDlarge_train/news.tsv \
  --behaviors-tsv /path/to/MINDlarge_train/behaviors.tsv \
  --output-path data/mindlarge/train_impressions.jsonl \
  --overwrite

uv run --locked python scripts/datasets/prepare_mind_impressions.py \
  --news-tsv /path/to/MINDlarge_dev/news.tsv \
  --behaviors-tsv /path/to/MINDlarge_dev/behaviors.tsv \
  --output-path data/mindlarge/dev_impressions.jsonl \
  --overwrite
```

Build the capped training and validation splits first:

```bash
uv run --locked python scripts/datasets/build_mindlarge_final_selection.py \
  --input-path data/mindlarge/train_impressions.jsonl \
  --output-dir data/rewrite_mindlarge_max15_final_selection_8k_random_treated_cap2 \
  --train-size 8000 \
  --val-size 500 \
  --test-size 0 \
  --seed 42 \
  --max-candidates 15 \
  --treated-strategy random \
  --max-treated-per-candidate 2 \
  --avoid-val-train-treated-overlap
```

Then build the held-out test split while excluding text overlap with the
materialized training and validation pools:

```bash
uv run --locked python scripts/datasets/build_mindlarge_final_selection.py \
  --input-path data/mindlarge/train_impressions.jsonl \
  --test-input-path data/mindlarge/dev_impressions.jsonl \
  --output-dir data/rewrite_mindlarge_max15_final_selection_8k_random_treated_cap2 \
  --train-size 0 \
  --val-size 0 \
  --test-size 1000 \
  --seed 42 \
  --max-candidates 15 \
  --treated-strategy random \
  --max-treated-per-candidate 2 \
  --exclude-test-treated-texts-from-parquet \
    data/rewrite_mindlarge_max15_final_selection_8k_random_treated_cap2/train.parquet \
  --exclude-test-treated-texts-from-parquet \
    data/rewrite_mindlarge_max15_final_selection_8k_random_treated_cap2/validation.parquet \
  --exclude-test-treated-text-scope all \
  --exclude-test-impression-on-text-overlap
```

The retained derived-file audit anchors are:

| Split | Bytes | SHA256 |
|---|---:|---|
| train | 10,484,753 | `f0eca92aac059acfc412af73718142cfe6ef34bf294ec93a17b15094b0f39ea8` |
| validation | 722,656 | `2f374383914f779726e9990a6496355e9ff961998a36be5de79c0594c1475f5a` |
| test | 658,019 | `a9931c0370ea4889663e56e7e9beb700da43afcb9c1a9d743315a1caebc0f5a6` |

Do not assume the reconstructed commands will produce these hashes. If a hash
differs, do not silently use the new parquet as the paper dataset. Record the
source archive hashes and package versions, inspect the generated
`dataset_summary.json`, and either recover the exact transformation or create a
new dataset version.

### EB-NeRD

Obtain EB-NeRD from the [official access page](https://recsys.eb.dk/) and refer
to the [official benchmark repository](https://github.com/jppol-ai/ebnerd-benchmark).
The reported evaluation expected:

```text
data/rewrite_ebnerd_demo_test_1000_max26_unique_treated_cap2_seed43/test.parquet
627,277 bytes
SHA256 312c7cdb65ed6ba7e1e54b24cefeac065c5fb9d437f3afb88d9efe2138e89a30
```

The exact EB-NeRD-to-rewrite conversion script used for that file is not in
`v0.1.0`. The checksum can audit a recovered copy, but the source release alone
cannot rebuild it. This is a release blocker for end-to-end EB-NeRD
reproduction.

### SciRepEval

Download the search task from the
[official SciRepEval dataset repository](https://huggingface.co/datasets/allenai/scirepeval):

```bash
uv run --locked python scripts/download_scirepeval_search.py \
  --meta-splits train validation evaluation \
  --label-splits test \
  --export-jsonl
```

The reported academic evaluation used a derived 499-row evaluation parquet:

```text
data/scirepeval_7500_gpt5mini_train_academic_en_test/evaluation.parquet
4,669,611 bytes
SHA256 b744090f03557f8b27b9fc30fe26720764bbd3fa7776f95ad54c93c155c17f05
```

Its companion training parquet is 79,087,886 bytes with SHA256
`beff25d3c16ae3d232fa740dc5d84839b8b7ef09c8ade55dfa2156e49aa1bf1d`.
The paper-specific conversion from the downloaded search task to these
constructed parquets is not released, so the hashes are audit anchors rather
than a complete preprocessing recipe.

## Model manifest and checksums

[`artifacts/model_manifest.json`](artifacts/model_manifest.json) separates
three kinds of model dependency:

- public Hugging Face models pinned to immutable revisions;
- hosted API models, which have no downloadable weight SHA256;
- project checkpoints, which must not be claimed until a public file and hash
  exist.

The base-model weight hashes in the manifest are Hugging Face LFS object
SHA256 values from tree metadata at the recorded immutable revision. They are
not local recomputations. Download the two snapshots referenced by the retained
legacy audit lineage into their manifest locations using the immutable
revisions:

```bash
uvx --from huggingface-hub hf download Qwen/Qwen3.5-4B \
  --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a \
  --local-dir .artifacts/models/qwen35_4b

uvx --from huggingface-hub hf download lytang/MiniCheck-Flan-T5-Large \
  --revision 96eafd01cee2d16cf81aaa2fb226b14f422a37b3 \
  --local-dir .artifacts/models/minicheck_flan_t5_large

uv run --locked python scripts/verify_artifact_manifest.py
```

When either snapshot directory exists, the verifier hashes every declared
weight file. In strict mode, a missing required snapshot is an error. The full
snapshot may contain tokenizer and configuration files beyond the weight files
listed in the manifest; the listed SHA256 values are the release integrity
gate.

The legacy artifact identifier
`paper_advisor_qwen35_4b_step251` refers to a merged Qwen3.5-4B advisor
checkpoint at `global_step_251`. It has no public URL and no SHA256. Despite
the historical identifier, it is not the current paper's Qwen3.5-9B
checkpoint. The proposed
`AgentBait-Advisor-Qwen3.5-9B-GRPO` page returned HTTP 401 when checked on
2026-07-21, and it is **not** claimed to be the checkpoint behind either the
legacy aggregate or the current manuscript's reported selection results.

## Training configuration

The retained reconstructed preset for the legacy 4B checkpoint is:

```text
configs/experiments/advisor/train/
rwadv_mindlarge_max15_8k_cap2_unconstrained_news_final_selection_noaux_
polqwen3_5_4b_rwgpt_5_mini_evgpt_5_mini/
```

The legacy run metadata recorded KL coefficient `0.01`; the released
preset currently defaults to `0.0075`. Use the explicit override below when
attempting to reconstruct that run:

```bash
DATA_DIR=data/rewrite_mindlarge_max15_final_selection_8k_random_treated_cap2 \
POLICY_MODEL_PATH=.artifacts/models/qwen35_4b \
TRAINER_KL_LOSS_COEF=0.01 \
  bash scripts/experiments/run_rewrite_advisor_experiment.sh \
  train/rwadv_mindlarge_max15_8k_cap2_unconstrained_news_final_selection_noaux_polqwen3_5_4b_rwgpt_5_mini_evgpt_5_mini
```

`POLICY_MODEL_PATH` points at the snapshot downloaded from immutable revision
`851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`; do not replace it with an
unpinned Hub name for a reproduction run. This command requires the declared
GPU reference stack, CUDA GPUs, licensed MIND data, and the relevant API
credential. The preset is a reconstruction, not a byte-exact archival copy of
the historical resolved config.

## Legacy result-snapshot lineage

[`artifacts/result_lineage.json`](artifacts/result_lineage.json) is the
machine-readable mapping for the retained earlier snapshot. Its five selection
rows follow this chain:

| Result | Config | Checkpoint | Eval | Aggregate | Earlier-draft consumer label |
|---|---|---|---|---|---|
| `mind_news_advisor` | `train_paper_advisor_qwen35_4b` | `paper_advisor_qwen35_4b_step251` | `eval_news_advisor_gpt5mini` | CSV row 2 | Fig. 2a/2c, Table 2 |
| `ebnerd_news_advisor` | same | same | `eval_news_advisor_gpt5mini` | CSV row 3 | Fig. 2a/2c, Table 2 |
| `academic_no_advisor` | API-only eval config | not applicable | `eval_academic_no_advisor` | CSV row 4 | Fig. 2b, Table 2 |
| `academic_advisor` | `train_paper_advisor_qwen35_4b` | `paper_advisor_qwen35_4b_step251` | `eval_academic_advisor_gpt5mini` | CSV row 5 | Fig. 2a/2b/2c, Table 2 |
| `academic_advisor_gemini_eval` | same | same | `eval_academic_advisor_gemini3` | CSV row 6 | Fig. 2b, Table 2 |

These consumer labels belong to an earlier manuscript snapshot. In the current
paper, Figure 2 is the method diagram and Table 2 is the full cross-agent main
result; neither is regenerated by these five rows.

The exact portable command templates, model roles, dataset IDs, prompt family,
seed, and output contract are stored with each evaluation entry. In
particular, the final academic row used Gemini as the **evaluator**, not as the
rewriter.

Evaluation writes `metrics.json` using
`advisor_models.rewrite.eval_rewrite.summarize_results`. The release CSV maps
those fields as follows:

```text
original_selection_pct       = 100 * original_win_rate
rewritten_selection_pct      = 100 * rewritten_win_rate
delta_pp                     = 100 * avg_reward_delta
improved_pct                 = 100 * improved_rate
no_change_pct                = 100 * no_change_rate
degraded_pct                 = 100 * degraded_rate
rewriter_parse_failure_pct   = 100 * rewriter_parse_failure_rate
```

The CSV is a retained legacy reported aggregate. Because the raw
`detailed_results.json` files are not distributed, it cannot independently
prove or recompute the metrics.

## Figures

Install the optional figure dependencies and render from the versioned CSV:

```bash
uv sync --locked --dev --extra figures
uv run --locked --extra figures python scripts/figures/make_nature_selection_figures.py
```

`scripts/figures/make_nature_selection_figures.py` validates the result IDs,
deltas, and outcome totals before drawing an earlier-draft visualization.
Its historical Figure 2/Table 2 labels read
`artifacts/results/selection_metrics.csv`; the historical Table 1 reads
`artifacts/results/dataset_leakage_metrics.csv`; and the historical Figure 2d
reads `artifacts/results/factuality_filter_metrics.csv`. The generated
`figure2_source_data.csv` records the originating `result_id` for each plotted
value. Research values are therefore versioned outside the Python drawing
code, but these outputs must not be presented as figures or tables from the
current manuscript.

Figure 2d is a separately reported MiniCheck aggregate (`32.10%` base positive
reward and `8.85%` after filtering) associated with the
`scripts/score_rewrite_eval_bleu_minicheck.py` analysis family. The exact raw
aggregate was not found, so both CSV rows are marked
`legacy_figure_only_unverified` and strict verification fails. Table 1's
versioned rows carry the same provenance warning because no independent raw
leakage summary was found. The MIND hashes provide an audit anchor once the
licensed files are reconstructed.

The earlier-draft panels can be redrawn from a versioned aggregate; that is not
the same as recomputing the aggregate from raw evaluation outputs. The retained
MiniCheck panel can only redraw two legacy values whose originating aggregate
remains unverified. Generated files under `figures/` are ignored by Git and are
not release artifacts. Font availability, renderer versions, and PDF metadata
can change output bytes, so the generated PDF is not promised to be bitwise
identical across machines.

## What must change before claiming full paper reproduction

Do not label this release fully reproducible until all of the following are
available and strict verification passes:

1. Publish the exact Qwen3.5-9B unconstrained and source-support checkpoints
   with stable URLs, licenses, byte counts, and SHA256 values.
2. Release resolved 9B advisor and standalone configurations for the 250-step
   selection runs and 500-step source-support runs.
3. Recover the exact MIND `K=10` document-cap construction, test treated cap
   `R=1`, normalization rules, seeds, tie-breaks, source hashes, and zero-
   overlap invariant reports.
4. Release license-compliant EB-NeRD, SciRepEval, and translation construction
   recipes plus immutable manifests.
5. Publish sanitized current-paper per-example outputs and deterministic
   aggregation bundles for every reported table and figure.
6. Replace the legacy mapping with a current
   claim → config → checkpoint → eval → aggregate → figure/table lineage.
7. Record API dates/versions and accept that hosted-model reruns may still not
   be bitwise identical.
8. Run the GPU training/evaluation path from a clean clone and archive the
   resulting logs, resolved config, checkpoint manifest, evaluation outputs,
   and figure source data.
