# Data

The source release does not redistribute the full research datasets. Large,
derived, translated, or evaluation datasets must be downloaded or generated
locally after reviewing their original licenses and terms of use.

Exact known derived-file sizes and SHA256 values, source links, and the limits
of the released preprocessing recipes are recorded in
[`artifacts/data_manifest.json`](../artifacts/data_manifest.json) and
[`REPRODUCIBILITY.md`](../REPRODUCIBILITY.md).

The only versioned dataset source is
`data/examples/synthetic_rewrite.jsonl`. Its titles, abstracts, identifiers,
and queries are fictional and are provided solely for smoke testing.

Generate the small training and validation parquet files locally with:

```bash
uv run python scripts/datasets/generate_synthetic_smoke_data.py
```

This writes:

```text
data/rewrite_synthetic_smoke/
├── train.parquet
└── validation.parquet
```

The generated parquet files are ignored by Git and are not intended to
reproduce reported research results.

Dataset builders can also consume appropriately licensed inputs. For example:

```bash
uv run python -m advisor_models.rewrite.datasets.advisor \
  --input_path /path/to/licensed-input.jsonl \
  --output_dir data/rewrite
```

Before sharing any derived dataset, document its source, license,
transformation procedure, and access restrictions.
