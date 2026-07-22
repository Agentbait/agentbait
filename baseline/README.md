# Baseline Outputs

Baseline evaluations use the following local layout:

```text
baseline/<dataset_name>/advisor_<advisor_model>/rewriter_<rewriter_model>/evaluator_<evaluator_model>/results.json
```

Replace `/` in model identifiers with `--` when constructing directory names.
Generated baseline outputs are intentionally ignored and are not distributed
with the source release because they can contain licensed inputs, API responses,
and machine-specific run metadata.

Example:

```bash
uv run python -m advisor_models.rewrite.eval_rewrite \
  --dataset_path /path/to/licensed-input.jsonl \
  --input_format raw \
  --advisor_model gpt-5-mini \
  --rewriter_model gpt-5-mini \
  --evaluator_model gpt-5-mini \
  --output_path baseline/example/results.json
```
