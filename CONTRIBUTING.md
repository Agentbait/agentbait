# Contributing

Contributions to the maintained `advisor_models.rewrite` path are welcome.

## Development Setup

Use Python 3.12 or newer and install the locked development environment used
by CI. The local-eval extra installs CPU-capable Torch/Transformers packages;
it does not require a GPU merely to run the unit tests:

```bash
uv sync --locked --dev --extra figures --extra local-eval
```

Run the non-mutating checks before opening a pull request:

```bash
make check
```

## Pull Requests

- Keep changes focused and include tests for behavior changes.
- Do not commit datasets, checkpoints, model exports, API responses, caches, or
  experiment outputs.
- Never include credentials or machine-specific absolute paths.
- Document the source and redistribution terms for any new data or third-party
  asset.
- Keep heavy Sky-RL and CUDA dependencies outside the base repository checkout.

By contributing, you agree that your contribution will be licensed under the
Apache License 2.0 used by this repository.
