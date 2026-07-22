UV ?= uv

format:
	$(UV) run --locked ruff format

lint:
	$(UV) run --locked ruff check --fix

format-check:
	$(UV) run --locked ruff format --check .

lint-check:
	$(UV) run --locked ruff check .

test:
	$(UV) run --locked --extra local-eval pytest -q tests

manifest-check:
	$(UV) run --locked python scripts/verify_artifact_manifest.py

figures:
	$(UV) run --locked --extra figures python scripts/figures/make_nature_selection_figures.py

smoke:
	@release_smoke_dir="$$(mktemp -d /tmp/advisor-models-smoke.XXXXXX)"; \
	trap 'rm -rf "$$release_smoke_dir"' EXIT; \
	$(UV) run --locked python scripts/datasets/generate_synthetic_smoke_data.py \
		--output-dir "$$release_smoke_dir"; \
	$(UV) run --locked python -c "import advisor_models.rewrite; print('import ok')"; \
	$(UV) run --locked pytest -q tests/test_release_smoke.py

training-smoke-cpu:
	@training_smoke_dir="$$(mktemp -d /tmp/advisor-models-training-smoke.XXXXXX)"; \
	trap 'rm -rf "$$training_smoke_dir"' EXIT; \
	$(UV) run --locked python scripts/datasets/generate_synthetic_smoke_data.py \
		--output-dir "$$training_smoke_dir/data"; \
	$(UV) run --locked python scripts/smoke_training_init_cpu.py \
		--data-dir "$$training_smoke_dir/data" \
		--report-path "$$training_smoke_dir/report.json"

check: format-check manifest-check figures lint-check test smoke training-smoke-cpu

build:
	$(UV) build --python "$${UV_PYTHON:-python3}" --no-python-downloads

.PHONY: format lint format-check lint-check test manifest-check figures smoke training-smoke-cpu check build
