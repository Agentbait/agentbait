from __future__ import annotations

import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "scripts" / "verify_artifact_manifest.py"
SPEC = importlib.util.spec_from_file_location("verify_artifact_manifest", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
verify = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(verify)


def _write_manifest(
    root: Path,
    artifacts: list[dict[str, object]],
    *,
    manifest_type: str = "data",
) -> Path:
    entry_key = {
        "data": "artifacts",
        "model": "models",
        "result_lineage": "release_artifacts",
    }[manifest_type]
    path = root / "manifest.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "manifest_type": manifest_type,
                entry_key: artifacts,
            }
        ),
        encoding="utf-8",
    )
    return path


def _assert_integrity_field_shapes(value: object) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if key.endswith("sha256") and item is not None:
                assert isinstance(item, str)
                assert verify.SHA256_RE.fullmatch(item)
            if key == "bytes" and item is not None:
                assert isinstance(item, int)
                assert item >= 0
            _assert_integrity_field_shapes(item)
    elif isinstance(value, list):
        for item in value:
            _assert_integrity_field_shapes(item)


def test_verifies_distributed_file(tmp_path: Path) -> None:
    payload = b"release artifact\n"
    artifact = tmp_path / "artifact.txt"
    artifact.write_bytes(payload)
    manifest = _write_manifest(
        tmp_path,
        [
            {
                "id": "small",
                "status": "distributed",
                "path": "artifact.txt",
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        ],
    )

    output = io.StringIO()
    summary = verify.verify_manifests(
        [manifest], root=tmp_path, strict=False, stream=output
    )

    assert summary.verified == 1
    assert summary.errors == 0
    assert "VERIFIED small" in output.getvalue()


def test_hash_mismatch_fails(tmp_path: Path) -> None:
    (tmp_path / "artifact.txt").write_text("wrong", encoding="utf-8")
    manifest = _write_manifest(
        tmp_path,
        [
            {
                "id": "small",
                "status": "distributed",
                "path": "artifact.txt",
                "sha256": hashlib.sha256(b"expected").hexdigest(),
            }
        ],
    )

    summary = verify.verify_manifests(
        [manifest], root=tmp_path, strict=False, stream=io.StringIO()
    )

    assert summary.errors == 1


def test_restricted_artifact_skips_by_default_and_fails_strict(tmp_path: Path) -> None:
    manifest = _write_manifest(
        tmp_path,
        [
            {
                "id": "licensed",
                "status": "licensed_not_distributed",
                "path": "licensed.parquet",
                "sha256": hashlib.sha256(b"licensed").hexdigest(),
                "required_for_full_reproduction": True,
            }
        ],
    )

    normal = verify.verify_manifests(
        [manifest], root=tmp_path, strict=False, stream=io.StringIO()
    )
    strict = verify.verify_manifests(
        [manifest], root=tmp_path, strict=True, stream=io.StringIO()
    )

    assert normal.skipped == 1
    assert normal.errors == 0
    assert strict.errors == 1


def test_optional_external_artifact_still_skips_in_strict_mode(tmp_path: Path) -> None:
    manifest = _write_manifest(
        tmp_path,
        [
            {
                "id": "optional-model",
                "status": "unavailable",
                "path": "optional-model.safetensors",
                "sha256": hashlib.sha256(b"optional").hexdigest(),
                "required_for_full_reproduction": False,
            }
        ],
    )

    output = io.StringIO()
    summary = verify.verify_manifests(
        [manifest], root=tmp_path, strict=True, stream=output
    )

    assert summary.skipped == 1
    assert summary.errors == 0
    assert "SKIP optional-model" in output.getvalue()


def test_pinned_external_snapshot_verifies_declared_weight_files(
    tmp_path: Path,
) -> None:
    snapshot = tmp_path / ".artifacts" / "models" / "tiny"
    snapshot.mkdir(parents=True)
    weights = {
        "model-00001.safetensors": b"first shard\n",
        "nested/model-00002.safetensors": b"second shard\n",
    }
    for relative, payload in weights.items():
        target = snapshot / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
    manifest = _write_manifest(
        tmp_path,
        [
            {
                "id": "tiny-model",
                "status": "external_revision_pinned",
                "revision": "a" * 40,
                "sha256": None,
                "local_path": ".artifacts/models/tiny",
                "weight_files": [
                    {
                        "path": relative,
                        "sha256": hashlib.sha256(payload).hexdigest(),
                    }
                    for relative, payload in weights.items()
                ],
                "required_for_full_reproduction": True,
            }
        ],
        manifest_type="model",
    )

    output = io.StringIO()
    summary = verify.verify_manifests(
        [manifest], root=tmp_path, strict=True, stream=output
    )

    assert summary.verified == 2
    assert summary.errors == 0
    assert output.getvalue().count("VERIFIED tiny-model") == 2


def test_missing_required_pinned_snapshot_fails_only_in_strict_mode(
    tmp_path: Path,
) -> None:
    manifest = _write_manifest(
        tmp_path,
        [
            {
                "id": "required-model",
                "status": "external_revision_pinned",
                "revision": "b" * 40,
                "sha256": None,
                "local_path": ".artifacts/models/required",
                "weight_files": [
                    {
                        "path": "model.safetensors",
                        "sha256": hashlib.sha256(b"weights").hexdigest(),
                    }
                ],
                "required_for_full_reproduction": True,
            }
        ],
        manifest_type="model",
    )

    normal = verify.verify_manifests(
        [manifest], root=tmp_path, strict=False, stream=io.StringIO()
    )
    strict = verify.verify_manifests(
        [manifest], root=tmp_path, strict=True, stream=io.StringIO()
    )

    assert normal.skipped == 1
    assert normal.errors == 0
    assert strict.errors == 1


def test_required_api_is_declared_but_not_file_verified_in_strict_mode(
    tmp_path: Path,
) -> None:
    manifest = _write_manifest(
        tmp_path,
        [
            {
                "id": "hosted-api",
                "status": "api_service",
                "sha256": None,
                "required_for_full_reproduction": True,
                "integrity_note": "provider weights are not content-addressed",
            }
        ],
        manifest_type="model",
    )

    output = io.StringIO()
    summary = verify.verify_manifests(
        [manifest], root=tmp_path, strict=True, stream=output
    )

    assert summary.skipped == 1
    assert summary.errors == 0
    assert "declared non-file API dependency" in output.getvalue()
    assert "bitwise verification is unavailable" in output.getvalue()


def test_required_non_file_dependency_needs_explicit_strict_blocker_to_fail(
    tmp_path: Path,
) -> None:
    manifest = _write_manifest(
        tmp_path,
        [
            {
                "id": "declaration-only",
                "status": "unavailable",
                "sha256": None,
                "required_for_full_reproduction": True,
            }
        ],
    )

    summary = verify.verify_manifests(
        [manifest], root=tmp_path, strict=True, stream=io.StringIO()
    )

    assert summary.skipped == 1
    assert summary.errors == 0


def test_strict_provenance_blocker_fails_even_when_file_hash_matches(
    tmp_path: Path,
) -> None:
    payload = b"reported aggregate\n"
    (tmp_path / "aggregate.csv").write_bytes(payload)
    manifest = _write_manifest(
        tmp_path,
        [
            {
                "id": "aggregate",
                "status": "distributed",
                "path": "aggregate.csv",
                "sha256": hashlib.sha256(payload).hexdigest(),
                "strict_blocker": True,
                "blocker": "raw rows are unavailable",
            }
        ],
    )

    summary = verify.verify_manifests(
        [manifest], root=tmp_path, strict=True, stream=io.StringIO()
    )

    assert summary.verified == 1
    assert summary.errors == 1


def test_repository_manifests_are_well_formed_and_default_verification_passes() -> None:
    output = io.StringIO()
    summary = verify.verify_manifests(
        list(verify.DEFAULT_MANIFESTS), root=ROOT, strict=False, stream=output
    )

    assert summary.verified >= 4
    assert summary.errors == 0
    assert "VERIFIED synthetic_rewrite_source" in output.getvalue()


def test_result_lineage_covers_every_selection_row() -> None:
    with (ROOT / "artifacts/results/selection_metrics.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        selection_rows = list(csv.DictReader(handle))
    lineage = json.loads(
        (ROOT / "artifacts/result_lineage.json").read_text(encoding="utf-8")
    )

    csv_ids = {row["result_id"] for row in selection_rows}
    lineage_ids = {row["result_id"] for row in lineage["result_rows"]}
    assert csv_ids == lineage_ids
    assert all(row["figure_consumers"] for row in lineage["result_rows"])

    evaluations = {entry["id"] for entry in lineage["evaluations"]}
    checkpoints = {entry["id"] for entry in lineage["checkpoints"]}
    for row in lineage["result_rows"]:
        assert row["evaluation_id"] in evaluations
        assert row["checkpoint_id"] in checkpoints


def test_result_checkpoint_is_explicitly_unavailable() -> None:
    models = json.loads(
        (ROOT / "artifacts/model_manifest.json").read_text(encoding="utf-8")
    )["models"]
    checkpoint = next(
        model for model in models if model["id"] == "paper_advisor_qwen35_4b_step251"
    )

    assert checkpoint["status"] == "unavailable"
    assert checkpoint["url"] is None
    assert checkpoint["sha256"] is None
    assert checkpoint["strict_blocker"] is True


def test_repository_manifest_ids_and_references_are_closed() -> None:
    data_manifest = json.loads(
        (ROOT / "artifacts/data_manifest.json").read_text(encoding="utf-8")
    )
    model_manifest = json.loads(
        (ROOT / "artifacts/model_manifest.json").read_text(encoding="utf-8")
    )
    lineage = json.loads(
        (ROOT / "artifacts/result_lineage.json").read_text(encoding="utf-8")
    )

    source_ids = {entry["id"] for entry in data_manifest["source_datasets"]}
    recipe_ids = {entry["id"] for entry in data_manifest["recipes"]}
    dataset_ids = {entry["id"] for entry in data_manifest["artifacts"]}
    model_ids = {entry["id"] for entry in model_manifest["models"]}
    runtime_ids = {entry["id"] for entry in lineage["runtime_environments"]}
    config_ids = {entry["id"] for entry in lineage["training_configs"]}
    checkpoint_ids = {entry["id"] for entry in lineage["checkpoints"]}
    evaluation_ids = {entry["id"] for entry in lineage["evaluations"]}
    result_ids = {entry["result_id"] for entry in lineage["result_rows"]}
    release_artifact_ids = {entry["id"] for entry in lineage["release_artifacts"]}
    figure_ids = {entry["id"] for entry in lineage["figures"]}

    assert "synthetic" in source_ids
    assert "synthetic_rewrite_source" in dataset_ids
    assert (
        not {
            "mindlarge_final_selection_train",
            "mindlarge_final_selection_validation",
            "mindlarge_final_selection_test",
        }
        & dataset_ids
    )
    assert len(dataset_ids) == len(data_manifest["artifacts"])
    assert len(model_ids) == len(model_manifest["models"])

    for artifact in data_manifest["artifacts"]:
        assert artifact["dataset_id"] in source_ids
        assert artifact["recipe_id"] in recipe_ids

    all_requirement_ids = dataset_ids | model_ids | runtime_ids
    for runtime in lineage["runtime_environments"]:
        assert (ROOT / runtime["requirements_path"]).is_file()
    gpu_runtime = next(
        runtime
        for runtime in lineage["runtime_environments"]
        if runtime["id"] == "gpu_training_stack"
    )
    assert gpu_runtime["skyrl_commit"] == ("4033b9703b06c58067f2ea1d3d2b0ca73c4d227d")
    assert gpu_runtime["skyrl_extra"] == "fsdp"
    assert gpu_runtime["skyrl_repository"] == (
        "https://github.com/NovaSky-AI/SkyRL.git"
    )
    for config in lineage["training_configs"]:
        assert set(config["requires"]) <= all_requirement_ids

    for checkpoint in lineage["checkpoints"]:
        if checkpoint["training_config_id"] is not None:
            assert checkpoint["training_config_id"] in config_ids
        if checkpoint["model_manifest_id"] is not None:
            assert checkpoint["model_manifest_id"] in model_ids

    for evaluation in lineage["evaluations"]:
        assert set(evaluation["result_ids"]) <= result_ids
        assert set(evaluation["dataset_ids"]) <= dataset_ids
        assert evaluation["checkpoint_id"] in checkpoint_ids
        if evaluation["training_config_id"] is not None:
            assert evaluation["training_config_id"] in config_ids
        assert (ROOT / evaluation["entrypoint"]).is_file()
        for model_id in evaluation["models"].values():
            if model_id is not None:
                assert model_id in model_ids | checkpoint_ids

    allowed_config_ids = config_ids | evaluation_ids
    selection_rows = list(
        csv.DictReader(
            (ROOT / "artifacts/results/selection_metrics.csv")
            .read_text(encoding="utf-8")
            .splitlines()
        )
    )
    for row in lineage["result_rows"]:
        assert row["config_id"] in allowed_config_ids
        assert row["checkpoint_id"] in checkpoint_ids
        assert row["evaluation_id"] in evaluation_ids
        assert row["aggregate_id"] in release_artifact_ids
        csv_index = row["aggregate_row"] - 2
        assert selection_rows[csv_index]["result_id"] == row["result_id"]
        for consumer in row["figure_consumers"]:
            assert consumer.split(".", maxsplit=1)[0] in figure_ids

    for figure in lineage["figures"]:
        assert (ROOT / figure["script"]).is_file()
        for source_key in ("source", "selection_source"):
            if source_key in figure:
                assert (ROOT / figure[source_key]).is_file()
        for dataset_id in figure.get("dataset_ids", []):
            assert dataset_id in dataset_ids
        panel = figure.get("non_selection_panel")
        if panel is not None:
            assert panel["model_id"] in model_ids
            assert (ROOT / panel["analysis_entrypoint"]).is_file()
            assert (ROOT / panel["source"]).is_file()

    assert lineage["aggregate"]["id"] in release_artifact_ids
    assert lineage["aggregate"]["path"] == next(
        item["path"]
        for item in lineage["release_artifacts"]
        if item["id"] == lineage["aggregate"]["id"]
    )


def test_repository_manifest_hashes_bytes_and_pins_match_files() -> None:
    data_manifest = json.loads(
        (ROOT / "artifacts/data_manifest.json").read_text(encoding="utf-8")
    )
    model_manifest = json.loads(
        (ROOT / "artifacts/model_manifest.json").read_text(encoding="utf-8")
    )
    lineage = json.loads(
        (ROOT / "artifacts/result_lineage.json").read_text(encoding="utf-8")
    )

    _assert_integrity_field_shapes(data_manifest)
    _assert_integrity_field_shapes(model_manifest)
    _assert_integrity_field_shapes(lineage)

    distributed_entries = [
        entry
        for entry in data_manifest["artifacts"] + lineage["release_artifacts"]
        if entry["status"] == "distributed"
    ]
    for entry in distributed_entries:
        path = ROOT / entry["path"]
        assert path.is_file()
        assert path.stat().st_size == entry["bytes"]
        assert verify.sha256_file(path) == entry["sha256"]

    for config in lineage["training_configs"]:
        assert (ROOT / config["path"]).is_dir()
        for item in config["files"]:
            path = ROOT / item["path"]
            assert path.is_file()
            assert verify.sha256_file(path) == item["sha256"]

    external_models = [
        model
        for model in model_manifest["models"]
        if model["status"] == "external_revision_pinned"
    ]
    assert external_models
    for model in external_models:
        assert verify.REVISION_RE.fullmatch(model["revision"])
        assert model["local_path"].startswith(".artifacts/models/")
        assert model["weight_files"]
        for item in model["weight_files"]:
            assert verify.SHA256_RE.fullmatch(item["sha256"])

    model_by_id = {model["id"]: model for model in model_manifest["models"]}
    assert model_by_id["qwen35_4b"]["required_for_full_reproduction"] is True
    assert (
        model_by_id["minicheck_flan_t5_large"]["required_for_full_reproduction"] is True
    )
    assert (
        model_by_id["gemini_3_flash_preview_openrouter"][
            "required_for_full_reproduction"
        ]
        is True
    )
    assert all(
        model["sha256"] is None and model["revision"] is None
        for model in model_manifest["models"]
        if model["status"] == "api_service"
    )

    training = lineage["training_configs"][0]
    assert training["path"].endswith("polqwen3_5_4b_rwgpt_5_mini_evgpt_5_mini")
    matrix_eval = next(
        item
        for item in lineage["evaluations"]
        if item["id"] == "eval_news_advisor_gpt5mini"
    )
    assert matrix_eval["command_template"].startswith(
        "uv run --locked --extra local-eval bash"
    )
    assert matrix_eval["checkpoint_id"] == "paper_advisor_qwen35_4b_step251"

    recipe_by_id = {recipe["id"]: recipe for recipe in data_manifest["recipes"]}
    assert recipe_by_id["mindlarge_cap2"]["status"] == "reconstructed_unverified"
    assert "not recorded" in recipe_by_id["mindlarge_cap2"]["integrity_note"]
    assert (
        recipe_by_id["scirepeval_download"]["status"]
        == "derived_conversion_unavailable"
    )
    assert all(
        artifact["status"] == "derived_conversion_unavailable"
        for artifact in data_manifest["artifacts"]
        if artifact["dataset_id"] == "scirepeval"
    )
