#!/usr/bin/env python3
"""Verify local release artifacts against SHA256 manifests.

The default mode verifies files that are distributed in the repository and any
optional research artifacts that happen to be present locally. Missing
licensed, remote, or unavailable artifacts are reported as skips. ``--strict``
turns missing, locally verifiable artifacts marked
``required_for_full_reproduction`` and explicit provenance blockers into
errors. Declared hosted-API dependencies remain non-file dependencies: their
weights cannot be verified bit-for-bit even in strict mode.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFESTS = (
    Path("artifacts/data_manifest.json"),
    Path("artifacts/model_manifest.json"),
    Path("artifacts/result_lineage.json"),
)
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
REVISION_RE = re.compile(r"^[0-9a-f]{40}$")


class VerificationSummary:
    def __init__(self, *, verified: int = 0, skipped: int = 0, errors: int = 0) -> None:
        self.verified = verified
        self.skipped = skipped
        self.errors = errors

    def merge(self, other: "VerificationSummary") -> None:
        self.verified += other.verified
        self.skipped += other.skipped
        self.errors += other.errors


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_manifest(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError("manifest root must be a JSON object")
    if payload.get("schema_version") != 1:
        raise ValueError("schema_version must be 1")
    return payload


def _entries(payload: dict[str, Any]) -> list[dict[str, Any]]:
    manifest_type = payload.get("manifest_type")
    keys = {
        "data": "artifacts",
        "model": "models",
        "result_lineage": "release_artifacts",
    }
    key = keys.get(str(manifest_type))
    if key is None:
        raise ValueError(f"unsupported manifest_type {manifest_type!r}")
    values = payload.get(key)
    if not isinstance(values, list):
        raise ValueError(f"{key} must be a JSON list")
    if not all(isinstance(value, dict) for value in values):
        raise ValueError(f"every {key} entry must be a JSON object")
    return values


def _safe_local_path(root: Path, relative: str) -> Path:
    candidate = (root / relative).resolve()
    resolved_root = root.resolve()
    try:
        candidate.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(f"path escapes repository root: {relative}") from exc
    return candidate


def _validate_hash(value: Any, label: str, *, nullable: bool = False) -> None:
    if value is None and nullable:
        return
    if not isinstance(value, str) or not SHA256_RE.fullmatch(value):
        raise ValueError(f"{label} must be a lowercase 64-character SHA256")


def _validate_remote_metadata(entry: dict[str, Any], entry_id: str) -> None:
    status = entry.get("status")
    revision = entry.get("revision")
    if status == "external_revision_pinned":
        if not isinstance(revision, str) or not REVISION_RE.fullmatch(revision):
            raise ValueError(
                f"{entry_id}: external_revision_pinned requires a 40-hex revision"
            )
        files = entry.get("weight_files")
        if not isinstance(files, list) or not files:
            raise ValueError(
                f"{entry_id}: external_revision_pinned requires weight_files"
            )
        for index, item in enumerate(files):
            if not isinstance(item, dict) or not item.get("path"):
                raise ValueError(f"{entry_id}: weight_files[{index}] needs a path")
            _validate_hash(
                item.get("sha256"), f"{entry_id}: weight_files[{index}].sha256"
            )
        local_path = entry.get("local_path")
        if not isinstance(local_path, str) or not local_path:
            raise ValueError(
                f"{entry_id}: external_revision_pinned requires local_path"
            )


def _verify_local_file(
    *,
    entry: dict[str, Any],
    entry_id: str,
    path: Path,
) -> str | None:
    expected_hash = entry.get("sha256")
    _validate_hash(expected_hash, f"{entry_id}: sha256")
    expected_bytes = entry.get("bytes")
    if expected_bytes is not None:
        if not isinstance(expected_bytes, int) or expected_bytes < 0:
            return f"{entry_id}: bytes must be a non-negative integer"
        actual_bytes = path.stat().st_size
        if actual_bytes != expected_bytes:
            return f"{entry_id}: size mismatch (expected {expected_bytes}, got {actual_bytes})"
    actual_hash = sha256_file(path)
    if actual_hash != expected_hash:
        return (
            f"{entry_id}: SHA256 mismatch (expected {expected_hash}, got {actual_hash})"
        )
    return None


def _verify_external_snapshot(
    *,
    entry: dict[str, Any],
    entry_id: str,
    directory: Path,
    relative_directory: str,
    stream: Any,
) -> VerificationSummary:
    """Verify every declared weight file in a pinned local model snapshot."""

    summary = VerificationSummary()
    if not directory.is_dir():
        print(
            f"ERROR {entry_id}: local snapshot path is not a directory: "
            f"{relative_directory}",
            file=stream,
        )
        summary.errors += 1
        return summary

    for item in entry["weight_files"]:
        weight_relative = item["path"]
        try:
            weight_path = _safe_local_path(directory, weight_relative)
        except ValueError as exc:
            print(f"ERROR {entry_id}: {exc}", file=stream)
            summary.errors += 1
            continue
        display_path = f"{relative_directory}/{weight_relative}"
        if not weight_path.is_file():
            print(
                f"ERROR {entry_id}: weight file is missing: {display_path}", file=stream
            )
            summary.errors += 1
            continue
        actual_hash = sha256_file(weight_path)
        expected_hash = item["sha256"]
        if actual_hash != expected_hash:
            print(
                f"ERROR {entry_id}: SHA256 mismatch for {display_path} "
                f"(expected {expected_hash}, got {actual_hash})",
                file=stream,
            )
            summary.errors += 1
            continue
        print(f"VERIFIED {entry_id} {display_path}", file=stream)
        summary.verified += 1
    return summary


def _strict_blocker_reason(entry: dict[str, Any]) -> str:
    return str(entry.get("blocker") or "provenance is incomplete")


def _is_locally_verifiable(entry: dict[str, Any]) -> bool:
    """Return whether a missing entry has an integrity-checkable local target."""

    if entry.get("status") == "external_revision_pinned":
        return bool(entry.get("local_path") and entry.get("weight_files"))
    return bool(entry.get("path") and entry.get("sha256"))


def verify_manifest(
    manifest_path: Path,
    *,
    root: Path,
    strict: bool,
    stream: Any = sys.stdout,
) -> VerificationSummary:
    summary = VerificationSummary()
    try:
        payload = _load_manifest(manifest_path)
        entries = _entries(payload)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"ERROR {manifest_path}: {exc}", file=stream)
        summary.errors += 1
        return summary

    seen: set[str] = set()
    for entry in entries:
        entry_id = entry.get("id")
        if not isinstance(entry_id, str) or not entry_id:
            print(f"ERROR {manifest_path}: entry without a non-empty id", file=stream)
            summary.errors += 1
            continue
        if entry_id in seen:
            print(f"ERROR {manifest_path}: duplicate id {entry_id}", file=stream)
            summary.errors += 1
            continue
        seen.add(entry_id)

        status = entry.get("status")
        if not isinstance(status, str) or not status:
            print(f"ERROR {entry_id}: missing status", file=stream)
            summary.errors += 1
            continue
        try:
            _validate_hash(entry.get("sha256"), f"{entry_id}: sha256", nullable=True)
            _validate_remote_metadata(entry, entry_id)
        except ValueError as exc:
            print(f"ERROR {exc}", file=stream)
            summary.errors += 1
            continue

        if status == "api_service":
            note = entry.get("integrity_note") or (
                "declared hosted API dependency; provider weights are not "
                "downloadable or content-addressed"
            )
            print(
                f"SKIP {entry_id}: declared non-file API dependency; "
                f"bitwise verification is unavailable ({note})",
                file=stream,
            )
            summary.skipped += 1
            continue

        if status == "external_revision_pinned":
            relative_directory = entry["local_path"]
            try:
                local_directory = _safe_local_path(root, relative_directory)
            except ValueError as exc:
                print(f"ERROR {entry_id}: {exc}", file=stream)
                summary.errors += 1
                continue
            if local_directory.exists():
                snapshot_summary = _verify_external_snapshot(
                    entry=entry,
                    entry_id=entry_id,
                    directory=local_directory,
                    relative_directory=relative_directory,
                    stream=stream,
                )
                summary.merge(snapshot_summary)
                if strict and bool(entry.get("strict_blocker")):
                    print(
                        f"ERROR {entry_id}: strict provenance check failed "
                        f"({_strict_blocker_reason(entry)})",
                        file=stream,
                    )
                    summary.errors += 1
                continue

        relative_path = entry.get("path")
        local_path: Path | None = None
        if relative_path is not None:
            if not isinstance(relative_path, str) or not relative_path:
                print(f"ERROR {entry_id}: path must be a non-empty string", file=stream)
                summary.errors += 1
                continue
            try:
                local_path = _safe_local_path(root, relative_path)
            except ValueError as exc:
                print(f"ERROR {entry_id}: {exc}", file=stream)
                summary.errors += 1
                continue

        if local_path is not None and local_path.is_file():
            error = _verify_local_file(entry=entry, entry_id=entry_id, path=local_path)
            if error:
                print(f"ERROR {error}", file=stream)
                summary.errors += 1
            else:
                print(f"VERIFIED {entry_id} {relative_path}", file=stream)
                summary.verified += 1
                if strict and bool(entry.get("strict_blocker")):
                    print(
                        f"ERROR {entry_id}: strict provenance check failed "
                        f"({_strict_blocker_reason(entry)})",
                        file=stream,
                    )
                    summary.errors += 1
            continue

        if status == "distributed":
            print(
                f"ERROR {entry_id}: distributed file is missing: {relative_path}",
                file=stream,
            )
            summary.errors += 1
            continue

        reason = entry.get("blocker") or entry.get("integrity_note") or status
        strict_blocker = bool(entry.get("strict_blocker"))
        required_local_file = bool(
            entry.get("required_for_full_reproduction")
            and _is_locally_verifiable(entry)
        )
        if strict and (strict_blocker or required_local_file):
            print(
                f"ERROR {entry_id}: strict mode requires local verification ({reason})",
                file=stream,
            )
            summary.errors += 1
        else:
            print(f"SKIP {entry_id}: {reason}", file=stream)
            summary.skipped += 1

    return summary


def verify_manifests(
    manifest_paths: Iterable[Path],
    *,
    root: Path,
    strict: bool,
    stream: Any = sys.stdout,
) -> VerificationSummary:
    total = VerificationSummary()
    for manifest_path in manifest_paths:
        path = manifest_path if manifest_path.is_absolute() else root / manifest_path
        total.merge(verify_manifest(path, root=root, strict=strict, stream=stream))
    print(
        f"SUMMARY verified={total.verified} skipped={total.skipped} errors={total.errors}",
        file=stream,
    )
    return total


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        action="append",
        type=Path,
        default=None,
        help="Manifest path relative to --root. Repeat to verify multiple manifests.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root used to resolve artifact paths.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help=(
            "Fail when a locally verifiable artifact required for full "
            "reproduction is missing, or when an entry carries an explicit "
            "provenance blocker. Hosted APIs remain declared non-file "
            "dependencies and cannot be bitwise verified."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifests = args.manifest or list(DEFAULT_MANIFESTS)
    summary = verify_manifests(
        manifests,
        root=args.root.resolve(),
        strict=bool(args.strict),
    )
    return 1 if summary.errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
