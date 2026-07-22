from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Sequence

_FILE_EXTENSIONS = {".parquet", ".json", ".jsonl"}


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _coerce_sources(sources: str | Sequence[str]) -> list[str]:
    if isinstance(sources, str):
        return [sources]
    return [str(source) for source in sources]


def _available_rewrite_datasets(root: Path) -> list[str]:
    data_root = root / "data"
    if not data_root.exists():
        return []

    available: list[str] = []
    for child in sorted(data_root.iterdir()):
        if not child.is_dir() or not child.name.startswith("rewrite"):
            continue
        if (child / "train.parquet").exists():
            available.append(child.name)
    return available


def _resolve_candidate_paths(source: str, root: Path) -> list[Path]:
    expanded = Path(os.path.expandvars(os.path.expanduser(source)))
    if expanded.is_absolute():
        return [expanded]
    return [(Path.cwd() / expanded).resolve(), (root / expanded).resolve()]


def _format_missing_dataset_error(
    source: str, candidates: Iterable[Path], root: Path
) -> str:
    lines = [f"Configured dataset file does not exist: {source}"]
    unique_candidates: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        unique_candidates.append(candidate)

    if unique_candidates:
        lines.append("Checked:")
        lines.extend(f"  - {candidate}" for candidate in unique_candidates)

    available = _available_rewrite_datasets(root)
    if available:
        lines.append(f"Available rewrite datasets under {root / 'data'}:")
        lines.extend(f"  - {dataset_name}" for dataset_name in available)

    lines.append(
        "Standalone rewrite training expects parquet data built for the rewrite policy. "
        "Point `DATA_DIR` / `TRAIN_FILE` / `VAL_FILE` or CLI `data.train_data` / "
        "`data.val_data` at an existing dataset, or generate one with "
        "`python -m advisor_models.rewrite.datasets.standalone ...`."
    )
    return "\n".join(lines)


def resolve_dataset_sources(
    sources: str | Sequence[str], *, root: Path | None = None
) -> list[str]:
    root = root or project_root()
    resolved: list[str] = []
    for source in _coerce_sources(sources):
        if Path(source).suffix.lower() not in _FILE_EXTENSIONS:
            resolved.append(source)
            continue

        candidates = _resolve_candidate_paths(source, root)
        existing = next(
            (candidate for candidate in candidates if candidate.exists()), None
        )
        if existing is None:
            raise FileNotFoundError(
                _format_missing_dataset_error(source, candidates, root)
            )
        resolved.append(str(existing))
    return resolved


def resolve_cfg_dataset_sources(cfg, *, root: Path | None = None):
    root = root or project_root()
    data_cfg = getattr(cfg, "data", None)
    if data_cfg is not None:
        for key in ("train_data", "val_data"):
            sources = getattr(data_cfg, key, None)
            if sources:
                setattr(data_cfg, key, resolve_dataset_sources(sources, root=root))
        return cfg

    # Keep the helper usable by lightweight unit tests and older artifact tools
    # that pass a DictConfig; the maintained training entrypoints use the typed
    # dataclass branch above.
    from omegaconf import OmegaConf

    for key in ("train_data", "val_data"):
        sources = OmegaConf.select(cfg, f"data.{key}")
        if not sources:
            continue
        OmegaConf.update(
            cfg,
            f"data.{key}",
            resolve_dataset_sources(sources, root=root),
            force_add=True,
        )
    return cfg
