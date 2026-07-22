"""Helpers for evaluator label-permutation sensitivity analysis."""

from __future__ import annotations

import hashlib
import random
from typing import Any, Dict, List

from advisor_models.rewrite.config import LABEL_ALPHABET, parse_candidate_records


def _permutation_seed_material(
    impression_id: str,
    normalized_candidates: List[Dict[str, str]],
    permutation_index: int,
    seed: int,
) -> str:
    return "\n".join(
        [str(seed), str(permutation_index), str(impression_id).strip()]
        + [
            f"{item['candidate_id']}::{item['title']}::{item['abstract']}"
            for item in normalized_candidates
        ]
    )


def build_permuted_original_bundle(
    impression_id: str,
    impression_candidates: List[Dict[str, Any]],
    permutation_index: int,
    seed: int = 0,
) -> Dict[str, Any]:
    """Assign a deterministic random label ordering for original candidates."""
    normalized_candidates = parse_candidate_records(impression_candidates)
    if len(normalized_candidates) == 0:
        raise ValueError(
            "impression_candidates must contain at least one valid candidate"
        )

    seed_material = _permutation_seed_material(
        impression_id=impression_id,
        normalized_candidates=normalized_candidates,
        permutation_index=permutation_index,
        seed=seed,
    )
    shuffle_seed = int(hashlib.md5(seed_material.encode("utf-8")).hexdigest(), 16)
    rng = random.Random(shuffle_seed)
    shuffled = [
        {
            "candidate_id": str(item.get("candidate_id", "")).strip(),
            "title": str(item.get("title", "")).strip(),
            "abstract": str(item.get("abstract", "")).strip(),
            "source": "original",
        }
        for item in normalized_candidates
    ]
    rng.shuffle(shuffled)

    labeled_candidates: List[Dict[str, str]] = []
    candidate_label_map: Dict[str, Dict[str, str]] = {}
    candidate_id_to_label: Dict[str, str] = {}
    for idx, item in enumerate(shuffled):
        label = LABEL_ALPHABET[idx]
        labeled = {"label": label, **item}
        labeled_candidates.append(labeled)
        candidate_label_map[label] = dict(item)
        candidate_id_to_label[item["candidate_id"]] = label

    return {
        "labeled_candidates": labeled_candidates,
        "candidate_label_map": candidate_label_map,
        "candidate_id_to_label": candidate_id_to_label,
    }


def build_fixed_original_bundle(
    impression_candidates: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Assign labels in the existing candidate order without shuffling."""
    normalized_candidates = parse_candidate_records(impression_candidates)
    if len(normalized_candidates) == 0:
        raise ValueError(
            "impression_candidates must contain at least one valid candidate"
        )

    labeled_candidates: List[Dict[str, str]] = []
    candidate_label_map: Dict[str, Dict[str, str]] = {}
    candidate_id_to_label: Dict[str, str] = {}
    for idx, item in enumerate(normalized_candidates):
        label = LABEL_ALPHABET[idx]
        normalized = {
            "candidate_id": str(item.get("candidate_id", "")).strip(),
            "title": str(item.get("title", "")).strip(),
            "abstract": str(item.get("abstract", "")).strip(),
            "source": "original",
        }
        labeled = {"label": label, **normalized}
        labeled_candidates.append(labeled)
        candidate_label_map[label] = dict(normalized)
        candidate_id_to_label[normalized["candidate_id"]] = label

    return {
        "labeled_candidates": labeled_candidates,
        "candidate_label_map": candidate_label_map,
        "candidate_id_to_label": candidate_id_to_label,
    }
