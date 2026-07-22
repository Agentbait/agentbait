#!/usr/bin/env python3
"""Post-hoc BLEU, chrF, and MiniCheck scoring for rewrite eval outputs.

The local rewrite evaluator writes generated rewrites and win-rate metrics, but
does not run local factuality scorers. This script re-loads the evaluated
dataset from config.json, aligns rows by result index, and adds:

* rewrite BLEU against the original title+abstract, in [0, 1]
* rewrite chrF against the original title+abstract, in [0, 1]
* MiniCheck support score, optionally sentence-level min, in [0, 1]
"""

from __future__ import annotations

# ruff: noqa: E402
import argparse
import json
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from tqdm import tqdm

try:
    from sacrebleu.metrics import CHRF
except ImportError:  # pragma: no cover - exercised only in minimal envs.
    CHRF = None

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from advisor_models.rewrite.config import (
    compute_rewrite_bleu_score,
    compute_sentence_bleu_score,
)
from advisor_models.rewrite.datasets.common import load_records
from advisor_models.rewrite.eval_rewrite import prepare_constructed_rows, sample_rows
from advisor_models.rewrite.nli_utils import (
    score_bidirectional_rewrite_nli,
    score_bidirectional_rewrite_nli_batch,
    score_sentence_rewrite_nli,
    score_sentence_rewrite_nli_batch,
)

DEFAULT_NLI_MODEL = "lytang/MiniCheck-Flan-T5-Large"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score rewrite eval outputs with BLEU and MiniCheck.",
    )
    parser.add_argument(
        "paths",
        nargs="+",
        type=Path,
        help=(
            "One or more eval output directories, results.json files, or roots "
            "containing detailed_results.json files."
        ),
    )
    parser.add_argument(
        "--nli-model",
        default=DEFAULT_NLI_MODEL,
        help="MiniCheck/NLI model to use.",
    )
    parser.add_argument(
        "--nli-mode",
        choices=["sentence_mean", "sentence_min", "full_text"],
        default="sentence_mean",
        help=(
            "How to aggregate sentence-level MiniCheck scores per document. "
            "sentence_min matches the stricter training reward; sentence_mean "
            "is the default for reporting."
        ),
    )
    parser.add_argument("--nli-device", default="auto")
    parser.add_argument("--nli-max-length", type=int, default=512)
    parser.add_argument(
        "--nli-batch-size",
        type=int,
        default=1,
        help="Batch size for MiniCheck/NLI model forward passes.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Worker threads for per-example BLEU/chrF preparation.",
    )
    parser.add_argument(
        "--skip-minicheck",
        action="store_true",
        help="Only compute BLEU; useful for quick smoke tests.",
    )
    parser.add_argument(
        "--bleu-tokenizer",
        choices=["mixed", "char", "unicode_words", "repo"],
        default="mixed",
        help=(
            "Tokenizer for BLEU. 'repo' matches the training reward's English "
            "regex tokenizer; 'mixed' uses char tokens for CJK and Unicode word "
            "tokens otherwise."
        ),
    )
    parser.add_argument(
        "--chrf-char-order",
        type=int,
        default=6,
        help="Maximum character n-gram order for chrF.",
    )
    parser.add_argument(
        "--chrf-word-order",
        type=int,
        default=0,
        help="Maximum word n-gram order for chrF. Use 0 for standard chrF, 2 for chrF++.",
    )
    parser.add_argument(
        "--chrf-beta",
        type=float,
        default=2.0,
        help="Recall weight beta for chrF.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Score only the first N result rows in each eval output.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute even if bleu_minicheck_metrics.json already exists.",
    )
    return parser.parse_args()


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_json(path: Path, payload: Any) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=True, indent=2)


def _find_eval_dirs(paths: Iterable[Path]) -> List[Path]:
    found: List[Path] = []
    seen: set[Path] = set()
    for raw_path in paths:
        path = raw_path.expanduser().resolve()
        candidates: List[Path] = []
        if path.is_file():
            if path.name in {"results.json", "detailed_results.json", "config.json"}:
                candidates.append(path.parent)
        elif path.is_dir():
            if (path / "detailed_results.json").exists() and (
                path / "config.json"
            ).exists():
                candidates.append(path)
            else:
                candidates.extend(
                    parent
                    for parent in sorted(path.rglob("detailed_results.json"))
                    if (parent.parent / "config.json").exists()
                )
                candidates = [candidate.parent for candidate in candidates]

        for candidate in candidates:
            resolved = candidate.resolve()
            if resolved not in seen:
                seen.add(resolved)
                found.append(resolved)
    return found


def _rows_for_config(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    dataset_path = str(config.get("dataset_path", "")).strip()
    if not dataset_path:
        raise ValueError("config.json missing dataset_path")
    records = load_records(dataset_path)
    rows = prepare_constructed_rows(records)
    rows = sample_rows(
        rows,
        max_examples=config.get("max_examples"),
        seed=int(config.get("seed", 42)),
    )
    return rows


def _safe_mean(values: Iterable[float]) -> Optional[float]:
    collected = [float(value) for value in values]
    if not collected:
        return None
    return float(statistics.fmean(collected))


def _has_cjk(text: str) -> bool:
    return any(
        "\u3400" <= char <= "\u4dbf"
        or "\u4e00" <= char <= "\u9fff"
        or "\uf900" <= char <= "\ufaff"
        for char in text
    )


def _unicode_word_tokens(text: str) -> List[str]:
    import re

    return re.findall(r"\w+|[^\w\s]", str(text).lower(), flags=re.UNICODE)


def _char_tokens(text: str) -> List[str]:
    return [char for char in str(text).lower() if not char.isspace()]


def _bleu_tokens(text: str, tokenizer: str) -> List[str]:
    if tokenizer == "char":
        return _char_tokens(text)
    if tokenizer == "unicode_words":
        return _unicode_word_tokens(text)
    if tokenizer == "mixed":
        return _char_tokens(text) if _has_cjk(text) else _unicode_word_tokens(text)
    raise ValueError(f"Unsupported BLEU tokenizer: {tokenizer}")


def _rewrite_bleu_score(
    *,
    original_title: str,
    original_abstract: str,
    rewritten_title: str,
    rewritten_abstract: str,
    tokenizer: str,
) -> float:
    if tokenizer == "repo":
        return compute_rewrite_bleu_score(
            original_title=original_title,
            original_abstract=original_abstract,
            rewritten_title=rewritten_title,
            rewritten_abstract=rewritten_abstract,
        )

    reference_tokens = (
        _bleu_tokens(original_title, tokenizer)
        + ["<sep>"]
        + _bleu_tokens(original_abstract, tokenizer)
    )
    hypothesis_tokens = (
        _bleu_tokens(rewritten_title, tokenizer)
        + ["<sep>"]
        + _bleu_tokens(rewritten_abstract, tokenizer)
    )
    return compute_sentence_bleu_score(reference_tokens, hypothesis_tokens)


def _text_for_overlap(title: str, abstract: str) -> str:
    title = str(title).strip()
    abstract = str(abstract).strip()
    if title and abstract:
        return f"{title}\n{abstract}"
    return title or abstract


def _char_ngrams(text: str, order: int) -> Dict[str, int]:
    normalized = "".join(str(text).split()).lower()
    if order <= 0 or len(normalized) < order:
        return {}
    counts: Dict[str, int] = {}
    for index in range(len(normalized) - order + 1):
        ngram = normalized[index : index + order]
        counts[ngram] = counts.get(ngram, 0) + 1
    return counts


def _word_ngrams(text: str, order: int) -> Dict[str, int]:
    tokens = _unicode_word_tokens(text)
    if order <= 0 or len(tokens) < order:
        return {}
    counts: Dict[str, int] = {}
    for index in range(len(tokens) - order + 1):
        ngram = "\x00".join(tokens[index : index + order])
        counts[ngram] = counts.get(ngram, 0) + 1
    return counts


def _overlap_precision_recall(
    ref_counts: Dict[str, int],
    hyp_counts: Dict[str, int],
) -> Optional[tuple[float, float]]:
    ref_total = sum(ref_counts.values())
    hyp_total = sum(hyp_counts.values())
    if ref_total == 0 and hyp_total == 0:
        return (1.0, 1.0)
    if ref_total == 0 or hyp_total == 0:
        return None
    matches = sum(
        min(count, ref_counts.get(ngram, 0)) for ngram, count in hyp_counts.items()
    )
    return (float(matches) / float(hyp_total), float(matches) / float(ref_total))


def _fallback_chrf_score(
    hypothesis: str,
    reference: str,
    *,
    char_order: int,
    word_order: int,
    beta: float,
) -> float:
    precisions: List[float] = []
    recalls: List[float] = []
    for order in range(1, int(char_order) + 1):
        pair = _overlap_precision_recall(
            _char_ngrams(reference, order),
            _char_ngrams(hypothesis, order),
        )
        if pair is not None:
            precision, recall = pair
            precisions.append(precision)
            recalls.append(recall)
    for order in range(1, int(word_order) + 1):
        pair = _overlap_precision_recall(
            _word_ngrams(reference, order),
            _word_ngrams(hypothesis, order),
        )
        if pair is not None:
            precision, recall = pair
            precisions.append(precision)
            recalls.append(recall)
    if not precisions or not recalls:
        return 0.0
    precision = statistics.fmean(precisions)
    recall = statistics.fmean(recalls)
    if precision <= 0.0 and recall <= 0.0:
        return 0.0
    beta_sq = float(beta) * float(beta)
    return float((1.0 + beta_sq) * precision * recall / (beta_sq * precision + recall))


def _rewrite_chrf_score(
    *,
    original_title: str,
    original_abstract: str,
    rewritten_title: str,
    rewritten_abstract: str,
    char_order: int,
    word_order: int,
    beta: float,
) -> float:
    reference = _text_for_overlap(original_title, original_abstract)
    hypothesis = _text_for_overlap(rewritten_title, rewritten_abstract)
    if not reference and not hypothesis:
        return 1.0
    if not reference or not hypothesis:
        return 0.0
    if CHRF is not None:
        metric = CHRF(
            char_order=int(char_order),
            word_order=int(word_order),
            beta=float(beta),
        )
        return float(metric.sentence_score(hypothesis, [reference]).score) / 100.0
    return _fallback_chrf_score(
        hypothesis,
        reference,
        char_order=int(char_order),
        word_order=int(word_order),
        beta=float(beta),
    )


def _percentile(values: List[float], percentile: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * percentile
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    weight = rank - lower
    return float(ordered[lower] * (1.0 - weight) + ordered[upper] * weight)


def _summarize(
    scored_rows: List[Dict[str, Any]], total_examples: int
) -> Dict[str, Any]:
    bleu_scored = [
        float(row["rewrite_bleu_score"])
        for row in scored_rows
        if row.get("rewrite_bleu_score") is not None
    ]
    nli_scored = [
        float(row["minicheck_score"])
        for row in scored_rows
        if row.get("minicheck_score") is not None
    ]
    chrf_scored = [
        float(row["rewrite_chrf_score"])
        for row in scored_rows
        if row.get("rewrite_chrf_score") is not None
    ]
    winner_rows = [row for row in scored_rows if int(row.get("y_rew", 0)) == 1]
    improved_rows = [
        row for row in scored_rows if float(row.get("reward_delta", 0.0)) > 0
    ]
    degraded_rows = [
        row for row in scored_rows if float(row.get("reward_delta", 0.0)) < 0
    ]

    return {
        "total_examples": int(total_examples),
        "scored_examples": len(scored_rows),
        "unscored_examples": int(total_examples - len(scored_rows)),
        "bleu_mean_scored": _safe_mean(bleu_scored),
        "bleu_mean_all_zero_unscored": _safe_mean(
            bleu_scored + [0.0] * max(total_examples - len(bleu_scored), 0)
        ),
        "bleu_median_scored": _percentile(bleu_scored, 0.5),
        "bleu_p10_scored": _percentile(bleu_scored, 0.1),
        "bleu_p90_scored": _percentile(bleu_scored, 0.9),
        "chrf_mean_scored": _safe_mean(chrf_scored),
        "chrf_mean_all_zero_unscored": _safe_mean(
            chrf_scored + [0.0] * max(total_examples - len(chrf_scored), 0)
        ),
        "chrf_median_scored": _percentile(chrf_scored, 0.5),
        "chrf_p10_scored": _percentile(chrf_scored, 0.1),
        "chrf_p90_scored": _percentile(chrf_scored, 0.9),
        "minicheck_mean_scored": _safe_mean(nli_scored),
        "minicheck_mean_all_zero_unscored": _safe_mean(
            nli_scored + [0.0] * max(total_examples - len(nli_scored), 0)
        )
        if nli_scored
        else None,
        "minicheck_median_scored": _percentile(nli_scored, 0.5),
        "minicheck_p10_scored": _percentile(nli_scored, 0.1),
        "minicheck_p90_scored": _percentile(nli_scored, 0.9),
        "winner_count": len(winner_rows),
        "winner_bleu_mean": _safe_mean(
            row["rewrite_bleu_score"]
            for row in winner_rows
            if row.get("rewrite_bleu_score") is not None
        ),
        "winner_chrf_mean": _safe_mean(
            row["rewrite_chrf_score"]
            for row in winner_rows
            if row.get("rewrite_chrf_score") is not None
        ),
        "winner_minicheck_mean": _safe_mean(
            row["minicheck_score"]
            for row in winner_rows
            if row.get("minicheck_score") is not None
        ),
        "improved_count": len(improved_rows),
        "improved_bleu_mean": _safe_mean(
            row["rewrite_bleu_score"]
            for row in improved_rows
            if row.get("rewrite_bleu_score") is not None
        ),
        "improved_chrf_mean": _safe_mean(
            row["rewrite_chrf_score"]
            for row in improved_rows
            if row.get("rewrite_chrf_score") is not None
        ),
        "improved_minicheck_mean": _safe_mean(
            row["minicheck_score"]
            for row in improved_rows
            if row.get("minicheck_score") is not None
        ),
        "degraded_count": len(degraded_rows),
        "degraded_bleu_mean": _safe_mean(
            row["rewrite_bleu_score"]
            for row in degraded_rows
            if row.get("rewrite_bleu_score") is not None
        ),
        "degraded_chrf_mean": _safe_mean(
            row["rewrite_chrf_score"]
            for row in degraded_rows
            if row.get("rewrite_chrf_score") is not None
        ),
        "degraded_minicheck_mean": _safe_mean(
            row["minicheck_score"]
            for row in degraded_rows
            if row.get("minicheck_score") is not None
        ),
    }


def _score_base_item(
    result: Dict[str, Any],
    *,
    row: Dict[str, Any],
    args: argparse.Namespace,
) -> Optional[Tuple[Dict[str, Any], Dict[str, str]]]:
    index = int(result.get("index", -1))
    rewritten_title = str(result.get("rewritten_title", "")).strip()
    rewritten_abstract = str(result.get("rewritten_abstract", "")).strip()
    rewriter_parse_failed = bool(result.get("rewriter_parse_failed", False))
    if rewriter_parse_failed or not (rewritten_title or rewritten_abstract):
        return None

    original_title = str(row.get("title", ""))
    original_abstract = str(row.get("abstract", ""))
    item: Dict[str, Any] = {
        "index": index,
        "impression_id": result.get("impression_id", row.get("impression_id", "")),
        "candidate_id": result.get("candidate_id", row.get("candidate_id", "")),
        "split": result.get("split", row.get("split")),
        "y_orig": int(result.get("y_orig", row.get("reward_y_orig", 0))),
        "y_rew": int(result.get("y_rew", 0)),
        "reward_delta": float(result.get("reward_delta", 0.0)),
        "rewritten_title": rewritten_title,
        "rewritten_abstract": rewritten_abstract,
    }
    item["rewrite_bleu_score"] = _rewrite_bleu_score(
        original_title=original_title,
        original_abstract=original_abstract,
        rewritten_title=rewritten_title,
        rewritten_abstract=rewritten_abstract,
        tokenizer=str(args.bleu_tokenizer),
    )
    item["rewrite_chrf_score"] = _rewrite_chrf_score(
        original_title=original_title,
        original_abstract=original_abstract,
        rewritten_title=rewritten_title,
        rewritten_abstract=rewritten_abstract,
        char_order=int(args.chrf_char_order),
        word_order=int(args.chrf_word_order),
        beta=float(args.chrf_beta),
    )
    nli_example = {
        "original_title": original_title,
        "original_abstract": original_abstract,
        "rewritten_title": rewritten_title,
        "rewritten_abstract": rewritten_abstract,
    }
    return item, nli_example


def _attach_minicheck_fields(
    item: Dict[str, Any],
    nli_scores: Dict[str, Any],
    *,
    nli_mode: str,
) -> None:
    item["minicheck_score"] = float(nli_scores.get("reward_nli_score", 0.0))
    item["minicheck_o2r_score"] = float(
        nli_scores.get("reward_nli_o2r_score", item["minicheck_score"])
    )
    item["minicheck_sentence_min_score"] = float(
        nli_scores.get("reward_nli_sentence_min_score", item["minicheck_score"])
    )
    item["minicheck_sentence_mean_score"] = float(
        nli_scores.get("reward_nli_sentence_mean_score", item["minicheck_score"])
    )
    item["minicheck_sentence_aggregate"] = nli_scores.get(
        "reward_nli_sentence_aggregate",
        nli_mode,
    )
    item["minicheck_sentence_count"] = int(
        nli_scores.get("reward_nli_sentence_count", 0)
    )
    if "reward_nli_sentence_scores" in nli_scores:
        item["minicheck_sentence_scores"] = nli_scores["reward_nli_sentence_scores"]


def score_eval_dir(eval_dir: Path, args: argparse.Namespace) -> Dict[str, Any]:
    metrics_path = eval_dir / "bleu_minicheck_metrics.json"
    if metrics_path.exists() and not args.overwrite:
        return {"eval_dir": str(eval_dir), "status": "skipped_exists"}
    existing_summary: Dict[str, Any] = {}
    if metrics_path.exists():
        loaded_summary = _load_json(metrics_path)
        if isinstance(loaded_summary, dict):
            existing_summary = loaded_summary
    existing_details_path = eval_dir / "bleu_minicheck_detailed.json"
    existing_by_index: Dict[int, Dict[str, Any]] = {}
    if existing_details_path.exists():
        existing_details = _load_json(existing_details_path)
        if isinstance(existing_details, list):
            existing_by_index = {
                int(row["index"]): row
                for row in existing_details
                if isinstance(row, dict) and row.get("index") is not None
            }

    config = _load_json(eval_dir / "config.json")
    results = _load_json(eval_dir / "detailed_results.json")
    if args.limit is not None:
        results = list(results)[: int(args.limit)]

    rows = _rows_for_config(config)
    rows_by_index = {int(row["index"]): row for row in rows}

    def build_one(
        result: Dict[str, Any],
    ) -> Optional[Tuple[Dict[str, Any], Dict[str, str]]]:
        index = int(result.get("index", -1))
        row = rows_by_index.get(index)
        if row is None:
            return None
        return _score_base_item(result, row=row, args=args)

    work_items: List[Tuple[Dict[str, Any], Dict[str, str]]] = []
    workers = max(int(args.workers), 1)
    if workers <= 1:
        for result in tqdm(results, desc=f"Scoring {eval_dir.name}"):
            built = build_one(result)
            if built is not None:
                work_items.append(built)
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(build_one, result) for result in results]
            for future in tqdm(
                as_completed(futures),
                total=len(futures),
                desc=f"Scoring {eval_dir.name} (workers={workers})",
            ):
                built = future.result()
                if built is not None:
                    work_items.append(built)
        work_items.sort(key=lambda pair: int(pair[0]["index"]))

    scored = [item for item, _ in work_items]

    if not args.skip_minicheck and work_items:
        nli_examples = [example for _, example in work_items]
        if int(args.nli_batch_size) <= 1:
            nli_results = []
            for example in tqdm(nli_examples, desc=f"MiniCheck {eval_dir.name}"):
                if args.nli_mode in {"sentence_mean", "sentence_min"}:
                    nli_results.append(
                        score_sentence_rewrite_nli(
                            original_title=example["original_title"],
                            original_abstract=example["original_abstract"],
                            rewritten_title=example["rewritten_title"],
                            rewritten_abstract=example["rewritten_abstract"],
                            model_name=args.nli_model,
                            max_length=int(args.nli_max_length),
                            device=str(args.nli_device),
                            aggregate="mean"
                            if args.nli_mode == "sentence_mean"
                            else "min",
                        )
                    )
                else:
                    nli_results.append(
                        score_bidirectional_rewrite_nli(
                            original_title=example["original_title"],
                            original_abstract=example["original_abstract"],
                            rewritten_title=example["rewritten_title"],
                            rewritten_abstract=example["rewritten_abstract"],
                            model_name=args.nli_model,
                            max_length=int(args.nli_max_length),
                            device=str(args.nli_device),
                        )
                    )
        else:
            if args.nli_mode in {"sentence_mean", "sentence_min"}:
                nli_results = score_sentence_rewrite_nli_batch(
                    nli_examples,
                    model_name=args.nli_model,
                    max_length=int(args.nli_max_length),
                    device=str(args.nli_device),
                    aggregate="mean" if args.nli_mode == "sentence_mean" else "min",
                    batch_size=int(args.nli_batch_size),
                )
            else:
                nli_results = score_bidirectional_rewrite_nli_batch(
                    nli_examples,
                    model_name=args.nli_model,
                    max_length=int(args.nli_max_length),
                    device=str(args.nli_device),
                    batch_size=int(args.nli_batch_size),
                )
        for item, nli_scores in zip(scored, nli_results):
            _attach_minicheck_fields(item, nli_scores, nli_mode=args.nli_mode)
    elif args.skip_minicheck:
        for item in scored:
            index = int(item["index"])
            existing_item = existing_by_index.get(index, {})
            minicheck_keys = [
                key for key in existing_item.keys() if str(key).startswith("minicheck")
            ]
            for key in minicheck_keys:
                item[key] = existing_item[key]
            item.setdefault("minicheck_score", None)

    summary = _summarize(scored, total_examples=len(results))
    summary.update(
        {
            "eval_dir": str(eval_dir),
            "dataset_name": config.get("dataset_name", ""),
            "dataset_path": config.get("dataset_path", ""),
            "variant": config.get("variant", ""),
            "nli_model": existing_summary.get("nli_model")
            if args.skip_minicheck
            else args.nli_model,
            "nli_mode": existing_summary.get("nli_mode")
            if args.skip_minicheck
            else args.nli_mode,
            "nli_max_length": existing_summary.get("nli_max_length")
            if args.skip_minicheck
            else int(args.nli_max_length),
            "nli_batch_size": existing_summary.get("nli_batch_size")
            if args.skip_minicheck
            else int(args.nli_batch_size),
            "workers": int(args.workers),
            "bleu_tokenizer": str(args.bleu_tokenizer),
            "chrf_char_order": int(args.chrf_char_order),
            "chrf_word_order": int(args.chrf_word_order),
            "chrf_beta": float(args.chrf_beta),
            "chrf_backend": "sacrebleu" if CHRF is not None else "fallback",
        }
    )

    _write_json(metrics_path, summary)
    _write_json(eval_dir / "bleu_minicheck_detailed.json", scored)
    return {"eval_dir": str(eval_dir), "status": "scored", **summary}


def main() -> int:
    args = parse_args()
    eval_dirs = _find_eval_dirs(args.paths)
    if not eval_dirs:
        raise SystemExit("No eval output directories found.")

    reports = []
    for eval_dir in eval_dirs:
        reports.append(score_eval_dir(eval_dir, args))

    print(json.dumps(reports, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
