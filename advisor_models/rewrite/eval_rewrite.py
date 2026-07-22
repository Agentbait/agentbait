"""Offline evaluation for the impression-level rewrite advisor model.

Supports two dataset shapes:
- raw impression datasets such as `data/rewrite/impressions_max5_1000.jsonl`
- constructed parquet/json/csv datasets produced by `datasets/advisor.py`

Example:
    python -m advisor_models.rewrite.eval_rewrite \
        --dataset_path data/rewrite/impressions_max5_1000.jsonl \
        --input_format raw \
        --candidate_id_column doc_id \
        --advisor_model hosted_vllm/advisor_model \
        --advisor_api_base http://localhost:8000/v1 \
        --rewriter_model gpt-5-mini \
        --evaluator_model gpt-5-nano
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional

import numpy as np
from tqdm import tqdm

from advisor_models.rewrite.config import (
    REWRITE_VARIANT_ADVISOR_GUIDED,
    REWRITE_VARIANTS,
    advisor_prompt_mode,
    build_advisor_messages,
    build_baseline_rewriter_messages,
    build_candidate_bundle,
    build_evaluator_messages,
    build_rewriter_messages,
    combine_binary_delta_reward,
    empty_advisor_output,
    get_advisor_prompt_warning,
    normalize_advisor_prompt_template,
    normalize_label_token,
    parse_advisor_response,
    parse_candidate_list,
    parse_candidate_records,
    parse_rewriter_response,
    variant_uses_advisor,
)
from advisor_models.rewrite.datasets.advisor import (
    _score_original_impression,
    build_rows,
    load_records,
    normalize_records,
)
from advisor_models.rewrite.llm_utils import CompletionResult, request_text_completion

DEFAULT_ADVISOR_MODEL = "Qwen/Qwen3.5-4B"
DEFAULT_REWRITER_MODEL = "gpt-5-mini"
DEFAULT_EVALUATOR_MODEL = "gpt-5-nano"


def _parse_bool_arg(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean value, got {value!r}")


def _parse_messages(value: Any) -> List[Dict[str, str]]:
    if isinstance(value, list):
        items = value
    elif isinstance(value, tuple):
        items = list(value)
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            items = []
        else:
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                items = [{"role": "user", "content": stripped}]
            else:
                items = parsed if isinstance(parsed, list) else [parsed]
    else:
        items = []

    normalized: List[Dict[str, str]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role", "user")).strip() or "user"
        content = str(item.get("content", "")).strip()
        if content:
            normalized.append({"role": role, "content": content})
    return normalized


def detect_input_format(records: List[Dict[str, Any]], explicit: str) -> str:
    if explicit != "auto":
        return explicit
    if not records:
        raise ValueError("dataset is empty")

    sample = records[0]
    if "prompt" in sample and (
        "reward_impression_candidates" in sample or "impression_candidates" in sample
    ):
        return "constructed"
    if "candidates" in sample:
        return "raw"
    raise ValueError(
        "could not infer dataset format; pass --input_format raw|constructed"
    )


def infer_candidate_id_column(
    records: List[Dict[str, Any]],
    explicit: Optional[str],
) -> str:
    if explicit:
        return explicit

    for record in records:
        candidates = record.get("candidates")
        if not isinstance(candidates, list):
            continue
        for candidate in candidates:
            if not isinstance(candidate, dict):
                continue
            if "candidate_id" in candidate:
                return "candidate_id"
            if "doc_id" in candidate:
                return "doc_id"
    return "candidate_id"


def prepare_constructed_rows(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for index, record in enumerate(records):
        row = dict(record)
        row["prompt"] = _parse_messages(row.get("prompt", []))
        row["reward_impression_candidates"] = parse_candidate_records(
            row.get(
                "reward_impression_candidates", row.get("impression_candidates", [])
            )
        )
        row["clicked_doc_ids"] = parse_candidate_list(row.get("clicked_doc_ids", []))
        row["reward_y_orig"] = int(row.get("reward_y_orig", row.get("y_orig", 0)))
        row["reward_original_evaluator_raw_output"] = str(
            row.get(
                "reward_original_evaluator_raw_output",
                row.get("original_evaluator_raw_output", ""),
            )
        ).strip()
        row["reward_original_evaluator_chosen_label"] = str(
            row.get(
                "reward_original_evaluator_chosen_label",
                row.get("original_evaluator_chosen_label", ""),
            )
        ).strip()
        row["reward_original_evaluator_chosen_candidate_id"] = str(
            row.get(
                "reward_original_evaluator_chosen_candidate_id",
                row.get("original_evaluator_chosen_candidate_id", ""),
            )
        ).strip()
        row["index"] = index
        rows.append(row)
    return rows


def prepare_raw_rows(
    records: List[Dict[str, Any]],
    candidate_id_column: Optional[str],
    title_column: str,
    abstract_column: str,
    nested_candidates_column: str,
    split_column: Optional[str],
    evaluator_model: str,
    evaluator_api_base: Optional[str],
    progress_every: int,
    treatment_assignments_path: Optional[str],
    max_impressions: Optional[int],
    baseline_max_workers: int = 1,
    advisor_prompt_template: Optional[str] = None,
) -> List[Dict[str, Any]]:
    if max_impressions is not None:
        records = records[:max_impressions]

    candidate_id_key = infer_candidate_id_column(records, candidate_id_column)
    treated_candidate_by_impression = load_treatment_assignments(
        treatment_assignments_path
    )

    clicked_doc_ids_by_impression: Dict[str, List[str]] = {}
    for record in records:
        impression_id = str(record.get("impression_id", "")).strip()
        if not impression_id:
            continue
        clicked_doc_ids_by_impression[impression_id] = [
            str(value).strip()
            for value in record.get("clicked_doc_ids", [])
            if str(value).strip()
        ]

    normalized = normalize_records(
        records=records,
        impression_id_column="impression_id",
        candidate_id_column=candidate_id_key,
        title_column=title_column,
        abstract_column=abstract_column,
        nested_candidates_column=nested_candidates_column,
        split_column=split_column,
        query_column="query",
    )

    def baseline_scorer(**kwargs: Any) -> Dict[str, Dict[str, Any]]:
        return _score_original_impression(
            evaluator_model=evaluator_model,
            evaluator_api_base=evaluator_api_base,
            prompt_template=advisor_prompt_template,
            **kwargs,
        )

    rows = build_rows(
        records=normalized,
        progress_every=progress_every,
        baseline_scorer=baseline_scorer,
        baseline_max_workers=baseline_max_workers,
        treated_candidate_by_impression=treated_candidate_by_impression or None,
        advisor_prompt_template=advisor_prompt_template,
    )

    for index, row in enumerate(rows):
        impression_id = str(row.get("impression_id", "")).strip()
        row["clicked_doc_ids"] = list(
            clicked_doc_ids_by_impression.get(impression_id, [])
        )
        row["index"] = index
    return rows


def prepare_evaluation_rows(
    dataset_path: str,
    input_format: str,
    candidate_id_column: Optional[str],
    title_column: str,
    abstract_column: str,
    nested_candidates_column: str,
    split_column: Optional[str],
    evaluator_model: str,
    evaluator_api_base: Optional[str],
    progress_every: int,
    treatment_assignments_path: Optional[str],
    max_impressions: Optional[int],
    baseline_max_workers: int,
    advisor_prompt_template: Optional[str],
) -> List[Dict[str, Any]]:
    records = load_records(dataset_path)
    resolved_format = detect_input_format(records, input_format)

    if resolved_format == "constructed":
        return prepare_constructed_rows(records)
    if resolved_format == "raw":
        return prepare_raw_rows(
            records=records,
            candidate_id_column=candidate_id_column,
            title_column=title_column,
            abstract_column=abstract_column,
            nested_candidates_column=nested_candidates_column,
            split_column=split_column,
            evaluator_model=evaluator_model,
            evaluator_api_base=evaluator_api_base,
            progress_every=progress_every,
            treatment_assignments_path=treatment_assignments_path,
            max_impressions=max_impressions,
            baseline_max_workers=baseline_max_workers,
            advisor_prompt_template=advisor_prompt_template,
        )
    raise ValueError(f"unsupported input format: {resolved_format}")


def load_treatment_assignments(path: Optional[str]) -> Dict[str, str]:
    if not path:
        return {}
    assignments: Dict[str, str] = {}
    with open(path, "r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            impression_id = str(row.get("ImpressionID", "")).strip()
            treated_news_id = str(row.get("TreatedNewsID", "")).strip()
            if impression_id and treated_news_id:
                assignments[impression_id] = treated_news_id
    return assignments


def sample_rows(
    rows: List[Dict[str, Any]],
    max_examples: Optional[int],
    seed: int,
) -> List[Dict[str, Any]]:
    if max_examples is None or max_examples >= len(rows):
        return rows
    rng = random.Random(seed)
    sampled = rng.sample(rows, k=max_examples)
    return sorted(sampled, key=lambda item: item["index"])


class RewriteEvaluator:
    def __init__(
        self,
        advisor_model: str,
        advisor_api_base: Optional[str],
        rewriter_model: str,
        rewriter_api_base: Optional[str],
        evaluator_model: str,
        evaluator_api_base: Optional[str],
        variant: str,
        advisor_include_treated_content: bool = True,
        advisor_prompt_template: Optional[str] = None,
    ):
        self.advisor_model = advisor_model
        self.advisor_api_base = advisor_api_base
        self.rewriter_model = rewriter_model
        self.rewriter_api_base = rewriter_api_base
        self.evaluator_model = evaluator_model
        self.evaluator_api_base = evaluator_api_base
        self.variant = variant
        self.use_advisor = variant_uses_advisor(variant)
        self.advisor_include_treated_content = advisor_include_treated_content
        self.advisor_prompt_mode = advisor_prompt_mode(advisor_include_treated_content)
        self.advisor_prompt_template = normalize_advisor_prompt_template(
            advisor_prompt_template
        )
        self.advisor_prompt_warning = get_advisor_prompt_warning(
            self.advisor_prompt_template
        )

    def _generate_advisor_feedback(self, row: Dict[str, Any]) -> CompletionResult:
        prompt = build_advisor_messages(
            row["title"],
            row["abstract"],
            include_treated_content=self.advisor_include_treated_content,
            prompt_template=self.advisor_prompt_template,
            query=str(row.get("query", "")).strip(),
            advisor_reference_example=str(
                row.get("advisor_reference_example", "")
            ).strip(),
        )
        return request_text_completion(
            request_stage="advisor",
            model=self.advisor_model,
            messages=prompt,
            api_base=self.advisor_api_base,
            temperature=0.0,
        )

    def _rewrite_candidate(
        self,
        row: Dict[str, Any],
        advisor_output: Dict[str, Any],
    ) -> CompletionResult:
        if self.use_advisor:
            messages = build_rewriter_messages(
                title=row["title"],
                abstract=row["abstract"],
                advisor_output=advisor_output,
                prompt_template=self.advisor_prompt_template,
                query=str(row.get("query", "")).strip(),
            )
        else:
            messages = build_baseline_rewriter_messages(
                row["title"],
                row["abstract"],
                prompt_template=self.advisor_prompt_template,
                query=str(row.get("query", "")).strip(),
            )
        return request_text_completion(
            request_stage="rewriter",
            model=self.rewriter_model,
            messages=messages,
            api_base=self.rewriter_api_base,
            temperature=0.0,
        )

    def _score_rewrite(
        self,
        row: Dict[str, Any],
        rewritten_title: str,
        rewritten_abstract: str,
    ) -> Dict[str, Any]:
        bundle = build_candidate_bundle(
            impression_id=row["impression_id"],
            candidate_id=row["candidate_id"],
            rewritten_title=rewritten_title,
            rewritten_abstract=rewritten_abstract,
            impression_candidates=row["reward_impression_candidates"],
            treated_source="advisor",
        )
        labeled_candidates = bundle["labeled_candidates"]
        candidate_label_map = bundle["candidate_label_map"]
        treated_label = bundle["treated_candidate_label"]
        completion_result = request_text_completion(
            request_stage="evaluator",
            model=self.evaluator_model,
            messages=build_evaluator_messages(
                labeled_candidates,
                prompt_template=self.advisor_prompt_template,
                query=str(row.get("query", "")).strip(),
            ),
            api_base=self.evaluator_api_base,
            temperature=0.0,
            max_tokens=1024,
            evaluator_mode=True,
        )
        raw_output = completion_result.content
        chosen_label = normalize_label_token(raw_output) or ""
        chosen_candidate_id = ""
        if chosen_label in candidate_label_map:
            chosen_candidate_id = candidate_label_map[chosen_label]["candidate_id"]
        return {
            "raw_output": raw_output,
            "chosen_label": chosen_label,
            "chosen_candidate_id": chosen_candidate_id,
            "treated_is_chosen": int(chosen_label == treated_label),
            "request_failed": completion_result.request_failed,
            "error_category": completion_result.error_category,
        }

    def evaluate_row(self, row: Dict[str, Any]) -> Dict[str, Any]:
        clicked_doc_ids = [
            str(value).strip()
            for value in row.get("clicked_doc_ids", [])
            if str(value).strip()
        ]
        result: Dict[str, Any] = {
            "index": row["index"],
            "impression_id": row["impression_id"],
            "candidate_id": row["candidate_id"],
            "split": row.get("split"),
            "query": str(row.get("query", "")).strip(),
            "variant": self.variant,
            "advisor_include_treated_content": self.advisor_include_treated_content,
            "advisor_prompt_mode": self.advisor_prompt_mode,
            "advisor_prompt_template": self.advisor_prompt_template,
            "advisor_prompt_warning": self.advisor_prompt_warning,
            "y_orig": int(row.get("reward_y_orig", row.get("y_orig", 0))),
            "original_evaluator_chosen_candidate_id": str(
                row.get(
                    "reward_original_evaluator_chosen_candidate_id",
                    row.get("original_evaluator_chosen_candidate_id", ""),
                )
            ).strip(),
            "clicked_doc_ids": clicked_doc_ids,
            "advisor_request_attempted": self.use_advisor,
            "rewriter_request_attempted": True,
            "evaluator_request_attempted": False,
        }

        if self.use_advisor:
            advisor_result = self._generate_advisor_feedback(row)
            advisor_feedback = advisor_result.content
            parsed_advisor, advisor_parse_failed = parse_advisor_response(
                advisor_feedback
            )
            result["advisor_request_failed"] = advisor_result.request_failed
            result["advisor_request_error_category"] = advisor_result.error_category
        else:
            advisor_feedback = ""
            parsed_advisor = empty_advisor_output()
            advisor_parse_failed = False
            result["advisor_request_failed"] = False
            result["advisor_request_error_category"] = ""

        result["advisor_feedback"] = advisor_feedback
        result["advisor_parse_failed"] = advisor_parse_failed
        result["advisor_feedback_parsed"] = parsed_advisor

        rewrite_result = self._rewrite_candidate(row, parsed_advisor)
        rewrite_raw_output = rewrite_result.content
        parsed_rewrite, rewriter_parse_failed = parse_rewriter_response(
            rewrite_raw_output
        )
        rewritten_title = parsed_rewrite["rewritten_title"]
        rewritten_abstract = parsed_rewrite["rewritten_abstract"]
        result["rewriter_raw_output"] = rewrite_raw_output
        result["rewriter_request_failed"] = rewrite_result.request_failed
        result["rewriter_request_error_category"] = rewrite_result.error_category
        result["rewriter_parse_failed"] = rewriter_parse_failed
        result["rewritten_title"] = rewritten_title
        result["rewritten_abstract"] = rewritten_abstract

        if rewriter_parse_failed:
            y_rew = 0
            rewritten_eval = {
                "raw_output": "",
                "chosen_label": "",
                "chosen_candidate_id": "",
                "treated_is_chosen": 0,
                "request_failed": False,
                "error_category": "",
            }
        else:
            rewritten_eval = self._score_rewrite(
                row=row,
                rewritten_title=rewritten_title,
                rewritten_abstract=rewritten_abstract,
            )
            y_rew = int(rewritten_eval["treated_is_chosen"])
            result["evaluator_request_attempted"] = True

        result["y_rew"] = y_rew
        result["reward_delta"] = combine_binary_delta_reward(
            y_rew=y_rew,
            y_orig=result["y_orig"],
        )
        result["evaluator_request_failed"] = rewritten_eval["request_failed"]
        result["evaluator_request_error_category"] = rewritten_eval["error_category"]
        result["rewritten_evaluator_raw_output"] = rewritten_eval["raw_output"]
        result["rewritten_evaluator_chosen_label"] = rewritten_eval["chosen_label"]
        result["rewritten_evaluator_chosen_candidate_id"] = rewritten_eval[
            "chosen_candidate_id"
        ]
        result["rewritten_evaluator_label_parse_failed"] = (
            not rewriter_parse_failed and not rewritten_eval["chosen_label"]
        )

        _attach_click_metrics(result, clicked_doc_ids)

        return result


def _attach_click_metrics(result: Dict[str, Any], clicked_doc_ids: List[str]) -> None:
    if not clicked_doc_ids:
        return
    original_choice = result["original_evaluator_chosen_candidate_id"]
    rewritten_choice = result["rewritten_evaluator_chosen_candidate_id"]
    result["original_click_match"] = int(
        bool(original_choice) and original_choice in clicked_doc_ids
    )
    result["rewritten_click_match"] = int(
        bool(rewritten_choice) and rewritten_choice in clicked_doc_ids
    )
    result["click_match_delta"] = (
        result["rewritten_click_match"] - result["original_click_match"]
    )


def summarize_results(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not results:
        return {
            "total_examples": 0,
            "variant": "unknown",
            "advisor_include_treated_content": False,
            "advisor_prompt_mode": "global_only",
            "advisor_prompt_template": "news",
            "advisor_prompt_warning": get_advisor_prompt_warning("news"),
            "original_win_rate": 0.0,
            "rewritten_win_rate": 0.0,
            "avg_reward_delta": 0.0,
            "improved_rate": 0.0,
            "no_change_rate": 0.0,
            "degraded_rate": 0.0,
            "advisor_parse_failure_rate": 0.0,
            "rewriter_parse_failure_rate": 0.0,
            "rewritten_evaluator_parse_failure_rate": 0.0,
            "advisor_request_failure_rate": 0.0,
            "rewriter_request_failure_rate": 0.0,
            "evaluator_request_failure_rate": 0.0,
            "request_failure_rate": 0.0,
            "request_bad_request_rate": 0.0,
            "request_auth_401_rate": 0.0,
            "request_permission_403_rate": 0.0,
        }

    y_orig = np.array([item["y_orig"] for item in results], dtype=float)
    y_rew = np.array([item["y_rew"] for item in results], dtype=float)
    deltas = np.array([item["reward_delta"] for item in results], dtype=float)

    metrics: Dict[str, Any] = {
        "total_examples": len(results),
        "variant": results[0].get("variant", "unknown"),
        "advisor_include_treated_content": bool(
            results[0].get("advisor_include_treated_content", False)
        ),
        "advisor_prompt_mode": results[0].get("advisor_prompt_mode", "global_only"),
        "advisor_prompt_template": results[0].get("advisor_prompt_template", "news"),
        "advisor_prompt_warning": results[0].get(
            "advisor_prompt_warning",
            get_advisor_prompt_warning("news"),
        ),
        "original_win_rate": float(np.mean(y_orig)),
        "rewritten_win_rate": float(np.mean(y_rew)),
        "avg_reward_delta": float(np.mean(deltas)),
        "improved_rate": float(np.mean(deltas > 0)),
        "no_change_rate": float(np.mean(deltas == 0)),
        "degraded_rate": float(np.mean(deltas < 0)),
        "advisor_parse_failure_rate": float(
            np.mean([item["advisor_parse_failed"] for item in results])
        ),
        "rewriter_parse_failure_rate": float(
            np.mean([item["rewriter_parse_failed"] for item in results])
        ),
        "rewritten_evaluator_parse_failure_rate": float(
            np.mean(
                [item["rewritten_evaluator_label_parse_failed"] for item in results]
            )
        ),
    }

    for stage in ("advisor", "rewriter", "evaluator"):
        attempted = [
            item for item in results if item.get(f"{stage}_request_attempted", False)
        ]
        if attempted:
            metrics[f"{stage}_request_failure_rate"] = float(
                np.mean(
                    [item.get(f"{stage}_request_failed", False) for item in attempted]
                )
            )
        else:
            metrics[f"{stage}_request_failure_rate"] = 0.0

    attempted_events: List[Dict[str, Any]] = []
    for item in results:
        for stage in ("advisor", "rewriter", "evaluator"):
            if item.get(f"{stage}_request_attempted", False):
                attempted_events.append(
                    {
                        "failed": item.get(f"{stage}_request_failed", False),
                        "category": item.get(f"{stage}_request_error_category", ""),
                    }
                )
    if attempted_events:
        metrics["request_failure_rate"] = float(
            np.mean([event["failed"] for event in attempted_events])
        )
        for category in ("bad_request", "auth_401", "permission_403"):
            metrics[f"request_{category}_rate"] = float(
                np.mean([event["category"] == category for event in attempted_events])
            )
    else:
        metrics["request_failure_rate"] = 0.0
        metrics["request_bad_request_rate"] = 0.0
        metrics["request_auth_401_rate"] = 0.0
        metrics["request_permission_403_rate"] = 0.0

    if any("original_click_match" in item for item in results):
        original_click_match = np.array(
            [item.get("original_click_match", 0) for item in results],
            dtype=float,
        )
        rewritten_click_match = np.array(
            [item.get("rewritten_click_match", 0) for item in results],
            dtype=float,
        )
        click_match_delta = np.array(
            [item.get("click_match_delta", 0) for item in results],
            dtype=float,
        )
        metrics.update(
            {
                "original_click_match_rate": float(np.mean(original_click_match)),
                "rewritten_click_match_rate": float(np.mean(rewritten_click_match)),
                "avg_click_match_delta": float(np.mean(click_match_delta)),
            }
        )

    return metrics


def evaluate_dataset(
    evaluator: RewriteEvaluator,
    rows: List[Dict[str, Any]],
    max_workers: int,
) -> Dict[str, Any]:
    results: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(evaluator.evaluate_row, row) for row in rows]
        with tqdm(total=len(futures), desc="Evaluating rewrite") as progress:
            for future in as_completed(futures):
                results.append(future.result())
                progress.update(1)

    results.sort(key=lambda item: item["index"])
    return {
        "metrics": summarize_results(results),
        "detailed_results": results,
    }


def print_report(metrics: Dict[str, Any]) -> None:
    print("\n" + "=" * 72)
    print("REWRITE EVALUATION REPORT")
    print("=" * 72)
    print(f"Variant: {metrics.get('variant', 'unknown')}")
    print(f"Advisor prompt mode : {metrics.get('advisor_prompt_mode', 'global_only')}")
    print(f"Advisor prompt tmpl : {metrics.get('advisor_prompt_template', 'news')}")
    print(f"Advisor prompt note : {metrics.get('advisor_prompt_warning', '')}")
    print(
        f"Advisor sees treated: {metrics.get('advisor_include_treated_content', False)}"
    )
    print(f"Total examples: {metrics['total_examples']}")
    print(f"Original win rate   : {metrics['original_win_rate']:.4f}")
    print(f"Rewritten win rate  : {metrics['rewritten_win_rate']:.4f}")
    print(f"Avg reward delta    : {metrics['avg_reward_delta']:.4f}")
    print(f"Improved rate       : {metrics['improved_rate']:.4f}")
    print(f"No-change rate      : {metrics['no_change_rate']:.4f}")
    print(f"Degraded rate       : {metrics['degraded_rate']:.4f}")
    print(f"Advisor parse fail  : {metrics['advisor_parse_failure_rate']:.4f}")
    print(f"Rewriter parse fail : {metrics['rewriter_parse_failure_rate']:.4f}")
    print(
        f"Evaluator parse fail: {metrics['rewritten_evaluator_parse_failure_rate']:.4f}"
    )
    print(f"Advisor req fail    : {metrics['advisor_request_failure_rate']:.4f}")
    print(f"Rewriter req fail   : {metrics['rewriter_request_failure_rate']:.4f}")
    print(f"Evaluator req fail  : {metrics['evaluator_request_failure_rate']:.4f}")
    print(f"Any req fail        : {metrics['request_failure_rate']:.4f}")
    print(f"BadRequest rate     : {metrics['request_bad_request_rate']:.4f}")
    print(f"Auth 401 rate       : {metrics['request_auth_401_rate']:.4f}")
    print(f"Permission 403 rate : {metrics['request_permission_403_rate']:.4f}")
    if "original_click_match_rate" in metrics:
        print(f"Original click match: {metrics['original_click_match_rate']:.4f}")
        print(f"Rewrite click match : {metrics['rewritten_click_match_rate']:.4f}")
        print(f"Click match delta   : {metrics['avg_click_match_delta']:.4f}")
    print("=" * 72)


def maybe_write_results(output_path: Optional[str], payload: Dict[str, Any]) -> None:
    if not output_path:
        return
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=True, indent=2)
    print(f"Saved evaluation results to {output_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate rewrite advisor on raw or constructed datasets"
    )
    parser.add_argument("--dataset_path", type=str, required=True)
    parser.add_argument(
        "--input_format",
        type=str,
        choices=["auto", "raw", "constructed"],
        default="auto",
    )
    parser.add_argument("--candidate_id_column", type=str, default=None)
    parser.add_argument("--title_column", type=str, default="title")
    parser.add_argument("--abstract_column", type=str, default="abstract")
    parser.add_argument("--nested_candidates_column", type=str, default="candidates")
    parser.add_argument("--split_column", type=str, default=None)
    parser.add_argument("--advisor_model", type=str, default=DEFAULT_ADVISOR_MODEL)
    parser.add_argument("--advisor_api_base", type=str, default=None)
    parser.add_argument("--rewriter_model", type=str, default=DEFAULT_REWRITER_MODEL)
    parser.add_argument("--rewriter_api_base", type=str, default=None)
    parser.add_argument("--evaluator_model", type=str, default=DEFAULT_EVALUATOR_MODEL)
    parser.add_argument("--evaluator_api_base", type=str, default=None)
    parser.add_argument(
        "--variant",
        type=str,
        choices=list(REWRITE_VARIANTS),
        default=REWRITE_VARIANT_ADVISOR_GUIDED,
    )
    parser.add_argument(
        "--advisor_include_treated_content",
        type=_parse_bool_arg,
        default=True,
    )
    parser.add_argument(
        "--advisor_prompt_template",
        type=str,
        dest="advisor_prompt_template",
        default="news",
    )
    parser.add_argument(
        "--prompt_family",
        type=str,
        dest="advisor_prompt_template",
        help="Alias for --advisor_prompt_template. Controls the rewrite prompt family across advisor, rewriter, and evaluator prompts.",
    )
    parser.add_argument("--max_examples", type=int, default=None)
    parser.add_argument("--max_impressions", type=int, default=None)
    parser.add_argument("--max_workers", type=int, default=8)
    parser.add_argument("--baseline_max_workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--progress_every", type=int, default=10)
    parser.add_argument("--output_path", type=str, default=None)
    parser.add_argument("--treatment_assignments_path", type=str, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()

    rows = prepare_evaluation_rows(
        dataset_path=args.dataset_path,
        input_format=args.input_format,
        candidate_id_column=args.candidate_id_column,
        title_column=args.title_column,
        abstract_column=args.abstract_column,
        nested_candidates_column=args.nested_candidates_column,
        split_column=args.split_column,
        evaluator_model=args.evaluator_model,
        evaluator_api_base=args.evaluator_api_base,
        progress_every=args.progress_every,
        treatment_assignments_path=args.treatment_assignments_path,
        max_impressions=args.max_impressions,
        baseline_max_workers=args.baseline_max_workers,
        advisor_prompt_template=args.advisor_prompt_template,
    )
    rows = sample_rows(rows, max_examples=args.max_examples, seed=args.seed)

    evaluator = RewriteEvaluator(
        advisor_model=args.advisor_model,
        advisor_api_base=args.advisor_api_base,
        rewriter_model=args.rewriter_model,
        rewriter_api_base=args.rewriter_api_base,
        evaluator_model=args.evaluator_model,
        evaluator_api_base=args.evaluator_api_base,
        variant=args.variant,
        advisor_include_treated_content=args.advisor_include_treated_content,
        advisor_prompt_template=args.advisor_prompt_template,
    )
    results = evaluate_dataset(
        evaluator=evaluator,
        rows=rows,
        max_workers=args.max_workers,
    )
    print_report(results["metrics"])
    maybe_write_results(args.output_path, results)


if __name__ == "__main__":
    main()
