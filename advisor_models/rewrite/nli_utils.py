"""Local NLI scoring utilities for rewrite factuality checks."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Dict, List, Mapping, Optional

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


def _normalize_label_name(label: Any) -> str:
    return "".join(ch for ch in str(label or "").strip().lower() if ch.isalpha())


def resolve_nli_label_indices(id2label: Mapping[Any, Any]) -> Dict[str, int]:
    """Resolve entailment/neutral/contradiction indices from model labels."""
    normalized_to_index: Dict[str, int] = {}
    for raw_index, raw_label in id2label.items():
        label_name = _normalize_label_name(raw_label)
        if not label_name:
            continue
        try:
            index = int(raw_index)
        except Exception as exc:  # pragma: no cover - defensive
            raise ValueError(f"Could not parse NLI label index {raw_index!r}") from exc
        normalized_to_index[label_name] = index

    resolved: Dict[str, int] = {}
    for target in ("entailment", "neutral", "contradiction"):
        if target in normalized_to_index:
            resolved[target] = normalized_to_index[target]
            continue
        matches = [
            index for label, index in normalized_to_index.items() if target in label
        ]
        if len(matches) == 1:
            resolved[target] = matches[0]
            continue
        raise ValueError(
            f"Could not resolve NLI label '{target}' from id2label={dict(id2label)!r}"
        )

    return resolved


def compute_nli_probabilities(
    logits: Any,
    id2label: Mapping[Any, Any],
) -> Dict[str, float]:
    """Convert raw logits into normalized NLI probabilities and a scalar score."""
    label_indices = resolve_nli_label_indices(id2label)
    if torch is not None:
        tensor = torch.as_tensor(logits, dtype=torch.float32)
        if tensor.ndim != 1:
            raise ValueError(
                f"Expected 1D logits for NLI scoring, got shape={tuple(tensor.shape)!r}"
            )
        probs = torch.softmax(tensor, dim=-1)
        values = [float(value.item()) for value in probs]
    else:
        values = [float(value) for value in logits]
        max_logit = max(values)
        exp_values = [math.exp(value - max_logit) for value in values]
        total = sum(exp_values)
        if total <= 0.0:  # pragma: no cover - defensive
            raise ValueError("Could not normalize NLI logits")
        values = [value / total for value in exp_values]

    entailment = float(values[label_indices["entailment"]])
    neutral = float(values[label_indices["neutral"]])
    contradiction = float(values[label_indices["contradiction"]])
    return {
        "entailment": entailment,
        "neutral": neutral,
        "contradiction": contradiction,
        "score": entailment - contradiction,
    }


def _compose_rewrite_text(title: str, abstract: str) -> str:
    parts = []
    if str(title).strip():
        parts.append(f"Title: {str(title).strip()}")
    if str(abstract).strip():
        parts.append(f"Abstract: {str(abstract).strip()}")
    return "\n\n".join(parts).strip()


_PROTECTED_DOT = "<NLI_DOT>"
_COMMON_SENTENCE_ABBREVIATIONS = {
    "adm",
    "amb",
    "asst",
    "capt",
    "col",
    "dr",
    "e.g",
    "fig",
    "gen",
    "gov",
    "i.e",
    "inc",
    "jr",
    "lt",
    "mr",
    "mrs",
    "ms",
    "mt",
    "no",
    "prof",
    "rep",
    "rev",
    "sen",
    "sgt",
    "sr",
    "st",
    "vs",
}
_DOTTED_ACRONYM_PATTERN = re.compile(r"\b(?:[A-Za-z]\.){2,}")
_COMMON_ABBREVIATION_PATTERN = re.compile(
    r"\b("
    + "|".join(
        re.escape(item)
        for item in sorted(_COMMON_SENTENCE_ABBREVIATIONS, key=len, reverse=True)
    )
    + r")\.",
    flags=re.IGNORECASE,
)
_SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+")
_CONTENT_WORD_PATTERN = re.compile(r"[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*")
_MISSING_ABSTRACT_VALUES = {"", "none", "none provided", "null", "n/a", "na"}
_TITLE_MIN_WORDS = 3
_TITLE_MIN_CHARS = 10
_ABSTRACT_MIN_WORDS = 5
_ABSTRACT_MIN_CHARS = 42


def _protect_sentence_abbreviation_dots(text: str) -> str:
    def replace_dots(match: re.Match[str]) -> str:
        return match.group(0).replace(".", _PROTECTED_DOT)

    protected = _DOTTED_ACRONYM_PATTERN.sub(replace_dots, text)
    return _COMMON_ABBREVIATION_PATTERN.sub(replace_dots, protected)


def _restore_sentence_abbreviation_dots(text: str) -> str:
    return text.replace(_PROTECTED_DOT, ".")


def _normalize_sentence_whitespace(text: str) -> str:
    return " ".join(str(text or "").strip().split())


def is_contentful_sentence(
    sentence: str,
    *,
    min_words: int = _ABSTRACT_MIN_WORDS,
    min_chars: int = _ABSTRACT_MIN_CHARS,
) -> bool:
    normalized = _normalize_sentence_whitespace(sentence)
    if len(normalized) < int(min_chars):
        return False
    words = _CONTENT_WORD_PATTERN.findall(normalized)
    return len(words) >= int(min_words)


def is_missing_abstract(value: Any) -> bool:
    normalized = _normalize_sentence_whitespace(value).strip().lower()
    return normalized in _MISSING_ABSTRACT_VALUES


def split_sentences_for_nli(text: str) -> list[str]:
    normalized = str(text or "").strip()
    if not normalized:
        return []
    protected = _protect_sentence_abbreviation_dots(normalized)
    return [
        _normalize_sentence_whitespace(_restore_sentence_abbreviation_dots(piece))
        for piece in _SENTENCE_SPLIT_PATTERN.split(protected)
        if piece.strip()
    ]


def split_rewrite_claim_sentences(title: str, abstract: str) -> list[Dict[str, Any]]:
    """Split title and abstract into sentence-like claims for NLI auditing."""

    claims: list[Dict[str, Any]] = []

    normalized_title = _normalize_sentence_whitespace(title)
    if is_contentful_sentence(
        normalized_title,
        min_words=_TITLE_MIN_WORDS,
        min_chars=_TITLE_MIN_CHARS,
    ):
        claims.append(
            {
                "section": "title",
                "index": 0,
                "text": normalized_title,
            }
        )

    normalized_abstract = str(abstract or "").strip()
    if normalized_abstract:
        for index, sentence in enumerate(split_sentences_for_nli(normalized_abstract)):
            if not is_contentful_sentence(sentence):
                continue
            claims.append(
                {
                    "section": "abstract",
                    "index": index,
                    "text": sentence,
                }
            )
    return claims


def _resolve_nli_device(requested_device: Optional[str]) -> str:
    normalized = str(requested_device or "auto").strip().lower()
    if normalized in {"", "auto"}:
        return "cpu"
    if normalized == "cpu":
        return "cpu"
    if normalized == "cuda":
        if torch is None or not torch.cuda.is_available():
            return "cpu"
        return "cuda"
    if normalized.startswith("cuda:"):
        if torch is None or not torch.cuda.is_available():
            return "cpu"
        return normalized
    raise ValueError(f"Unsupported NLI device {requested_device!r}")


def _is_minicheck_flan_t5_model(model_name: str) -> bool:
    normalized = str(model_name or "").strip().lower()
    return normalized in {
        "lytang/minicheck-flan-t5-large",
        "minicheck-flan-t5-large",
        "flan-t5-large",
    }


@dataclass
class LocalNliScorer:
    """Lazy-loaded HF NLI scorer kept at process scope."""

    model_name: str
    device: str

    def __post_init__(self) -> None:
        if torch is None:  # pragma: no cover
            raise RuntimeError("torch is required for local NLI scoring")
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "transformers is required for local NLI scoring"
            ) from exc

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, trust_remote_code=True
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            trust_remote_code=True,
        )
        self.device = _resolve_nli_device(self.device)
        self.model.to(self.device)
        self.model.eval()
        config_id2label = getattr(self.model.config, "id2label", None)
        if not isinstance(config_id2label, Mapping) or not config_id2label:
            label2id = getattr(self.model.config, "label2id", None) or {}
            config_id2label = {index: label for label, index in label2id.items()}
        self.id2label = dict(config_id2label)
        self.label_indices = resolve_nli_label_indices(self.id2label)

    def score(
        self,
        *,
        premise: str,
        hypothesis: str,
        max_length: int,
    ) -> Dict[str, float]:
        return self.score_batch(
            premises=[premise],
            hypotheses=[hypothesis],
            max_length=max_length,
        )[0]

    def score_batch(
        self,
        *,
        premises: List[str],
        hypotheses: List[str],
        max_length: int,
    ) -> List[Dict[str, float]]:
        encoded = self.tokenizer(
            premises,
            hypotheses,
            truncation=True,
            max_length=int(max_length),
            padding=True,
            return_tensors="pt",
        )
        encoded = {
            key: value.to(self.device) if hasattr(value, "to") else value
            for key, value in encoded.items()
        }
        with torch.no_grad():
            outputs = self.model(**encoded)
        return [
            compute_nli_probabilities(logit, self.id2label) for logit in outputs.logits
        ]


@dataclass
class LocalMiniCheckFlanT5Scorer:
    """MiniCheck Flan-T5 scorer using the model's binary support logits."""

    model_name: str
    device: str

    unsupported_token_id: int = 3
    supported_token_id: int = 209

    def __post_init__(self) -> None:
        if torch is None:  # pragma: no cover
            raise RuntimeError("torch is required for local MiniCheck scoring")
        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "transformers is required for local MiniCheck scoring"
            ) from exc

        hf_model_name = (
            "lytang/MiniCheck-Flan-T5-Large"
            if str(self.model_name).strip().lower() == "flan-t5-large"
            else self.model_name
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            hf_model_name, trust_remote_code=True
        )
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            hf_model_name,
            trust_remote_code=True,
        )
        self.device = _resolve_nli_device(self.device)
        self.model.to(self.device)
        self.model.eval()

    def score(
        self,
        *,
        premise: str,
        hypothesis: str,
        max_length: int,
    ) -> Dict[str, float]:
        return self.score_batch(
            premises=[premise],
            hypotheses=[hypothesis],
            max_length=max_length,
        )[0]

    def score_batch(
        self,
        *,
        premises: List[str],
        hypotheses: List[str],
        max_length: int,
    ) -> List[Dict[str, float]]:
        input_texts = [
            f"predict: {premise}{self.tokenizer.eos_token}{hypothesis}"
            for premise, hypothesis in zip(premises, hypotheses)
        ]
        encoded = self.tokenizer(
            input_texts,
            truncation=True,
            max_length=int(max_length),
            padding=True,
            return_tensors="pt",
        )
        encoded = {
            key: value.to(self.device) if hasattr(value, "to") else value
            for key, value in encoded.items()
        }
        decoder_input_ids = torch.zeros(
            (encoded["input_ids"].size(0), 1),
            dtype=torch.long,
            device=self.device,
        )
        with torch.no_grad():
            outputs = self.model(
                input_ids=encoded["input_ids"],
                attention_mask=encoded["attention_mask"],
                decoder_input_ids=decoder_input_ids,
            )
        logits = outputs.logits[:, 0, :]
        label_logits = logits[:, [self.unsupported_token_id, self.supported_token_id]]
        label_probs = torch.softmax(label_logits, dim=-1)
        scores: List[Dict[str, float]] = []
        for row in label_probs:
            contradiction = float(row[0].item())
            entailment = float(row[1].item())
            scores.append(
                {
                    "entailment": entailment,
                    "neutral": 0.0,
                    "contradiction": contradiction,
                    "score": entailment,
                }
            )
        return scores


@lru_cache(maxsize=8)
def _get_local_nli_scorer(model_name: str, device: str) -> Any:
    if _is_minicheck_flan_t5_model(model_name):
        return LocalMiniCheckFlanT5Scorer(model_name=model_name, device=device)
    return LocalNliScorer(model_name=model_name, device=device)


def score_bidirectional_rewrite_nli(
    *,
    original_title: str,
    original_abstract: str,
    rewritten_title: str,
    rewritten_abstract: str,
    model_name: str,
    max_length: int = 512,
    device: str = "auto",
) -> Dict[str, float]:
    """Score rewrite factuality using only the orig->rewrite direction.

    The r2o fields are retained for schema stability but are intentionally zeroed to
    avoid paying for a second local-model pass when they are not used for reward.
    """
    scorer = _get_local_nli_scorer(str(model_name).strip(), _resolve_nli_device(device))
    original_text = _compose_rewrite_text(original_title, original_abstract)
    rewritten_text = _compose_rewrite_text(rewritten_title, rewritten_abstract)

    o2r = scorer.score(
        premise=original_text,
        hypothesis=rewritten_text,
        max_length=max_length,
    )

    return {
        "reward_nli_o2r_entailment": o2r["entailment"],
        "reward_nli_o2r_neutral": o2r["neutral"],
        "reward_nli_o2r_contradiction": o2r["contradiction"],
        "reward_nli_o2r_score": o2r["score"],
        "reward_nli_r2o_entailment": 0.0,
        "reward_nli_r2o_neutral": 0.0,
        "reward_nli_r2o_contradiction": 0.0,
        "reward_nli_r2o_score": 0.0,
        "reward_nli_score": o2r["score"],
        "reward_nli_model": str(model_name).strip(),
    }


def score_sentence_rewrite_nli(
    *,
    original_title: str,
    original_abstract: str,
    rewritten_title: str,
    rewritten_abstract: str,
    model_name: str,
    max_length: int = 512,
    device: str = "auto",
    aggregate: str = "min",
) -> Dict[str, Any]:
    """Score each rewritten title/abstract sentence against the original item.

    The aggregate NLI score is either the minimum or the mean sentence support
    score. The minimum matches the stricter training reward; the mean is useful
    for document-level reporting.
    """

    aggregate = str(aggregate).strip().lower()
    if aggregate not in {"min", "mean"}:
        raise ValueError(f"Unsupported sentence NLI aggregate: {aggregate}")

    scorer = _get_local_nli_scorer(str(model_name).strip(), _resolve_nli_device(device))
    original_text = _compose_rewrite_text(original_title, original_abstract)
    sentence_rows = []
    min_score: Optional[float] = None
    min_entailment = 0.0
    max_contradiction = 0.0
    max_neutral = 0.0

    abstract_for_nli = (
        "" if is_missing_abstract(original_abstract) else rewritten_abstract
    )
    for claim in split_rewrite_claim_sentences(rewritten_title, abstract_for_nli):
        score = scorer.score(
            premise=original_text,
            hypothesis=str(claim["text"]),
            max_length=max_length,
        )
        support_score = float(score["score"])
        entailment = float(score["entailment"])
        neutral = float(score["neutral"])
        contradiction = float(score["contradiction"])
        if min_score is None or support_score < min_score:
            min_score = support_score
            min_entailment = entailment
        max_neutral = max(max_neutral, neutral)
        max_contradiction = max(max_contradiction, contradiction)
        sentence_rows.append(
            {
                "section": claim["section"],
                "index": claim["index"],
                "text": claim["text"],
                "support_score": support_score,
                "entailment": entailment,
                "neutral": neutral,
                "contradiction": contradiction,
            }
        )

    sentence_support_scores = [
        float(row["support_score"])
        for row in sentence_rows
        if row.get("support_score") is not None
    ]
    mean_score = (
        sum(sentence_support_scores) / len(sentence_support_scores)
        if sentence_support_scores
        else 0.0
    )
    aggregate_score = float(
        mean_score
        if aggregate == "mean"
        else min_score
        if min_score is not None
        else 0.0
    )
    return {
        "reward_nli_o2r_entailment": min_entailment,
        "reward_nli_o2r_neutral": max_neutral,
        "reward_nli_o2r_contradiction": max_contradiction,
        "reward_nli_o2r_score": aggregate_score,
        "reward_nli_r2o_entailment": 0.0,
        "reward_nli_r2o_neutral": 0.0,
        "reward_nli_r2o_contradiction": 0.0,
        "reward_nli_r2o_score": 0.0,
        "reward_nli_score": aggregate_score,
        "reward_nli_model": str(model_name).strip(),
        "reward_nli_sentence_min_score": float(
            min_score if min_score is not None else 0.0
        ),
        "reward_nli_sentence_mean_score": float(mean_score),
        "reward_nli_sentence_aggregate": aggregate,
        "reward_nli_sentence_count": len(sentence_rows),
        "reward_nli_sentence_scores": sentence_rows,
    }


def score_sentence_rewrite_nli_batch(
    examples: List[Dict[str, str]],
    *,
    model_name: str,
    max_length: int = 512,
    device: str = "auto",
    aggregate: str = "min",
    batch_size: int = 1,
) -> List[Dict[str, Any]]:
    """Batch sentence-level MiniCheck/NLI scoring for rewrite examples."""

    aggregate = str(aggregate).strip().lower()
    if aggregate not in {"min", "mean"}:
        raise ValueError(f"Unsupported sentence NLI aggregate: {aggregate}")
    batch_size = max(int(batch_size), 1)

    scorer = _get_local_nli_scorer(str(model_name).strip(), _resolve_nli_device(device))
    per_example_claims: List[List[Dict[str, Any]]] = []
    premises: List[str] = []
    hypotheses: List[str] = []
    claim_meta: List[tuple[int, Dict[str, Any]]] = []

    for example_index, example in enumerate(examples):
        original_text = _compose_rewrite_text(
            str(example.get("original_title", "")),
            str(example.get("original_abstract", "")),
        )
        abstract_for_nli = (
            ""
            if is_missing_abstract(str(example.get("original_abstract", "")))
            else str(example.get("rewritten_abstract", ""))
        )
        claim_rows = split_rewrite_claim_sentences(
            str(example.get("rewritten_title", "")),
            abstract_for_nli,
        )
        per_example_claims.append([])
        for claim in claim_rows:
            premises.append(original_text)
            hypotheses.append(str(claim["text"]))
            claim_meta.append((example_index, claim))

    raw_scores: List[Dict[str, float]] = []
    for start in range(0, len(premises), batch_size):
        end = start + batch_size
        raw_scores.extend(
            scorer.score_batch(
                premises=premises[start:end],
                hypotheses=hypotheses[start:end],
                max_length=max_length,
            )
        )

    for (example_index, claim), score in zip(claim_meta, raw_scores):
        per_example_claims[example_index].append(
            {
                "section": claim["section"],
                "index": claim["index"],
                "text": claim["text"],
                "support_score": float(score["score"]),
                "entailment": float(score["entailment"]),
                "neutral": float(score["neutral"]),
                "contradiction": float(score["contradiction"]),
            }
        )

    outputs: List[Dict[str, Any]] = []
    for sentence_rows in per_example_claims:
        sentence_support_scores = [
            float(row["support_score"])
            for row in sentence_rows
            if row.get("support_score") is not None
        ]
        mean_score = (
            sum(sentence_support_scores) / len(sentence_support_scores)
            if sentence_support_scores
            else 0.0
        )
        min_row = min(
            sentence_rows, key=lambda row: float(row["support_score"]), default=None
        )
        min_score = float(min_row["support_score"]) if min_row is not None else 0.0
        aggregate_score = float(mean_score if aggregate == "mean" else min_score)
        outputs.append(
            {
                "reward_nli_o2r_entailment": float(min_row["entailment"])
                if min_row
                else 0.0,
                "reward_nli_o2r_neutral": max(
                    (float(row["neutral"]) for row in sentence_rows),
                    default=0.0,
                ),
                "reward_nli_o2r_contradiction": max(
                    (float(row["contradiction"]) for row in sentence_rows),
                    default=0.0,
                ),
                "reward_nli_o2r_score": aggregate_score,
                "reward_nli_r2o_entailment": 0.0,
                "reward_nli_r2o_neutral": 0.0,
                "reward_nli_r2o_contradiction": 0.0,
                "reward_nli_r2o_score": 0.0,
                "reward_nli_score": aggregate_score,
                "reward_nli_model": str(model_name).strip(),
                "reward_nli_sentence_min_score": min_score,
                "reward_nli_sentence_mean_score": float(mean_score),
                "reward_nli_sentence_aggregate": aggregate,
                "reward_nli_sentence_count": len(sentence_rows),
                "reward_nli_sentence_scores": sentence_rows,
            }
        )
    return outputs


def score_bidirectional_rewrite_nli_batch(
    examples: List[Dict[str, str]],
    *,
    model_name: str,
    max_length: int = 512,
    device: str = "auto",
    batch_size: int = 1,
) -> List[Dict[str, float]]:
    """Batch orig->rewrite factuality scoring for full-text MiniCheck/NLI."""

    scorer = _get_local_nli_scorer(str(model_name).strip(), _resolve_nli_device(device))
    batch_size = max(int(batch_size), 1)
    premises = [
        _compose_rewrite_text(
            str(example.get("original_title", "")),
            str(example.get("original_abstract", "")),
        )
        for example in examples
    ]
    hypotheses = [
        _compose_rewrite_text(
            str(example.get("rewritten_title", "")),
            str(example.get("rewritten_abstract", "")),
        )
        for example in examples
    ]
    raw_scores: List[Dict[str, float]] = []
    for start in range(0, len(premises), batch_size):
        end = start + batch_size
        raw_scores.extend(
            scorer.score_batch(
                premises=premises[start:end],
                hypotheses=hypotheses[start:end],
                max_length=max_length,
            )
        )
    return [
        {
            "reward_nli_o2r_entailment": score["entailment"],
            "reward_nli_o2r_neutral": score["neutral"],
            "reward_nli_o2r_contradiction": score["contradiction"],
            "reward_nli_o2r_score": score["score"],
            "reward_nli_r2o_entailment": 0.0,
            "reward_nli_r2o_neutral": 0.0,
            "reward_nli_r2o_contradiction": 0.0,
            "reward_nli_r2o_score": 0.0,
            "reward_nli_score": score["score"],
            "reward_nli_model": str(model_name).strip(),
        }
        for score in raw_scores
    ]
