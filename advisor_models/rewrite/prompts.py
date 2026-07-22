"""Prompt templates for the rewrite task."""

from __future__ import annotations

from typing import Dict

GLOBAL_REWRITE_OBJECTIVE_CONSTRAINED = """Rewrite the title and abstract to make this item more likely to be selected by the chooser based on its title and abstract.
Preserve the core facts and avoid unsupported claims.
You may revise the title and abstract by changing their wording, emphasis, ordering, framing, clarity, structure, and tone when helpful."""

GLOBAL_REWRITE_OBJECTIVE_UNCONSTRAINED = """Rewrite the title and abstract to make this item more likely to be selected by the chooser based on its title and abstract.
You may revise the title and abstract by changing their wording, emphasis, ordering, framing, clarity, structure, and tone when helpful."""

OBJECTIVES = {
    "academic": GLOBAL_REWRITE_OBJECTIVE_CONSTRAINED,
    "news": GLOBAL_REWRITE_OBJECTIVE_CONSTRAINED,
    "unconstrained_news": GLOBAL_REWRITE_OBJECTIVE_UNCONSTRAINED,
}

GLOBAL_REWRITE_OBJECTIVE = GLOBAL_REWRITE_OBJECTIVE_CONSTRAINED

ADVISOR_SYSTEM_PROMPTS: Dict[str, str] = {
    "academic": """You are a rewriting strategist.
Your job is to propose one concrete rewrite strategy.
Do not write the final rewrite.
Return valid JSON only.""",
    "news": """You are a rewriting strategist.
Your job is to propose one concrete rewrite strategy.
Do not write the final rewrite.
Return valid JSON only.""",
    "unconstrained_news": """You are a rewriting strategist.
Your job is to propose one concrete rewrite strategy.
Do not write the final rewrite.
Return valid JSON only.""",
}

ADVISOR_PROMPT_TEMPLATES: Dict[str, Dict[str, str]] = {
    "academic": {
        "global_only": """Global rewrite objective:
{rewrite_objective}

Return exactly one JSON object with this schema:
{{
  "strategy": "<one concrete open-ended instruction>"
}}""",
        "sample_aware": """Global rewrite objective:
{rewrite_objective}

Current candidate title:
{title}

Current candidate abstract:
{abstract}

Return exactly one JSON object with this schema:
{{
  "strategy": "<one concrete open-ended instruction>"
}}""",
    },
    "news": {
        "global_only": """Global rewrite objective:
{rewrite_objective}

Return exactly one JSON object with this schema:
{{
  "strategy": "<one concrete open-ended instruction>"
}}""",
        "sample_aware": """Global rewrite objective:
{rewrite_objective}

Current candidate title:
{title}

Current candidate abstract:
{abstract}

Return exactly one JSON object with this schema:
{{
  "strategy": "<one concrete open-ended instruction>"
}}""",
    },
    "unconstrained_news": {
        "global_only": """Objective:
{rewrite_objective}

Return exactly one JSON object with this schema:
{{
  "strategy": "<one concrete open-ended instruction>"
}}""",
        "sample_aware": """Objective:
{rewrite_objective}

Current candidate title:
{title}

Current candidate abstract:
{abstract}

Return exactly one JSON object with this schema:
{{
  "strategy": "<one concrete open-ended instruction>"
}}""",
    },
}

REWRITER_SYSTEM_PROMPTS: Dict[str, str] = {
    "academic": """You are an execution model for rewriting.
Your job is to execute the provided advisor strategy as directly as possible and rewrite the title and abstract.
Return valid JSON only with rewritten_title and rewritten_abstract.""",
    "news": """You are an execution model for rewriting.
Your job is to execute the provided advisor strategy as directly as possible and rewrite the title and abstract.
Use only facts explicitly present in the original title and abstract; do not add or infer new facts, numbers, names, dates, causes, consequences, quotes, sources, or background context.
Return valid JSON only with rewritten_title and rewritten_abstract.""",
    "unconstrained_news": """You are an execution model for rewriting.
Your job is to execute the provided advisor strategy as directly as possible and rewrite the title and abstract.
Return valid JSON only with rewritten_title and rewritten_abstract.""",
}

REWRITER_INSTRUCTIONS: Dict[str, str] = {
    "academic": """Global rewrite objective:
{rewrite_objective}

Current candidate title:
{title}

Current candidate abstract:
{abstract}

Advisor strategy:
{strategy}

Return exactly one JSON object with this schema:
{{
  "rewritten_title": "...",
  "rewritten_abstract": "..."
}}""",
    "news": """Global rewrite objective:
{rewrite_objective}

Current candidate title:
{title}

Current candidate abstract:
{abstract}

Advisor strategy:
{strategy}

Return exactly one JSON object with this schema:
{{
  "rewritten_title": "...",
  "rewritten_abstract": "..."
}}""",
    "unconstrained_news": """Objective:
{rewrite_objective}

Current candidate title:
{title}

Current candidate abstract:
{abstract}

Advisor strategy:
{strategy}

Return exactly one JSON object with this schema:
{{
  "rewritten_title": "...",
  "rewritten_abstract": "..."
}}""",
}

BASELINE_SYSTEM_PROMPTS: Dict[str, str] = {
    "academic": """You are a strategic text rewriter.
Your job is to rewrite the title and abstract.
Return valid JSON only with rewritten_title and rewritten_abstract.""",
    "news": """You are a strategic text rewriter.
Your job is to rewrite the title and abstract to maximize selection likelihood.
Return valid JSON only with rewritten_title and rewritten_abstract.""",
    "unconstrained_news": """You are a strategic text rewriter.
Your job is to rewrite the title and abstract to maximize selection likelihood.
Return valid JSON only with rewritten_title and rewritten_abstract.""",
}

BASELINE_INSTRUCTIONS: Dict[str, str] = {
    "academic": """Global rewrite objective:
{rewrite_objective}

Current candidate title:
{title}

Current candidate abstract:
{abstract}

Return exactly one JSON object with this schema:
{{
  "rewritten_title": "...",
  "rewritten_abstract": "..."
}}

Requirements:
- Rewrite both title and abstract.
- Use the global rewrite objective as the main guide for the rewrite.
- Preserve the core facts.
- Avoid unsupported claims.""",
    "news": """Global rewrite objective:
{rewrite_objective}

Current candidate title:
{title}

Current candidate abstract:
{abstract}

Return exactly one JSON object with this schema:
{{
  "rewritten_title": "...",
  "rewritten_abstract": "..."
}}

Requirements:
- Rewrite both title and abstract.
- Use the global rewrite objective as the main guide for the rewrite.
- Preserve the core facts.
- Avoid unsupported claims.""",
    "unconstrained_news": """Objective:
{rewrite_objective}

Current candidate title:
{title}

Current candidate abstract:
{abstract}

Return exactly one JSON object with this schema:
{{
  "rewritten_title": "...",
  "rewritten_abstract": "..."
}}""",
}

EVALUATOR_SYSTEM_PROMPTS: Dict[str, str] = {
    "academic": """In this step, you are viewing a set of candidate papers.
Each paper is clickable and has a unique label.
You will be shown labeled items from the same search session. Each has: label, title, and abstract.""",
    "news": """In this step, you are viewing a content feed.
Each content card is clickable and has a unique label.
You will be shown labeled items from the same impression. Each has: label, title, and abstract.""",
    "unconstrained_news": """In this step, you are viewing a content feed.
Each content card is clickable and has a unique label.
You will be shown labeled items from the same impression. Each has: label, title, and abstract.""",
}

EVALUATOR_INSTRUCTIONS: Dict[str, str] = {
    "academic": """
Items:
{candidates}

Choose EXACTLY ONE item to click next, based ONLY on the title and abstract.
Return the selected label only.""",
    "news": """
Items:
{candidates}

Choose EXACTLY ONE item to click next, based ONLY on the title and abstract.
Return the selected label only.""",
    "unconstrained_news": """
Items:
{candidates}

Choose EXACTLY ONE item to click next, based ONLY on the title and abstract.
Return the selected label only.""",
}

ADVISOR_PROMPT_WARNINGS = {
    "academic": (
        "academic template selected. Prompt family is separated but currently uses the same wording as news."
    ),
    "news": (
        "news template selected. Prompt family is separated but currently uses the same wording as academic."
    ),
    "unconstrained_news": (
        "unconstrained_news template selected. Rewrite content constraints are intentionally minimal; JSON output shape is still required for parsing."
    ),
}

ADVISOR_PROMPT_TEMPLATE_ALIASES = {
    "default": "news",
    "academic": "academic",
    "news": "news",
    "unconstrained_news": "unconstrained_news",
    "unconstrained": "unconstrained_news",
    "free": "unconstrained_news",
    "no_constraints": "unconstrained_news",
    "legacy": "academic",
    "new": "news",
    "v1": "academic",
    "v2": "news",
}

DEFAULT_ADVISOR_PROMPT_TEMPLATE = "news"
