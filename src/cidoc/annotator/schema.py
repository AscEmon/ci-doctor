"""What the LLM annotator must return: a JSON schema for the model and a pydantic model to check it.

The annotator labels like a human: the taxonomy categories plus "skip" (cause not
visible), and confidence on the guideline's 1-3 scale. It is a measurement tool, not
the analyzer, so it has no suggested_fix.
"""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, field_validator, model_validator

from cidoc.labeling.labels import CATEGORIES, CONFIDENCE_LEVELS, SKIP_CATEGORY

SKIP = SKIP_CATEGORY
ANNOTATOR_CATEGORIES: tuple[str, ...] = (*CATEGORIES, SKIP)
ROOT_CAUSE_MAX_CHARS = 200
RULE_MAX_CHARS = 200
EVIDENCE_MAX = 4

ANNOTATION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "category": {
            "type": "string",
            "enum": list(ANNOTATOR_CATEGORIES),
            "description": 'A taxonomy category, or "skip" when the log does not show the cause.',
        },
        "root_cause": {
            "type": "string",
            "description": f'"<what failed>: <why>", at most {ROOT_CAUSE_MAX_CHARS} characters.',
        },
        "evidence_lines": {
            "type": "array",
            "items": {"type": "integer"},
            "description": f"1 to {EVIDENCE_MAX} log line numbers (the N in 'LN|').",
        },
        "confidence": {
            "type": "integer",
            "enum": list(CONFIDENCE_LEVELS),
            "description": "1-3; 3 only if the log alone proves both cause and category.",
        },
        "rule": {
            "type": "string",
            "description": "Decision question number and category definition that decided it.",
        },
    },
    "required": ["category", "root_cause", "evidence_lines", "confidence", "rule"],
}


class Annotation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    category: str
    root_cause: str = Field(min_length=1, max_length=ROOT_CAUSE_MAX_CHARS)
    evidence_lines: list[PositiveInt] = Field(max_length=EVIDENCE_MAX)
    confidence: int
    rule: str = Field(min_length=1, max_length=RULE_MAX_CHARS)

    @field_validator("category")
    @classmethod
    def _known_category(cls, value: str) -> str:
        if value not in ANNOTATOR_CATEGORIES:
            raise ValueError(f"must be one of: {', '.join(ANNOTATOR_CATEGORIES)}")
        return value

    @field_validator("confidence")
    @classmethod
    def _confidence_scale(cls, value: int) -> int:
        if value not in CONFIDENCE_LEVELS:
            raise ValueError(f"must be one of {list(CONFIDENCE_LEVELS)}")
        return value

    @field_validator("root_cause", "rule")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return " ".join(value.split())

    @model_validator(mode="after")
    def _evidence_unless_skip(self) -> "Annotation":
        if self.category != SKIP and not self.evidence_lines:
            raise ValueError("evidence_lines needs 1 to 4 line numbers unless category is skip")
        return self


class LenientAnnotation(Annotation):
    """Annotation with any number of evidence lines: what an answer may contain before
    cap_evidence keeps the first EVIDENCE_MAX. Used to check JSON-mode answers, so a
    long evidence list does not cost a retry."""

    evidence_lines: list[PositiveInt]


def cap_evidence(data: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """`data` with at most EVIDENCE_MAX evidence lines (the first ones, in the order given),
    and a warning when some were dropped. Anything else is left for validation."""
    lines = data.get("evidence_lines")
    if not isinstance(lines, list) or len(lines) <= EVIDENCE_MAX:
        return data, []
    warning = (
        f"evidence_lines had {len(lines)} entries; kept the first {EVIDENCE_MAX}"
        f" {lines[:EVIDENCE_MAX]}"
    )
    return {**data, "evidence_lines": lines[:EVIDENCE_MAX]}, [warning]


class EvidenceError(ValueError):
    """Evidence lines the annotator was not shown."""


def check_evidence(annotation: Annotation, shown_lines: frozenset[int]) -> None:
    """EvidenceError if any evidence line was not in the excerpt the annotator saw.

    A line it never saw cannot show the cause directly: citing one is a guess.
    """
    unseen = sorted(set(annotation.evidence_lines) - shown_lines)
    if unseen:
        raise EvidenceError(f"evidence_lines {unseen} were not in the log excerpt shown")
