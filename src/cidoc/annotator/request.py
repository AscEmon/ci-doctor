"""One annotator call: send the prompt, then parse and check the answer."""

import json
from dataclasses import dataclass, field

from pydantic import ValidationError

from cidoc.annotator.prompt import AnnotatorInput, AnnotatorPrompt
from cidoc.annotator.schema import (
    ANNOTATION_SCHEMA,
    Annotation,
    EvidenceError,
    LenientAnnotation,
    cap_evidence,
    check_evidence,
)
from cidoc.llm.base import LLMProvider, StructuredResponse
from cidoc.llm.openai_compat import OpenAICompatibleProvider


class InvalidAnnotationError(ValueError):
    """The model's answer is not a usable annotation; the message says why."""


def request_annotation(
    provider: LLMProvider, prompt: AnnotatorPrompt, item: AnnotatorInput
) -> StructuredResponse:
    """One structured call. Raises LLMError on API failure.

    The OpenAI-compatible provider gets the annotation model (LenientAnnotation: any
    number of evidence lines, which parse_annotation caps), so a JSON-mode answer is
    validated and asked for once more on failure.
    """
    if isinstance(provider, OpenAICompatibleProvider):
        return provider.generate_structured(
            prompt.system, item.user, ANNOTATION_SCHEMA, model_type=LenientAnnotation
        )
    return provider.generate_structured(prompt.system, item.user, ANNOTATION_SCHEMA)


@dataclass(frozen=True)
class ParsedAnnotation:
    annotation: Annotation
    warnings: list[str] = field(default_factory=list)
    """What was changed to accept the answer (e.g. evidence lines dropped)."""


def parse_annotation(response: StructuredResponse, item: AnnotatorInput) -> ParsedAnnotation:
    """The validated annotation with any warnings, or InvalidAnnotationError.

    More than EVIDENCE_MAX evidence lines are cut to the first ones, with a warning.
    Incomplete (truncated, refused) answers, schema mismatches and kept evidence lines
    outside the excerpt the model was shown are rejected.
    """
    if not response.complete:
        reason = response.block_reason or response.finish_reason or "unknown"
        raise InvalidAnnotationError(f"incomplete answer ({reason})")
    try:
        data = json.loads(response.text)
    except ValueError as exc:
        raise InvalidAnnotationError(f"schema mismatch: invalid JSON: {exc}") from None
    if not isinstance(data, dict):
        raise InvalidAnnotationError(
            f"schema mismatch: expected an object, got {type(data).__name__}"
        )
    data, warnings = cap_evidence(data)
    try:
        annotation = Annotation.model_validate(data)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(map(str, e['loc'])) or '(root)'}: {e['msg']}" for e in exc.errors()
        )
        raise InvalidAnnotationError(f"schema mismatch: {problems}") from None
    try:
        check_evidence(annotation, item.excerpt.shown_lines)
    except EvidenceError as exc:
        raise InvalidAnnotationError(str(exc)) from None
    return ParsedAnnotation(annotation, warnings)
