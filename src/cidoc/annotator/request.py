"""One annotator call: send the prompt, then parse and check the answer."""

from pydantic import ValidationError

from cidoc.annotator.prompt import AnnotatorInput, AnnotatorPrompt
from cidoc.annotator.schema import (
    ANNOTATION_SCHEMA,
    Annotation,
    EvidenceError,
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

    The OpenAI-compatible provider gets the Annotation model, so a JSON-mode answer is
    validated and asked for once more on failure.
    """
    if isinstance(provider, OpenAICompatibleProvider):
        return provider.generate_structured(
            prompt.system, item.user, ANNOTATION_SCHEMA, model_type=Annotation
        )
    return provider.generate_structured(prompt.system, item.user, ANNOTATION_SCHEMA)


def parse_annotation(response: StructuredResponse, item: AnnotatorInput) -> Annotation:
    """The validated annotation, or InvalidAnnotationError.

    Incomplete (truncated, refused) answers, schema mismatches and evidence lines outside
    the excerpt the model was shown are all rejected.
    """
    if not response.complete:
        reason = response.block_reason or response.finish_reason or "unknown"
        raise InvalidAnnotationError(f"incomplete answer ({reason})")
    try:
        annotation = Annotation.model_validate_json(response.text)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(map(str, e['loc'])) or '(root)'}: {e['msg']}" for e in exc.errors()
        )
        raise InvalidAnnotationError(f"schema mismatch: {problems}") from None
    try:
        check_evidence(annotation, item.excerpt.shown_lines)
    except EvidenceError as exc:
        raise InvalidAnnotationError(str(exc)) from None
    return annotation
