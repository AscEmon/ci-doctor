"""Run the LLM annotator over jobs and append its labels to labels_<annotator>.jsonl.

Never data/labels.jsonl: the output path goes through guard_output_path before the file
is opened, and the annotator reads the human labels only to pick jobs (ids and split),
never to build a prompt.
"""

import hashlib
import json
import os
import re
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path

from cidoc.analyze.costguard import CallEstimate, CostGuard, estimate_call
from cidoc.analyze.preprocess import estimate_tokens
from cidoc.annotator.cache import AnnotationCache, CachedAnswer, annotation_key, input_hash
from cidoc.annotator.prompt import AnnotatorInput, AnnotatorPrompt, FixSummary
from cidoc.annotator.request import InvalidAnnotationError, parse_annotation, request_annotation
from cidoc.annotator.schema import Annotation
from cidoc.labeling.labels import LABELS_FILENAME, Label, annotator_filename, load_labels
from cidoc.labeling.session import Candidate
from cidoc.llm.base import LLMError, LLMProvider, StructuredResponse, UsageLimitError
from cidoc.llm.openai_compat import PromptTruncatedError

LLM_PREFIX = "llm-"
_UNSAFE = re.compile(r"[^a-z0-9_-]+")
NAME_MAX_CHARS = 32
HASH_CHARS = 8


def llm_annotator_name(provider: str, model: str) -> str:
    """ "llm-<provider>-<model>", lowercased, other characters as "-", at most 32 chars.

    A name that has to be cut ends in a hash of the full one, so two long model names
    never share an output file. Also a valid labels_<name>.jsonl name.
    """
    raw = f"{LLM_PREFIX}{provider}-{model}".lower()
    name = _UNSAFE.sub("-", raw).strip("-")
    if len(name) <= NAME_MAX_CHARS:
        return name
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:HASH_CHARS]
    head = name[: NAME_MAX_CHARS - HASH_CHARS - 1].rstrip("-_")
    return f"{head}-{digest}"


# Checked in order against the lowercased model name with any "org/" prefix removed.
_FAMILIES: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (family, re.compile(pattern))
    for family, pattern in (
        ("gemini", r"^gemini"),
        ("gemma", r"^gemma"),
        ("openai", r"^(gpt|o\d|chatgpt)"),
        ("claude", r"^claude"),
        ("llama", r"^(llama|meta-llama|codellama)"),
        ("qwen", r"^(qwen|qwq)"),
        ("mistral", r"^(mistral|mixtral|codestral|ministral|magistral)"),
        ("deepseek", r"^deepseek"),
        ("phi", r"^phi"),
    )
)
ANALYZER_FAMILY = "gemini"
"""The family of the system under test (the analyzer)."""


def model_family(model: str) -> str:
    """The model family from its name ("qwen2.5:7b" -> "qwen"), or "unknown"."""
    bare = model.lower().rsplit("/", 1)[-1]
    return next((family for family, rx in _FAMILIES if rx.match(bare)), "unknown")


class ProtectedPathError(ValueError):
    """The output path is (or points at) the human labels file."""


def guard_output_path(path: Path, data_dir: Path) -> Path:
    """`path`, unless writing there could touch data/labels.jsonl; then ProtectedPathError.

    Refuses the name labels.jsonl anywhere, the resolved path of data/labels.jsonl, and
    any existing file that is the same file (a symlink or hard link to it).
    """
    protected = data_dir / LABELS_FILENAME
    if path.name == LABELS_FILENAME or path.resolve() == protected.resolve():
        raise ProtectedPathError(f"refusing to write LLM labels to {path}: human labels file")
    if path.exists() and protected.exists() and os.path.samefile(path, protected):
        raise ProtectedPathError(f"refusing to write LLM labels to {path}: it is {protected}")
    return path


def append_llm_label(path: Path, data_dir: Path, label: Label) -> None:
    """Append one LLM label and fsync. The only place the annotator writes labels."""
    guard_output_path(path, data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(asdict(label), ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


@dataclass(frozen=True)
class PurgePlan:
    """What --purge deletes for one LLM annotator."""

    annotator: str
    label_file: Path | None
    """Its labels_<annotator>.jsonl, if it exists."""
    labels: int
    cache_files: list[Path]
    prompt_versions: list[str]
    """Prompt versions seen in the labels and cache entries."""

    @property
    def empty(self) -> bool:
        return self.label_file is None and not self.cache_files


def plan_purge(data_dir: Path, annotator: str, model: str) -> PurgePlan:
    """Find an LLM annotator's output file and its cache entries (all prompt versions).

    ProtectedPathError for a name that is not an LLM annotator's or a file that is (or
    links to) data/labels.jsonl.
    """
    if not annotator.startswith(LLM_PREFIX):
        raise ProtectedPathError(f"refusing to purge {annotator!r}: not an LLM annotator")
    path = guard_output_path(data_dir / annotator_filename(annotator), data_dir)
    labels = load_labels(path) if path.exists() else []
    cache = AnnotationCache.in_data_dir(data_dir)
    found = list(cache.entries_for(annotator, model))
    versions = {lbl.prompt_version or "?" for lbl in labels}
    versions |= {str(entry.get("prompt_version") or "?") for _, entry in found}
    return PurgePlan(
        annotator=annotator,
        label_file=path if path.exists() else None,
        labels=len(labels),
        cache_files=[p for p, _ in found],
        prompt_versions=sorted(versions),
    )


def purge(plan: PurgePlan, data_dir: Path) -> None:
    """Delete what `plan` lists. The label file is checked against the guard again."""
    if plan.label_file is not None:
        guard_output_path(plan.label_file, data_dir).unlink(missing_ok=True)
    for path in plan.cache_files:
        path.unlink(missing_ok=True)


class MixedPromptVersionError(ValueError):
    """The output file holds labels from another prompt version."""


def done_entries(path: Path, prompt_version: str) -> set[tuple[int, int]]:
    """(job_id, repeat) pairs already in the output file, for resuming.

    MixedPromptVersionError if any label there came from another prompt version: one
    file is one experiment.
    """
    labels = load_labels(path)
    others = sorted({lbl.prompt_version or "?" for lbl in labels} - {prompt_version})
    if others:
        raise MixedPromptVersionError(
            f"{path} has labels from prompt version(s) {', '.join(others)}, not"
            f" {prompt_version}; move it aside or use another annotator name"
        )
    return {(lbl.job_id, lbl.repeat or 0) for lbl in labels}


@dataclass(frozen=True)
class AnnotationTask:
    candidate: Candidate
    split: str
    """The job's split, copied from its human label (so agreement compares like with like)."""
    log_text: str
    fix: FixSummary | None = None


@dataclass(frozen=True)
class ItemFailure:
    job_id: int
    repeat: int
    reason: str
    api_error: bool
    """True for an API failure (not cached; the next run retries)."""


@dataclass
class RunSummary:
    labeled: int = 0
    cached: int = 0
    """Labels written from cached answers: no call."""
    already_done: int = 0
    calls: int = 0
    truncated: int = 0
    """Answers rejected because the server cut the prompt (counted in failures too)."""
    truncated_max_expected: int = 0
    """Largest estimated prompt (tokens) among the truncated ones, to size the context."""
    failures: list[ItemFailure] = field(default_factory=list)


CAP_MIN_CALLS = 3
"""Calls reporting the same prompt_tokens for differently sized prompts that mean a cap."""


class ContextCapError(LLMError):
    """Several calls with different prompts were counted at the same number of prompt
    tokens: the server cuts every prompt to a fixed context window. Every answer from
    this server is suspect, including those that passed the truncation ratio check."""

    def __init__(self, cap: int, calls: int, max_expected: int, summary: "RunSummary") -> None:
        super().__init__(f"server context window is capped at ~{cap} tokens")
        self.cap = cap
        self.calls = calls
        self.max_expected = max_expected
        """Largest estimated prompt seen, to size the context window."""
        self.summary = summary
        """What the run did before it stopped."""


@dataclass
class CapDetector:
    """Watches the server's prompt_tokens against our estimates, call by call."""

    min_calls: int = CAP_MIN_CALLS
    _estimates: dict[int, list[int]] = field(default_factory=dict)
    max_expected: int = 0

    def add(self, counted: int, expected: int) -> int | None:
        """The capped size once `min_calls` calls were counted at `counted` tokens while
        our estimates for them differ; else None. A server that reports 0 is ignored."""
        self.max_expected = max(self.max_expected, expected)
        if counted <= 0:
            return None
        seen = self._estimates.setdefault(counted, [])
        seen.append(expected)
        if len(seen) >= self.min_calls and len(set(seen)) > 1:
            return counted
        return None


@dataclass(frozen=True)
class RunContext:
    provider: LLMProvider
    prompt: AnnotatorPrompt
    cache: AnnotationCache
    annotator: str
    out_path: Path
    data_dir: Path
    clock: Callable[[], datetime]
    guard: CostGuard | None = None
    refresh: bool = False
    retry_invalid: bool = False
    """Ignore cached answers that failed validation and ask again."""


def _item_key(
    prompt: AnnotatorPrompt, task: AnnotationTask, model: str, repeat: int
) -> tuple[AnnotatorInput, str]:
    item = prompt.build(task.candidate, task.log_text, task.fix)
    key = annotation_key(
        prompt.version, task.candidate.job_id, model, repeat, input_hash(item.user)
    )
    return item, key


@dataclass(frozen=True)
class AnnotationPlan:
    calls: list[CallEstimate]
    """One per (job, repeat) that would call the model."""
    cached: int
    already_done: int


def plan_annotation(
    prompt: AnnotatorPrompt,
    cache: AnnotationCache,
    model: str,
    out_path: Path,
    data_dir: Path,
    tasks: Iterable[AnnotationTask],
    repeats: int,
    retry_invalid: bool = False,
) -> AnnotationPlan:
    """What run_annotation would do, without calling the model (for --dry-run)."""
    guard_output_path(out_path, data_dir)
    done = done_entries(out_path, prompt.version)
    calls: list[CallEstimate] = []
    cached = already = 0
    for task in tasks:
        for repeat in range(repeats):
            if (task.candidate.job_id, repeat) in done:
                already += 1
                continue
            item, key = _item_key(prompt, task, model, repeat)
            hit = cache.get(key)
            if hit is not None:
                hit = reparse_cached(hit, item)
            if hit is not None and not (retry_invalid and hit.annotation is None):
                cached += 1
            else:
                calls.append(estimate_call(prompt.system, item.user))
    return AnnotationPlan(calls, cached, already)


def reparse_cached(hit: CachedAnswer, item: AnnotatorInput) -> CachedAnswer:
    """A cached invalid answer parsed again with the current rules, from its raw text.

    Lets a more lenient rule (e.g. capping evidence lines) accept old answers without a
    new model call. Incomplete answers and entries without raw text stay invalid
    (--retry-invalid re-asks them). Valid answers are returned unchanged.
    """
    if hit.annotation is not None or not hit.text:
        return hit
    if (hit.failure or "").startswith("incomplete answer"):
        return hit
    response = StructuredResponse(hit.text, True, "stop", None, hit.usage)
    try:
        parsed = parse_annotation(response, item)
    except InvalidAnnotationError as exc:
        return replace(hit, failure=str(exc))
    return CachedAnswer(parsed.annotation, None, hit.text, hit.usage, parsed.warnings)


def _meta(
    ctx: RunContext, task: AnnotationTask, repeat: int, item: AnnotatorInput
) -> dict[str, object]:
    return {
        "prompt_version": ctx.prompt.version,
        "annotator": ctx.annotator,
        "job_id": task.candidate.job_id,
        "model": ctx.provider.model,
        "repeat": repeat,
        "input_hash": input_hash(item.user),
    }


def _ask(
    ctx: RunContext, task: AnnotationTask, repeat: int, item: AnnotatorInput, key: str
) -> tuple[CachedAnswer, bool]:
    """(answer, from_cache). Raises LLMError (not cached) or BudgetExceededError."""
    if not ctx.refresh:
        hit = ctx.cache.get(key)
        if hit is not None:
            reparsed = reparse_cached(hit, item)
            if reparsed.annotation is not None and hit.annotation is None:
                ctx.cache.put(key, reparsed, _meta(ctx, task, repeat, item))  # now valid
            if not (ctx.retry_invalid and reparsed.annotation is None):
                return reparsed, True
    if ctx.guard is not None:
        ctx.guard.check(estimate_call(ctx.prompt.system, item.user))
    response = request_annotation(ctx.provider, ctx.prompt, item)
    if ctx.guard is not None:
        ctx.guard.charge(response)
    try:
        parsed = parse_annotation(response, item)
        answer = CachedAnswer(
            parsed.annotation, None, response.text, response.usage, parsed.warnings
        )
    except InvalidAnnotationError as exc:
        answer = CachedAnswer(None, str(exc), response.text, response.usage)
    ctx.cache.put(key, answer, _meta(ctx, task, repeat, item))
    return answer, False


def to_label(
    ctx: RunContext,
    task: AnnotationTask,
    repeat: int,
    a: Annotation,
    warnings: list[str] | None = None,
    prompt_tokens: int = 0,
) -> Label:
    c = task.candidate
    return Label(
        job_id=c.job_id,
        repo=c.repo,
        run_id=c.run_id,
        category=a.category,
        root_cause=a.root_cause,
        evidence_lines=list(a.evidence_lines),
        confidence=a.confidence,
        log_path=c.log_path,
        labeled_at=ctx.clock().isoformat(),
        split=task.split,
        annotator=ctx.annotator,
        repeat=repeat,
        prompt_version=ctx.prompt.version,
        rule=a.rule,
        model_family=model_family(ctx.provider.model),
        warnings=warnings or None,
        prompt_tokens=prompt_tokens or None,
    )


def run_annotation(
    ctx: RunContext,
    tasks: Iterable[AnnotationTask],
    repeats: int,
    on_item: Callable[[AnnotationTask, int, str], None] | None = None,
) -> RunSummary:
    """Annotate each task `repeats` times (repeat 0 first), skipping pairs already written.

    An API error is recorded and the run goes on; BudgetExceededError and UsageLimitError
    (usage limit or daily quota used up) stop it, and so does ContextCapError (before
    the answer that revealed the cap is written).
    `on_item(task, repeat, outcome)` reports progress.
    """
    guard_output_path(ctx.out_path, ctx.data_dir)
    done = done_entries(ctx.out_path, ctx.prompt.version)
    summary = RunSummary()
    caps = CapDetector()

    def watch(counted: int, expected: int) -> None:
        cap = caps.add(counted, expected)
        if cap is not None:
            raise ContextCapError(cap, caps.min_calls, caps.max_expected, summary)

    for task in tasks:
        job_id = task.candidate.job_id
        for repeat in range(repeats):
            if (job_id, repeat) in done:
                summary.already_done += 1
                continue
            item, key = _item_key(ctx.prompt, task, ctx.provider.model, repeat)
            expected = estimate_tokens(ctx.prompt.system) + estimate_tokens(item.user)
            try:
                answer, cached = _ask(ctx, task, repeat, item, key)
            except PromptTruncatedError as exc:
                # An answer to a cut prompt: invalid, billed, and not cached (a bigger
                # context window or a smaller --token-budget can fix it).
                if ctx.guard is not None:
                    ctx.guard.charge_usage(exc.usage)
                summary.calls += 1
                summary.truncated += 1
                summary.truncated_max_expected = max(summary.truncated_max_expected, exc.expected)
                summary.failures.append(ItemFailure(job_id, repeat, str(exc), api_error=False))
                if on_item:
                    on_item(task, repeat, f"invalid: {exc}")
                watch(exc.counted, expected)
                continue
            except UsageLimitError:
                raise  # every later call would fail too: stop, labels so far are kept
            except LLMError as exc:
                summary.failures.append(ItemFailure(job_id, repeat, str(exc), api_error=True))
                if on_item:
                    on_item(task, repeat, f"API error: {exc}")
                continue
            summary.calls += not cached
            if not cached:
                watch(answer.usage.input_tokens, expected)
            if answer.annotation is None:
                reason = answer.failure or "invalid answer"
                summary.failures.append(ItemFailure(job_id, repeat, reason, api_error=False))
                if on_item:
                    on_item(task, repeat, f"invalid: {reason}")
                continue
            append_llm_label(
                ctx.out_path,
                ctx.data_dir,
                to_label(
                    ctx, task, repeat, answer.annotation, answer.warnings, answer.usage.input_tokens
                ),
            )
            summary.labeled += 1
            summary.cached += cached
            if on_item:
                note = (" (cached)" if cached else "") + "".join(
                    f"; warning: {w}" for w in answer.warnings
                )
                on_item(task, repeat, answer.annotation.category + note)
    return summary
