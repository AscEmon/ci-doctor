"""Failure taxonomy and the labels.jsonl store.

New labels are appended. `cidoc label edit` rewrites a single line in place (atomically),
leaving every other line untouched.
"""

import json
import os
import random
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

LABELS_FILENAME = "labels.jsonl"
ANNOTATOR_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,31}")
"""A second annotator's name: it becomes part of a file name (labels_<name>.jsonl)."""


def annotator_filename(name: str) -> str:
    """labels_<name>.jsonl for a valid name; raises ValueError otherwise."""
    if name == MAIN_ANNOTATOR:
        raise ValueError(f"annotator name {name!r} is reserved for the main labeler")
    if not ANNOTATOR_NAME.fullmatch(name):
        raise ValueError(
            f"annotator name {name!r} must be 1-32 lowercase letters, digits, '_' or '-'"
            " and start with a letter or digit"
        )
    return f"labels_{name}.jsonl"


# Single keypress -> category. Order follows the taxonomy in the project spec.
CATEGORY_KEYS: dict[str, str] = {
    "1": "dependency_resolution",
    "2": "gradle_agp_config",
    "3": "native_compile",
    "4": "dart_compile",
    "5": "analyzer_lint",
    "6": "test_failure",
    "7": "signing_secrets",
    "8": "toolchain_version",
    "9": "ios_build",
    "0": "infra_flaky",
    "t": "timeout_resource",
    "c": "ci_config",  # added in the Phase 0 wrap-up, after the first 44 labels
    "r": "store_release",  # added with guideline v3
    "o": "other",
}

# Every category, in menu order. The one list other code (e.g. an analyzer's output
# schema) should take its enum from. Categories are only ever added, never renamed or
# removed, so existing labels stay valid.
CATEGORIES: tuple[str, ...] = tuple(CATEGORY_KEYS.values())

CATEGORY_HINTS: dict[str, str] = {
    "native_compile": "kotlin/java/c++",
    "toolchain_version": "flutter/java/xcode version mismatch",
    "ios_build": "cocoapods/xcode",
    "infra_flaky": "network, runner, cache",
    "ci_config": "workflow, CI scripts, runner setup, secrets not passed",
    "store_release": "store/registry rejected the upload",
}

CONFIDENCE_LEVELS = (1, 2, 3)

SKIP_CATEGORY = "skip"
"""A recorded skip: the cause is not visible. Written by `cidoc label` (main labeler,
from the commit that added MAIN_ANNOTATOR on; earlier skips left no record), by a second
annotator and by the LLM annotator. Not a taxonomy category, so eval and newest_labels
ignore it."""
MAIN_ANNOTATOR = "main"
"""The annotator name on the main labeler's skip records; reserved for second annotators."""

# Which evaluation set a label belongs to (see the guideline's "Splits and integrity").
# - dev: tunes the prompt and guideline. Labels written before splits existed have no
#   "split" field and are read as "dev".
# - test1: the first test batch; seen, reported as-is, never tuned on.
# - test2: labeled after the guideline and prompt are frozen; the default for new labels.
DEV_SPLIT = "dev"
TEST1_SPLIT = "test1"
TEST2_SPLIT = "test2"
SPLITS = (DEV_SPLIT, TEST1_SPLIT, TEST2_SPLIT)
LEGACY_SPLITS = {"test": TEST1_SPLIT}
"""Old split names and what they are read as: the single "test" batch became test1."""


def normalize_split(split: str) -> str:
    return LEGACY_SPLITS.get(split, split)


@dataclass(frozen=True)
class Label:
    job_id: int
    repo: str
    run_id: int
    category: str
    root_cause: str
    evidence_lines: list[int]
    confidence: int
    log_path: str
    labeled_at: str
    hint: str | None = None
    """Category the rule-based hint suggested, or None if there was no hint."""
    hint_accepted: bool | None = None
    """Whether `category` equals `hint` as first labeled; None when there was no hint.

    Not updated by later edits, so it keeps measuring the decision made with the hint on
    screen.
    """
    edited_at: str | None = None
    """When the label was last changed with `cidoc label edit`; None if never."""
    split: str = DEV_SPLIT
    """Evaluation set (one of SPLITS); missing is read as "dev", legacy "test" as "test1"."""
    annotator: str | None = None
    """Who labeled it when not the primary labeler (a second annotator); None otherwise."""
    repeat: int | None = None
    """LLM annotator only: which of the --repeats runs (0 is the primary label)."""
    prompt_version: str | None = None
    """LLM annotator only: the annotator prompt version that produced it."""
    rule: str | None = None
    """LLM annotator only: the decision question and definition it cited."""
    model_family: str | None = None
    """LLM annotator only: the model's family (gemini, qwen, llama, ...), for reporting."""
    seconds: float | None = None
    """Second annotator only: seconds from showing the job to the answer (label or skip)."""
    warnings: list[str] | None = None
    """LLM annotator only: what was changed to accept its answer (e.g. evidence lines cut)."""
    prompt_tokens: int | None = None
    """LLM annotator only: prompt tokens the server reported for the answer (None if it
    reported none). Shows whether the server saw the whole prompt."""


def label_from_record(record: dict[str, Any]) -> Label:
    """Build a Label, ignoring fields it doesn't know (e.g. added by a newer version).

    Raises TypeError if a required field is missing, AttributeError if not an object.
    """
    known = {f.name for f in fields(Label)}
    values = {k: v for k, v in record.items() if k in known}
    if isinstance(values.get("split"), str):
        values["split"] = normalize_split(values["split"])
    return Label(**values)


def load_labels(path: Path, on_bad_line: Callable[[int], None] | None = None) -> list[Label]:
    """Read every label. Unparseable lines (e.g. a write cut short by a crash) are skipped."""
    if not path.exists():
        return []
    labels: list[Label] = []
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                labels.append(label_from_record(json.loads(line)))
            except (json.JSONDecodeError, TypeError, AttributeError):
                if on_bad_line:
                    on_bad_line(lineno)
    return labels


def newest_labels(labels: list[Label]) -> dict[int, Label]:
    """The newest label per job, in file order of those newest labels.

    Records whose category is not in the taxonomy (e.g. a skip) are ignored, as are LLM
    repeats other than 0: repeat 0 is an LLM annotator's primary label.
    """
    newest: dict[int, Label] = {}
    for label in labels:
        if label.category in CATEGORIES and label.repeat in (None, 0):
            newest.pop(label.job_id, None)  # keep file order of the newest
            newest[label.job_id] = label
    return newest


def agreement_sample(labels: dict[int, Label], split: str, n: int, seed: int | None) -> list[Label]:
    """A fixed random sample of up to n labels in `split`, for a second annotator.

    Drawn from the labels sorted by job id, so the same labels file and seed always give
    the same sample, whatever order the file is in. Returned in job id order.
    """
    pool = sorted(
        (lbl for lbl in labels.values() if lbl.split == split), key=lambda lbl: lbl.job_id
    )
    rng = random.Random(seed)  # noqa: S311 - sampling only, not security
    picked = rng.sample(pool, min(n, len(pool)))
    return sorted(picked, key=lambda lbl: lbl.job_id)


def skip_record(
    c_job_id: int,
    repo: str,
    run_id: int,
    log_path: str,
    labeled_at: str,
    split: str,
    annotator: str,
    seconds: float | None,
) -> Label:
    """The record a second annotator's skip writes: no cause, evidence or confidence."""
    return Label(
        job_id=c_job_id,
        repo=repo,
        run_id=run_id,
        category=SKIP_CATEGORY,
        root_cause="",
        evidence_lines=[],
        confidence=0,
        log_path=log_path,
        labeled_at=labeled_at,
        split=split,
        annotator=annotator,
        seconds=seconds,
    )


def append_label(path: Path, label: Label) -> None:
    """Append one label and fsync, so a crash right after never loses a finished label."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(asdict(label), ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


# Fields `cidoc label edit` may change; everything else on the line is kept as is.
EDITABLE_FIELDS = ("category", "root_cause", "evidence_lines", "confidence")


class LabelNotFoundError(LookupError):
    pass


@dataclass(frozen=True)
class StoredLabel:
    line_index: int
    """0-based index of the line in labels.jsonl."""
    record: dict[str, Any]
    """The line's JSON object, with any fields this version doesn't know about."""

    @property
    def label(self) -> Label:
        return label_from_record(self.record)


def find_label(path: Path, job_id: int | None = None, include_skips: bool = False) -> StoredLabel:
    """The newest label for `job_id`, or the newest label overall when job_id is None.

    Skip records are passed over unless `include_skips` (for turning a skip into a label
    with `label edit <job_id>`). Raises LabelNotFoundError if there is none.
    """
    if not path.exists():
        raise LabelNotFoundError(f"no labels yet ({path} does not exist)")
    found: StoredLabel | None = None
    with path.open(encoding="utf-8") as fh:
        for index, line in enumerate(fh):
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(record, dict) or "job_id" not in record:
                continue
            if record.get("category") == SKIP_CATEGORY and not include_skips:
                continue
            if job_id is None or record["job_id"] == job_id:
                found = StoredLabel(index, record)
    if found is None:
        what = "no labels" if job_id is None else f"no label for job {job_id}"
        raise LabelNotFoundError(f"{what} in {path}")
    return found


def replace_label_line(path: Path, line_index: int, record: dict[str, Any]) -> None:
    """Rewrite one line of labels.jsonl atomically; every other line is kept byte for byte.

    Writes a temp file in the same directory, fsyncs it, then renames it over the
    original, so a crash leaves either the old file or the new one, never a mix.
    """
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    lines[line_index] = json.dumps(record, ensure_ascii=False) + "\n"
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.writelines(lines)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def parse_evidence(text: str, max_line: int) -> list[int]:
    """Parse '12, 40,41' into sorted unique line numbers. Raises ValueError if invalid."""
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if not parts:
        raise ValueError("enter at least one line number")
    numbers: set[int] = set()
    for part in parts:
        if not part.isdigit():
            raise ValueError(f"{part!r} is not a line number")
        number = int(part)
        if not 1 <= number <= max_line:
            raise ValueError(f"{number} is outside 1..{max_line}")
        numbers.add(number)
    return sorted(numbers)
