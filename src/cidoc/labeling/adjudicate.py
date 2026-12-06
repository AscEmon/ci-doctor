"""Adjudication of disagreements between two human annotators: labels_adjudicated.jsonl.

For every job of a sample manifest that both A and B answered:
- same category (neither skipped): copied automatically, resolved_to "agreed";
- different categories, or either skipped: shown to the adjudicator with the log and both
  answers (category, root cause, confidence), who picks the final category, who was right
  (a, b, new or skip) and a one-line reason.

Only the two annotators' answers are ever shown: no model prediction, no rule hint, no
LLM annotator label (an LLM annotator's file is refused as input).

Records are Label lines (so `cidoc eval --labels` and `cidoc agreement` read them) with
two extra fields, resolved_to and reason; labeled_at is the timestamp. Writes never touch
labels.jsonl or either input file.
"""

import json
import os
import sqlite3
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.text import Text

from cidoc.labeling.labels import (
    CATEGORY_KEYS,
    LABELS_FILENAME,
    SKIP_CATEGORY,
    Label,
)
from cidoc.labeling.session import (
    SKIP_KEY,
    TOGGLE_VIEW_KEY,
    Ask,
    Getch,
    QuitRequestedError,
    ViewToggle,
    ask_until_valid,
    candidate_for_label,
    parse_root_cause,
    read_key,
    render_header,
    render_menu,
)
from cidoc.logview import build_focus_view, build_view, read_log

ADJUDICATED_FILENAME = "labels_adjudicated.jsonl"
ADJUDICATOR = "adjudicated"
"""The annotator name on adjudicated records (and what `cidoc agreement` calls the file)."""

AGREED = "agreed"
RESOLUTIONS = ("a", "b", "new", "skip")
"""What an adjudicated disagreement resolved to; AGREED is the automatic copy."""
WHO_KEYS = {"a": "a", "b": "b", "n": "new", "s": "skip"}
WHO_HELP = {
    "a": "A was right",
    "b": "B was right",
    "n": "new, neither",
    "s": "skip, cause not visible",
}


class ProtectedPathError(ValueError):
    """The adjudication output would overwrite labels.jsonl or an input file."""


class LLMLabelsError(ValueError):
    """An input file holds LLM annotator labels, which adjudication never shows."""


def guard_adjudication_output(out: Path, inputs: Sequence[Path], data_dir: Path) -> Path:
    """`out`, unless writing there could touch labels.jsonl or an input; else raise.

    Refuses the name labels.jsonl anywhere, data/labels.jsonl by resolved path, any input
    by resolved path, and any existing file that is the same file (symlink, hard link).
    """
    protected = [data_dir / LABELS_FILENAME, *inputs]
    if out.name == LABELS_FILENAME:
        raise ProtectedPathError(f"refusing to write adjudications to {out}: human labels file")
    for path in protected:
        same = out.resolve() == path.resolve() or (
            out.exists() and path.exists() and os.path.samefile(out, path)
        )
        if same:
            raise ProtectedPathError(f"refusing to write adjudications to {out}: it is {path}")
    return out


def check_human_labels(path: Path, labels: Sequence[Label]) -> None:
    """Raise LLMLabelsError when the file holds LLM annotator labels."""
    if any(lbl.prompt_version or lbl.model_family or lbl.repeat is not None for lbl in labels):
        raise LLMLabelsError(
            f"{path} holds LLM annotator labels; adjudication compares two human annotators"
            " and never shows model output."
        )


def answers(labels: Sequence[Label]) -> dict[int, Label]:
    """Newest answer per job, "skip" included (a newer skip replaces an older label)."""
    newest: dict[int, Label] = {}
    for label in labels:
        if label.category in (*CATEGORY_KEYS.values(), SKIP_CATEGORY):
            newest.pop(label.job_id, None)
            newest[label.job_id] = label
    return newest


@dataclass(frozen=True)
class Pair:
    job_id: int
    a: Label
    b: Label

    @property
    def agreed(self) -> bool:
        return self.a.category == self.b.category and self.a.category != SKIP_CATEGORY


@dataclass(frozen=True)
class Plan:
    pairs: list[Pair]
    """Manifest jobs both answered, in manifest order."""
    unanswered: list[int]
    """Manifest jobs A or B has not answered: not adjudicated."""

    @property
    def agreed(self) -> list[Pair]:
        return [p for p in self.pairs if p.agreed]

    @property
    def disputed(self) -> list[Pair]:
        return [p for p in self.pairs if not p.agreed]


def plan(a: dict[int, Label], b: dict[int, Label], job_ids: Sequence[int]) -> Plan:
    pairs = [Pair(j, a[j], b[j]) for j in job_ids if j in a and j in b]
    unanswered = [j for j in job_ids if j not in a or j not in b]
    return Plan(pairs, unanswered)


def adjudicated_record(
    pair: Pair, category: str, resolved_to: str, reason: str, root_cause: str, now: datetime
) -> dict[str, Any]:
    """The line written for one job: a Label plus resolved_to and reason.

    Evidence and confidence come from the side agreed with (A when both agreed); a new
    category has none, and a skip has neither root cause nor evidence.
    """
    source = pair.b if resolved_to == "b" else pair.a
    from_side = resolved_to in ("a", "b", AGREED)
    label = Label(
        job_id=pair.job_id,
        repo=source.repo,
        run_id=source.run_id,
        category=category,
        root_cause=root_cause,
        evidence_lines=list(source.evidence_lines) if from_side else [],
        confidence=source.confidence if from_side else 0,
        log_path=source.log_path,
        labeled_at=now.isoformat(),
        split=pair.a.split,
        annotator=ADJUDICATOR,
    )
    return {**asdict(label), "resolved_to": resolved_to, "reason": reason}


def agreed_record(pair: Pair, now: datetime) -> dict[str, Any]:
    reason = "A and B chose the same category"
    return adjudicated_record(pair, pair.a.category, AGREED, reason, pair.a.root_cause, now)


def append_record(
    path: Path, inputs: Sequence[Path], data_dir: Path, record: dict[str, Any]
) -> None:
    """Append one record and fsync. The only place adjudication writes."""
    guard_adjudication_output(path, inputs, data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def load_records(path: Path) -> list[dict[str, Any]]:
    """Every readable record of an adjudication file (a line cut short is skipped)."""
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict) and isinstance(record.get("job_id"), int):
            records.append(record)
    return records


def resolution_counts(records: Sequence[dict[str, Any]], job_ids: Sequence[int]) -> Counter[str]:
    """resolved_to -> jobs, over the newest record of each manifest job."""
    wanted = set(job_ids)
    newest = {r["job_id"]: r for r in records if r["job_id"] in wanted}
    return Counter(str(r.get("resolved_to")) for r in newest.values())


def render_answers(console: Console, pair: Pair) -> None:
    """A's and B's answers. Text, not markup: root causes are free text."""
    for side, label, style in (("A", pair.a, "cyan"), ("B", pair.b, "magenta")):
        line = Text(f"{side}: ", style=f"bold {style}")
        if label.category == SKIP_CATEGORY:
            line.append("skip (cause not visible)", style=style)
        else:
            line.append(f"{label.category} (confidence {label.confidence})", style=style)
            line.append(f"\n   {label.root_cause}")
        console.print(line, highlight=False)


def who_keys(pair: Pair, category: str) -> list[str]:
    """The who-was-right keys consistent with `category`; s (skip) is always allowed."""
    keys = []
    if category == pair.a.category:
        keys.append("a")
    if category == pair.b.category:
        keys.append("b")
    if not keys:
        keys.append("n")
    return [*keys, "s"]


def adjudicate_one(
    console: Console,
    getch: Getch,
    ask: Ask,
    pair: Pair,
    now: datetime,
    views: ViewToggle | None = None,
) -> dict[str, Any]:
    """Collect one adjudication. Raises QuitRequestedError on quit (nothing written)."""
    can_toggle = views is not None and views.can_toggle
    keys = [*CATEGORY_KEYS, SKIP_KEY, *([TOGGLE_VIEW_KEY] if can_toggle else [])]
    while True:
        render_menu(console, can_toggle)
        key = read_key(console, getch, keys, "final category>")
        if key != TOGGLE_VIEW_KEY or views is None:
            break
        views.toggle()
    if key == SKIP_KEY:
        who = "s"
    else:
        category = CATEGORY_KEYS[key]
        options = who_keys(pair, category)
        shown = ", ".join(f"{k} = {WHO_HELP[k]}" for k in options)
        who = read_key(console, getch, options, f"agrees with? {shown}>")
    resolved_to = WHO_KEYS[who]
    if resolved_to == "skip":
        category, root_cause = SKIP_CATEGORY, ""
    elif resolved_to == "new":
        root_cause = ask_until_valid(console, ask, "root cause (one line)> ", parse_root_cause)
    else:
        root_cause = (pair.a if resolved_to == "a" else pair.b).root_cause
    reason = ask_until_valid(console, ask, "reason (one line)> ", parse_reason)
    return adjudicated_record(pair, category, resolved_to, reason, root_cause, now)


def parse_reason(text: str) -> str:
    one_line = " ".join(text.split())
    if not one_line:
        raise ValueError("reason cannot be empty")
    return one_line


@dataclass
class AdjudicationResult:
    adjudicated: int = 0
    quit: bool = False


def run_adjudication(
    console: Console,
    pairs: Sequence[Pair],
    data_dir: Path,
    out_path: Path,
    inputs: Sequence[Path],
    open_db: Callable[[], sqlite3.Connection],
    getch: Getch,
    ask: Ask,
    clock: Callable[[], datetime],
) -> AdjudicationResult:
    """Adjudicate each disputed pair in turn, appending to `out_path`.

    Shows the job header, the failed-step focus view and both answers; never a hint or
    a model prediction.
    """
    result = AdjudicationResult()
    conn = open_db()
    try:
        candidates = [candidate_for_label(conn, pair.a) for pair in pairs]
    finally:
        conn.close()
    for index, (pair, c) in enumerate(zip(pairs, candidates, strict=True), start=1):
        log_file = data_dir / c.log_path
        render_header(console, c, index, len(pairs))
        views = None
        if log_file.exists():
            text = read_log(log_file)
            views = ViewToggle(console, build_view(text), build_focus_view(text, c.failed_steps))
            views.render()
        else:
            console.print(f"[yellow]log missing: {c.log_path}[/yellow]")
        render_answers(console, pair)
        try:
            record = adjudicate_one(console, getch, ask, pair, clock(), views)
        except QuitRequestedError:
            result.quit = True
            break
        append_record(out_path, inputs, data_dir, record)
        result.adjudicated += 1
    return result
