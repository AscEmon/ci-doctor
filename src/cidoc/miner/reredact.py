"""Re-apply the current redactor to stored logs, offline (no refetch).

A log is a target when it was redacted with an older REDACTOR_VERSION. The stored text
is redacted again in place: masks already in it are left alone (a mask is never a
value), so only what the newer rules catch changes.

Labels cite evidence by line number (LF-split, as logview numbers them), so a log whose
line count would change is never rewritten: it is reported as an error and left as is.
"""

import json
import sqlite3
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from cidoc.logview import read_log
from cidoc.miner.redaction_report import CONTEXT_CHARS, snippet_around
from cidoc.miner.runs import write_redacted_log
from cidoc.redact import MASK_RE, REDACTOR_VERSION, Redaction, redact

MAX_EXAMPLES = 10


@dataclass(frozen=True)
class ReredactTarget:
    job_id: int
    repo: str
    log_path: str
    redactor_version: int


@dataclass(frozen=True)
class ReredactExample:
    job_id: int
    repo: str
    line_no: int
    snippet: str
    """Already masked: cut from the re-redacted line."""


@dataclass
class ReredactResult:
    targets: int = 0
    changed: int = 0
    """Logs in which the current rules mask something new."""
    written: int = 0
    """Logs rewritten on disk (--apply only)."""
    counts: Counter[str] = field(default_factory=Counter)
    """New masks per rule, across all targets."""
    examples: list[ReredactExample] = field(default_factory=list)
    errors: list[tuple[int, str]] = field(default_factory=list)
    """(job_id, message) for logs left untouched."""


def find_reredact_targets(conn: sqlite3.Connection) -> list[ReredactTarget]:
    rows = conn.execute(
        "SELECT job_id, repo, log_path, redactor_version FROM failures"
        " WHERE redactor_version < ? ORDER BY repo, job_id",
        (REDACTOR_VERSION,),
    ).fetchall()
    return [
        ReredactTarget(r["job_id"], r["repo"], r["log_path"], r["redactor_version"]) for r in rows
    ]


def line_count(text: str) -> int:
    """Lines as logview numbers them: LF-split, so CRs never shift a number."""
    return text.count("\n") + 1


def stored_mask_counts(text: str) -> dict[str, int]:
    """Masks per rule actually present in a stored log."""
    return dict(sorted(Counter(MASK_RE.findall(text)).items()))


def _examples(
    target: ReredactTarget, old: str, new: Redaction, limit: int
) -> list[ReredactExample]:
    examples: list[ReredactExample] = []
    new_rules = set(new.counts)
    for i, (before, after) in enumerate(zip(old.split("\n"), new.text.split("\n"), strict=True)):
        if len(examples) >= limit:
            break
        if before == after:
            continue
        for match in MASK_RE.finditer(after):
            if match.group(1) in new_rules:
                snippet = snippet_around(after, match.start(), match.end(), CONTEXT_CHARS)
                examples.append(ReredactExample(target.job_id, target.repo, i + 1, snippet))
                break
    return examples


def _save(conn: sqlite3.Connection, job_id: int, log_bytes: int, text: str) -> None:
    counts = stored_mask_counts(text)
    with conn:
        conn.execute(
            "UPDATE failures SET log_bytes = ?, redactions = ?, redaction_counts = ?,"
            " redactor_version = ? WHERE job_id = ?",
            (
                log_bytes,
                sum(counts.values()),
                json.dumps(counts, sort_keys=True),
                REDACTOR_VERSION,
                job_id,
            ),
        )


def reredact_logs(
    conn: sqlite3.Connection,
    data_dir: Path,
    targets: list[ReredactTarget],
    apply: bool = False,
    max_examples: int = MAX_EXAMPLES,
) -> ReredactResult:
    """Redact each target's stored log again; with `apply`, write it and update its row.

    Without `apply` nothing is written to disk or the DB. A log that is missing or
    whose line count would change is recorded in `errors` and left untouched.
    Logs with nothing new to mask are not rewritten, only stamped with the version.
    """
    result = ReredactResult(targets=len(targets))
    for target in targets:
        path = data_dir / target.log_path
        if not path.exists():
            result.errors.append((target.job_id, "log file missing"))
            continue
        old = read_log(path)
        new = redact(old)
        before, after = line_count(old), line_count(new.text)
        if before != after:
            result.errors.append(
                (target.job_id, f"line count would change ({before} -> {after}); not rewritten")
            )
            continue
        if new.total:
            result.changed += 1
            result.counts.update(new.counts)
            room = max_examples - len(result.examples)
            if room > 0:
                result.examples.extend(_examples(target, old, new, room))
        if not apply:
            continue
        if new.total:
            log_bytes = write_redacted_log(data_dir, Path(target.log_path), new)
            result.written += 1
        else:
            log_bytes = len(old.encode("utf-8"))
        _save(conn, target.job_id, log_bytes, new.text)
    return result
