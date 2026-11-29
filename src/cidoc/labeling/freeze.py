"""Frozen labels: a committed record of a split's labels that `label edit` will not change.

`cidoc label freeze --split S` writes docs/frozen/<S>_<date>.json with, per current label
in S: job_id, category, evidence_lines, confidence and a SHA-256 of the full labels.jsonl
record, plus a hash of the whole set. Root causes and log text are not in it (only inside
the record hash), so the file can be committed while data/ never is.

A frozen label changes only with `label edit --unfreeze --reason`, which appends the old
and new values and the reason to docs/frozen/changes.log (JSON lines; root causes as
hashes). `label verify-frozen` compares labels.jsonl with every freeze file; a difference
is explained only when changes.log records exactly that change.
"""

import hashlib
import json
import os
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from cidoc.labeling.labels import CATEGORIES, label_from_record

FORMAT_VERSION = 1
CHANGES_LOG = "changes.log"
FROZEN_FIELDS = ("category", "evidence_lines", "confidence")


def record_sha256(record: dict[str, Any]) -> str:
    """Hash of a full labels.jsonl record, independent of key order and spacing."""
    canonical = json.dumps(record, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class FrozenLabel:
    job_id: int
    category: str
    evidence_lines: list[int]
    confidence: int
    record_sha256: str


def set_sha256(labels: Iterable[FrozenLabel]) -> str:
    """Hash of a whole freeze: every entry, in job id order."""
    entries = [asdict(lbl) for lbl in sorted(labels, key=lambda lbl: lbl.job_id)]
    return _text_sha256(json.dumps(entries, sort_keys=True, separators=(",", ":")))


@dataclass(frozen=True)
class FreezeFile:
    path: Path
    split: str
    frozen_at: str
    set_sha256: str
    labels: list[FrozenLabel] = field(default_factory=list)

    @property
    def intact(self) -> bool:
        """False if the entries no longer match the stored set hash."""
        return set_sha256(self.labels) == self.set_sha256


class FreezeError(ValueError):
    """A freeze file that cannot be read."""


def current_records(labels_path: Path) -> dict[int, dict[str, Any]]:
    """The newest record per job in labels.jsonl, skips included (what `label edit` sees)."""
    newest: dict[int, dict[str, Any]] = {}
    if not labels_path.exists():
        return newest
    with labels_path.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict) and isinstance(record.get("job_id"), int):
                newest[record["job_id"]] = record
    return newest


def _is_label(record: dict[str, Any]) -> bool:
    return record.get("category") in CATEGORIES


def _split_of(record: dict[str, Any]) -> str | None:
    try:
        return label_from_record(record).split
    except (TypeError, AttributeError):
        return None


def frozen_entry(record: dict[str, Any]) -> FrozenLabel:
    return FrozenLabel(
        job_id=record["job_id"],
        category=record["category"],
        evidence_lines=list(record.get("evidence_lines") or []),
        confidence=record["confidence"],
        record_sha256=record_sha256(record),
    )


def load_freeze(path: Path) -> FreezeFile:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return FreezeFile(
            path=path,
            split=data["split"],
            frozen_at=data["frozen_at"],
            set_sha256=data["set_sha256"],
            labels=[FrozenLabel(**entry) for entry in data["labels"]],
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise FreezeError(f"{path} is not a valid freeze file: {exc}") from None


def load_freezes(frozen_dir: Path) -> list[FreezeFile]:
    """Every freeze file in `frozen_dir`, oldest name first. FreezeError if one is broken."""
    if not frozen_dir.is_dir():
        return []
    return [load_freeze(p) for p in sorted(frozen_dir.glob("*.json"))]


def frozen_in(freezes: Iterable[FreezeFile], job_id: int) -> FreezeFile | None:
    """The newest freeze file holding `job_id`, or None."""
    holding = [f for f in freezes if any(lbl.job_id == job_id for lbl in f.labels)]
    return holding[-1] if holding else None


def _free_path(frozen_dir: Path, split: str, now: datetime) -> Path:
    stem = f"{split}_{now.date().isoformat()}"
    path = frozen_dir / f"{stem}.json"
    n = 2
    while path.exists():
        path = frozen_dir / f"{stem}_{n}.json"
        n += 1
    return path


@dataclass(frozen=True)
class FreezeResult:
    path: Path | None
    """The new freeze file; None when there was nothing new to freeze."""
    frozen: int
    already_frozen: int
    set_sha256: str | None


def freeze_split(labels_path: Path, frozen_dir: Path, split: str, now: datetime) -> FreezeResult:
    """Freeze every current label in `split` not frozen yet; write one new freeze file."""
    freezes = load_freezes(frozen_dir)
    done = {lbl.job_id for f in freezes for lbl in f.labels}
    in_split = [
        r for r in current_records(labels_path).values() if _is_label(r) and _split_of(r) == split
    ]
    new = sorted(
        (frozen_entry(r) for r in in_split if r["job_id"] not in done), key=lambda e: e.job_id
    )
    already = len(in_split) - len(new)
    if not new:
        return FreezeResult(None, 0, already, None)
    path = _free_path(frozen_dir, split, now)
    digest = set_sha256(new)
    body = {
        "format": FORMAT_VERSION,
        "split": split,
        "frozen_at": now.isoformat(),
        "labels_file": labels_path.name,
        "count": len(new),
        "set_sha256": digest,
        "labels": [asdict(e) for e in new],
    }
    _write_atomic(path, json.dumps(body, indent=1) + "\n")
    return FreezeResult(path, len(new), already, digest)


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


# --- changes made with --unfreeze ----------------------------------------------------


def _snapshot(record: dict[str, Any] | None) -> dict[str, Any] | None:
    """What changes.log keeps of a record: frozen fields and hashes, no free text."""
    if record is None:
        return None
    return {
        **{k: record.get(k) for k in FROZEN_FIELDS},
        "root_cause_sha256": _text_sha256(str(record.get("root_cause") or "")),
        "record_sha256": record_sha256(record),
    }


def log_change(
    frozen_dir: Path,
    freeze: FreezeFile,
    old: dict[str, Any],
    new: dict[str, Any],
    reason: str,
    now: datetime,
) -> Path:
    """Append one unfrozen edit to changes.log (fsynced)."""
    path = frozen_dir / CHANGES_LOG
    entry = {
        "changed_at": now.isoformat(),
        "job_id": old["job_id"],
        "freeze_file": freeze.path.name,
        "reason": reason,
        "old": _snapshot(old),
        "new": _snapshot(new),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    return path


def load_changes(frozen_dir: Path) -> list[dict[str, Any]]:
    path = frozen_dir / CHANGES_LOG
    if not path.exists():
        return []
    changes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(entry, dict):
            changes.append(entry)
    return changes


# --- verification --------------------------------------------------------------------


@dataclass(frozen=True)
class Difference:
    freeze_file: str
    job_id: int | None
    problem: str
    logged_reason: str | None = None
    """Set when changes.log records exactly this change (--unfreeze): not an error."""


@dataclass(frozen=True)
class Verification:
    freeze_files: int
    checked: int
    differences: list[Difference]

    @property
    def unexplained(self) -> list[Difference]:
        return [d for d in self.differences if d.logged_reason is None]


def _describe(frozen: FrozenLabel, record: dict[str, Any] | None) -> str:
    if record is None:
        return "no record in labels.jsonl"
    if not _is_label(record):
        return f"now a {record.get('category')!r} record, frozen as {frozen.category}"
    changed = [
        f"{k}: {getattr(frozen, k)!r} -> {record.get(k)!r}"
        for k in FROZEN_FIELDS
        if getattr(frozen, k)
        != (list(record.get(k) or []) if k == "evidence_lines" else record.get(k))
    ]
    return "; ".join(changed) or "other fields of the record changed (e.g. root cause)"


def _explained(
    changes: list[dict[str, Any]], job_id: int, frozen_hash: str, current_hash: str | None
) -> str | None:
    """The reason(s) if changes.log leads from the frozen record to the current one."""
    chain = [c for c in changes if c.get("job_id") == job_id]
    at: str | None = frozen_hash
    reasons: list[str] = []
    for change in chain:
        old, new = change.get("old") or {}, change.get("new") or {}
        if old.get("record_sha256") == at:
            at = new.get("record_sha256")
            reasons.append(str(change.get("reason")))
    return "; ".join(reasons) if reasons and at == current_hash else None


def verify_frozen(labels_path: Path, frozen_dir: Path) -> Verification:
    freezes = load_freezes(frozen_dir)
    current = current_records(labels_path)
    changes = load_changes(frozen_dir)
    differences: list[Difference] = []
    checked = 0
    for freeze in freezes:
        if not freeze.intact:
            differences.append(
                Difference(freeze.path.name, None, "freeze file edited: set hash does not match")
            )
        for frozen in freeze.labels:
            checked += 1
            record = current.get(frozen.job_id)
            now_hash = record_sha256(record) if record is not None else None
            if now_hash == frozen.record_sha256:
                continue
            differences.append(
                Difference(
                    freeze.path.name,
                    frozen.job_id,
                    _describe(frozen, record),
                    _explained(changes, frozen.job_id, frozen.record_sha256, now_hash),
                )
            )
    return Verification(len(freezes), checked, differences)
