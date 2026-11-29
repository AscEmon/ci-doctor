"""Annotator response cache: asking the same model the same thing again is free.

Keyed by (prompt version, job, model, repeat) plus a hash of the exact user message, so
a refetched log or a changed fix summary is a new key. Answers that failed validation
are cached too, so a rerun never pays twice for them; API errors are not cached.

One JSON file per key under <data_dir>/cache/annotate/ (data/ is never committed).
Each entry also records its prompt version, model and annotator, so one annotator's
entries can be found (and purged) across prompt versions.
"""

import hashlib
import json
import os
import tempfile
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from cidoc.annotator.schema import Annotation
from cidoc.llm.base import Usage

CACHE_DIRNAME = "cache/annotate"
FORMAT_VERSION = 1


def _sha256(data: str) -> str:
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def input_hash(user: str) -> str:
    return _sha256(user)


def annotation_key(
    prompt_version: str, job_id: int, model: str, repeat: int, user_digest: str
) -> str:
    return _sha256(json.dumps([FORMAT_VERSION, prompt_version, job_id, model, repeat, user_digest]))


@dataclass(frozen=True)
class CachedAnswer:
    annotation: Annotation | None
    """None when the answer failed validation; `failure` says why."""
    failure: str | None
    text: str
    """The raw answer: kept for inspection and for parsing again under a new rule."""
    usage: Usage
    warnings: list[str] = field(default_factory=list)
    """What was changed to accept the answer (e.g. evidence lines dropped)."""


class AnnotationCache:
    def __init__(self, directory: Path) -> None:
        self.directory = directory

    @classmethod
    def in_data_dir(cls, data_dir: Path) -> "AnnotationCache":
        return cls(data_dir / CACHE_DIRNAME)

    def _path(self, key: str) -> Path:
        return self.directory / f"{key}.json"

    def get(self, key: str) -> CachedAnswer | None:
        """The cached answer, or None (also for an unreadable or outdated entry)."""
        try:
            entry = json.loads(self._path(key).read_text(encoding="utf-8"))
            annotation = entry["annotation"]
            return CachedAnswer(
                annotation=Annotation.model_validate(annotation) if annotation else None,
                failure=entry["failure"],
                text=entry["text"],
                usage=Usage(**entry["usage"]),
                warnings=list(entry.get("warnings") or []),  # absent in older entries
            )
        except (OSError, ValueError, KeyError, TypeError, ValidationError):
            return None

    def put(self, key: str, answer: CachedAnswer, meta: dict[str, Any]) -> None:
        """Write atomically, so an interrupted run never leaves a half-written entry."""
        self.directory.mkdir(parents=True, exist_ok=True)
        entry = {
            "key": key,
            **meta,
            "annotation": answer.annotation.model_dump() if answer.annotation else None,
            "failure": answer.failure,
            "text": answer.text,
            "usage": asdict(answer.usage),
            "warnings": answer.warnings,
        }
        fd, tmp = tempfile.mkstemp(dir=self.directory, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(entry, fh, indent=1)
            os.replace(tmp, self._path(key))
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def entries_for(self, annotator: str, model: str) -> Iterator[tuple[Path, dict[str, Any]]]:
        """(path, entry) for every cached answer of this annotator, any prompt version.

        Entries written before the annotator was recorded are matched by model name.
        Unreadable files are left alone.
        """
        if not self.directory.is_dir():
            return
        for path in sorted(self.directory.glob("*.json")):
            try:
                entry = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(entry, dict):
                continue
            owner = entry.get("annotator")
            if owner == annotator or (owner is None and entry.get("model") == model):
                yield path, entry
