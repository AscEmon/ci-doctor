"""The frozen job sample a second annotator labels: data/sample_<name>.json.

Written on the annotator's first run and read on every later one, so the sample stays the
same even when labels are added to the split in between.
"""

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from cidoc.labeling.labels import annotator_filename

MANIFEST_VERSION = 1
LABELS_FILE_PATTERN = re.compile(r"labels_(.+)\.jsonl")


class ManifestError(ValueError):
    """A manifest is unreadable or does not match the command."""


@dataclass(frozen=True)
class SampleManifest:
    annotator: str
    split: str
    sample: int
    """N as requested; job_ids can be shorter when the split had fewer labels."""
    seed: int
    job_ids: list[int]
    labels_sha256: str
    """Hash of labels.jsonl when the sample was drawn."""
    created_at: str
    version: int = MANIFEST_VERSION


def manifest_filename(name: str) -> str:
    """sample_<name>.json; validates the name like annotator_filename."""
    annotator_filename(name)
    return f"sample_{name}.json"


def manifest_for_labels(labels_path: Path) -> Path | None:
    """data/sample_<name>.json next to data/labels_<name>.jsonl, or None for other names."""
    match = LABELS_FILE_PATTERN.fullmatch(labels_path.name)
    return labels_path.with_name(f"sample_{match.group(1)}.json") if match else None


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else ""


def write_manifest(path: Path, manifest: SampleManifest) -> None:
    """Write atomically (temp file, fsync, rename), so a crash never leaves half a sample."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(asdict(manifest), fh, indent=2)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def load_manifest(path: Path) -> SampleManifest:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        manifest = SampleManifest(**record)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ManifestError(f"{path} is not a valid sample manifest: {exc}") from None
    if not all(isinstance(j, int) for j in manifest.job_ids):
        raise ManifestError(f"{path} is not a valid sample manifest: job_ids must be integers")
    return manifest


def check_matches(manifest: SampleManifest, path: Path, split: str, sample: int, seed: int) -> None:
    """Raise ManifestError naming every argument that differs from the saved sample."""
    differences = [
        f"--{name} {given} (manifest: {saved})"
        for name, given, saved in (
            ("split", split, manifest.split),
            ("sample", sample, manifest.sample),
            ("seed", seed, manifest.seed),
        )
        if given != saved
    ]
    if differences:
        raise ManifestError(
            f"{path} was drawn with different arguments: {'; '.join(differences)}."
            " Rerun with the manifest's values, or use another --annotator name for a new sample."
        )
