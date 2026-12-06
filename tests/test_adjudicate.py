"""`cidoc adjudicate`: resolve two human annotators' disagreements into labels_adjudicated.jsonl."""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import typer
from typer.testing import CliRunner

from cidoc.cli import app
from cidoc.eval.results import RUNS_DIRNAME, load_run
from cidoc.labeling.adjudicate import (
    ADJUDICATED_FILENAME,
    Pair,
    ProtectedPathError,
    append_record,
    resolution_counts,
    who_keys,
)
from cidoc.labeling.labels import LABELS_FILENAME, Label, append_label
from cidoc.labeling.manifest import SampleManifest, write_manifest
from tests.datadir import add_label, log_text, store_job

PUB_FAILURE = (
    "Because app depends on intl ^9.0.0 which doesn't match any versions, version solving failed."
)
LLM_CAUSE = "LLM-ONLY root cause that must never be shown"


def bob(job_id: int, category: str, root_cause: str = "", **extra: Any) -> Label:
    return Label(
        job_id=job_id,
        repo="o/a",
        run_id=job_id,
        category=category,
        root_cause=root_cause,
        evidence_lines=[] if category == "skip" else [7],
        confidence=0 if category == "skip" else 3,
        log_path=f"logs/o__a/{job_id}.log.gz",
        labeled_at="2026-12-06T00:00:00+00:00",
        split="dev",
        annotator="bob",
        **extra,
    )


@pytest.fixture
def setup(data_dir: Path) -> dict[str, Path]:
    """Manifest jobs 1-5. A = labels.jsonl, B = labels_bob.jsonl:
    1 agreed, 2 differ, 3 B skipped, 4 differ, 5 only A answered."""
    for job_id in range(1, 6):
        store_job(data_dir, job_id, log_text(PUB_FAILURE if job_id == 3 else f"Building {job_id}"))
    add_label(data_dir, 1, "dart_compile")
    add_label(data_dir, 2, "dart_compile")
    add_label(data_dir, 3, "dependency_resolution")
    add_label(data_dir, 4, "test_failure")
    add_label(data_dir, 5, "other")
    b_path = data_dir / "labels_bob.jsonl"
    for label in (
        bob(1, "dart_compile", "bob agrees on 1"),
        bob(2, "other", "BOB-CAUSE-2 flaky upload"),
        bob(3, "skip"),
        bob(4, "ci_config", "BOB-CAUSE-4 workflow typo"),
    ):
        append_label(b_path, label)
    # An LLM annotator's answers sit next to them and must never appear.
    llm = data_dir / "labels_llm-oai-qwen.jsonl"
    for job_id in range(1, 6):
        append_label(llm, bob(job_id, "native_compile", LLM_CAUSE, model_family="qwen", repeat=0))
    manifest = data_dir / "sample_bob.json"
    write_manifest(
        manifest,
        SampleManifest("bob", "dev", 5, 42, [1, 2, 3, 4, 5], "", "2026-12-06"),
    )
    return {"a": data_dir / LABELS_FILENAME, "b": b_path, "manifest": manifest, "llm": llm}


def keys(monkeypatch: pytest.MonkeyPatch, sequence: str) -> None:
    it: Iterator[str] = iter(sequence)
    monkeypatch.setattr(typer, "getchar", lambda: next(it))


def adjudicate(paths: dict[str, Path], *extra: str, stdin: str = "") -> tuple[int, str]:
    args = ["adjudicate", "--b", str(paths["b"]), "--manifest", str(paths["manifest"]), *extra]
    result = CliRunner().invoke(app, args, input=stdin, env={"COLUMNS": "300"})
    return result.exit_code, result.output


def records(data_dir: Path) -> list[dict[str, Any]]:
    path = data_dir / ADJUDICATED_FILENAME
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


# job 2: other -> b; job 3: skip at the category; job 4: dependency_resolution -> new
FULL_KEYS = "ob" + "s" + "1n"
FULL_INPUT = "B saw the real error\nno cause in the log\npub cannot resolve intl\nneither fits\n"


def test_full_session_writes_records_and_counts(
    setup: dict[str, Path], data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    keys(monkeypatch, FULL_KEYS)

    code, out = adjudicate(setup, stdin=FULL_INPUT)

    assert code == 0, out
    assert "1 manifest jobs are not answered by both" in out
    assert "resolved to a 0, b 1, new 1, skip 1; 1 agreed; 0 to go." in out
    by_job = {r["job_id"]: r for r in records(data_dir)}
    assert sorted(by_job) == [1, 2, 3, 4]
    assert by_job[1]["resolved_to"] == "agreed"
    assert (by_job[2]["category"], by_job[2]["resolved_to"]) == ("other", "b")
    assert by_job[2]["root_cause"] == "BOB-CAUSE-2 flaky upload"
    assert by_job[2]["reason"] == "B saw the real error"
    assert (by_job[3]["category"], by_job[3]["resolved_to"]) == ("skip", "skip")
    assert by_job[4] | {"labeled_at": None} == by_job[4] | {
        "category": "dependency_resolution",
        "resolved_to": "new",
        "root_cause": "pub cannot resolve intl",
        "reason": "neither fits",
        "evidence_lines": [],
        "labeled_at": None,
    }
    assert all(r["labeled_at"] and r["annotator"] == "adjudicated" for r in by_job.values())


def test_shows_both_answers_but_no_model_output(
    setup: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    keys(monkeypatch, FULL_KEYS)

    code, out = adjudicate(setup, stdin=FULL_INPUT)

    assert code == 0, out
    assert "BOB-CAUSE-2 flaky upload" in out and "BOB-CAUSE-4 workflow typo" in out
    assert "B: skip (cause not visible)" in out
    assert "agrees with? b = B was right, s = skip, cause not visible>" in out
    assert "A: dart_compile (confidence 2)" in out
    assert "LLM-ONLY" not in out
    assert "native_compile (confidence" not in out
    assert "hint:" not in out  # job 3's log would match the pub hint rule


def test_llm_annotator_file_is_refused_as_input(setup: dict[str, Path], data_dir: Path) -> None:
    code, out = adjudicate({**setup, "b": setup["llm"]})

    assert code == 2
    assert "holds LLM annotator labels" in out
    assert not (data_dir / ADJUDICATED_FILENAME).exists()


@pytest.mark.parametrize("which", ["a", "b"])
def test_guard_refuses_writing_to_either_input(setup: dict[str, Path], which: str) -> None:
    before = {k: setup[k].read_bytes() for k in ("a", "b")}

    code, out = adjudicate(setup, "--a", str(setup["a"]), "--out", str(setup[which]))

    assert code == 2
    assert "refusing to write adjudications" in out
    assert {k: setup[k].read_bytes() for k in ("a", "b")} == before


def test_guard_refuses_a_symlink_to_an_input_and_any_labels_jsonl(
    setup: dict[str, Path], tmp_path: Path
) -> None:
    link = tmp_path / "link.jsonl"
    link.symlink_to(setup["b"])

    assert adjudicate(setup, "--out", str(link))[0] == 2
    assert adjudicate(setup, "--out", str(tmp_path / "x" / LABELS_FILENAME))[0] == 2


def test_guard_is_checked_on_every_write(setup: dict[str, Path], data_dir: Path) -> None:
    before = setup["b"].read_bytes()

    with pytest.raises(ProtectedPathError):
        append_record(setup["b"], [setup["a"], setup["b"]], data_dir, {"job_id": 1})
    with pytest.raises(ProtectedPathError):
        append_record(setup["a"], [setup["b"]], data_dir, {"job_id": 1})
    assert setup["b"].read_bytes() == before


def test_resume_continues_where_it_stopped(
    setup: dict[str, Path], data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    keys(monkeypatch, "ob" + "q")
    code, out = adjudicate(setup, stdin="B saw the real error\n")
    assert code == 0, out
    assert "Stopped: resolved to a 0, b 1, new 0, skip 0; 1 agreed; 2 to go." in out
    assert [r["job_id"] for r in records(data_dir)] == [1, 2]

    keys(monkeypatch, "s" + "6a")
    code, out = adjudicate(setup, stdin="no cause in the log\nA was right\n")

    assert code == 0, out
    assert "3 to adjudicate, 1 done" in out
    assert "(0 copied now)" in out
    assert "resolved to a 1, b 1, new 0, skip 1; 1 agreed; 0 to go." in out
    assert [r["job_id"] for r in records(data_dir)] == [1, 2, 3, 4]

    keys(monkeypatch, "")
    code, out = adjudicate(setup)
    assert code == 0, out
    assert len(records(data_dir)) == 4


def test_eval_scores_against_adjudicated_labels(
    setup: dict[str, Path], data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    keys(monkeypatch, FULL_KEYS)
    adjudicate(setup, stdin=FULL_INPUT)
    out_path = data_dir / ADJUDICATED_FILENAME

    result = CliRunner().invoke(
        app,
        [
            "eval",
            "--model",
            "regex-baseline",
            "--labels",
            str(out_path),
            "--manifest",
            str(setup["manifest"]),
        ],
    )

    assert result.exit_code == 0, result.output
    saved = load_run(sorted((data_dir / RUNS_DIRNAME).glob("*.json"))[-1])
    gold = [(i.job_id, i.gold) for i in saved.items]
    assert gold == [(1, "dart_compile"), (2, "other"), (4, "dependency_resolution")]  # skip out
    assert saved.info.labels_file == str(out_path)


def test_who_keys_follow_the_chosen_category() -> None:
    pair = Pair(2, bob(2, "dart_compile"), bob(2, "other"))

    assert who_keys(pair, "dart_compile") == ["a", "s"]
    assert who_keys(pair, "other") == ["b", "s"]
    assert who_keys(pair, "ci_config") == ["n", "s"]


def test_resolution_counts_use_the_newest_record_per_manifest_job() -> None:
    found = [
        {"job_id": 1, "resolved_to": "a"},
        {"job_id": 1, "resolved_to": "new"},
        {"job_id": 2, "resolved_to": "skip"},
        {"job_id": 9, "resolved_to": "b"},
    ]

    assert resolution_counts(found, [1, 2]) == {"new": 1, "skip": 1}


def test_needs_b_and_manifest(data_dir: Path) -> None:
    result = CliRunner().invoke(app, ["adjudicate"])

    assert result.exit_code == 2
    assert "Give --b" in result.output
