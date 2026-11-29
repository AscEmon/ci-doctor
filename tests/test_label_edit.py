import gzip
import json
from collections.abc import Iterator
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner

from cidoc.cli import app
from cidoc.config import get_settings
from cidoc.db import DB_FILENAME, connect
from cidoc.labeling.labels import (
    LabelNotFoundError,
    find_label,
    load_labels,
    replace_label_line,
    skip_record,
)
from cidoc.miner.discover import RepoInfo, save_repo
from cidoc.miner.runs import FailedJob, insert_failure

NOW = datetime(2026, 10, 31, tzinfo=UTC)
LOG = "".join(f"2026-10-01T00:00:00Z line {i}\n" for i in range(1, 11))


def record(job_id: int, **extra: object) -> dict[str, object]:
    return {
        "job_id": job_id,
        "repo": "o/a",
        "run_id": job_id,
        "category": "test_failure",
        "root_cause": f"cause {job_id}",
        "evidence_lines": [3],
        "confidence": 2,
        "log_path": f"logs/o__a/{job_id}.log.gz",
        "labeled_at": "2026-10-30T00:00:00+00:00",
        "hint": "test_failure",
        "hint_accepted": True,
        "edited_at": None,
        **extra,
    }


# Two labels, a line a crash cut short, and one with a field from a future version.
ORIGINAL_LINES = [
    json.dumps(record(11)) + "\n",
    '{"job_id": 99, "repo": "o/a", "categ\n',
    json.dumps(record(12, reviewer="someone")) + "\n",
    json.dumps(record(13)) + "\n",
]


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Path]:
    data_dir = tmp_path / "data"
    conn = connect(data_dir / DB_FILENAME)
    save_repo(conn, RepoInfo("o/a", 300, "main"), NOW)
    for job_id in (11, 12, 13):
        log_path = data_dir / f"logs/o__a/{job_id}.log.gz"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_bytes(gzip.compress(LOG.encode()))
        if job_id == 13:
            continue  # pruned from the DB; label and log remain
        insert_failure(
            conn,
            FailedJob(
                job_id=job_id,
                repo="o/a",
                run_id=job_id,
                workflow_name="CI",
                workflow_path=".github/workflows/ci.yml",
                event="push",
                head_branch="main",
                head_sha="abc",
                fix_sha=None,
                failed_steps=["Build"],
                runner_os="Linux",
                created_at="2026-10-20T00:00:00Z",
                log_path=f"logs/o__a/{job_id}.log.gz",
                log_bytes=1,
                redactions=0,
            ),
        )
    conn.close()
    (data_dir / "labels.jsonl").write_text("".join(ORIGINAL_LINES), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GITHUB_TOKEN", "test-github-token-value")  # fake, tests only
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    get_settings.cache_clear()
    yield data_dir
    get_settings.cache_clear()


def edit(
    monkeypatch: pytest.MonkeyPatch, args: list[str], keys: str, answers: str = ""
) -> tuple[int, str]:
    pressed = iter(keys)
    monkeypatch.setattr(typer, "getchar", lambda: next(pressed))
    result = CliRunner().invoke(app, ["label", "edit", *args], input=answers, terminal_width=200)
    return result.exit_code, result.output


def lines(data_dir: Path) -> list[str]:
    return (data_dir / "labels.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)


def test_edit_last_changes_fields_and_keeps_everything_else(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # category 4 (dart_compile), new root cause, new evidence, confidence 3.
    code, out = edit(monkeypatch, ["--last"], "43", "missing import in main.dart\n5, 2\n")

    assert code == 0, out
    assert "Saved: changed category, root_cause, evidence_lines, confidence for job 13" in out
    after = lines(env)
    assert after[:3] == ORIGINAL_LINES[:3]  # byte for byte, bad line included
    edited = json.loads(after[3])
    assert edited == {
        **record(13),
        "category": "dart_compile",
        "root_cause": "missing import in main.dart",
        "evidence_lines": [2, 5],
        "confidence": 3,
        "edited_at": edited["edited_at"],
    }
    assert edited["hint"] == "test_failure"
    assert edited["hint_accepted"] is True  # reflects the original decision, not the edit
    assert datetime.fromisoformat(edited["edited_at"]).tzinfo is not None


def test_edit_by_job_id_enter_keeps_values_and_unknown_fields(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Enter keeps category, new root cause, Enter keeps evidence, Enter keeps confidence.
    code, out = edit(monkeypatch, ["12"], "\r\r", "flaky golden on macOS\n\n")

    assert code == 0, out
    assert "changed root_cause for job 12" in out
    after = lines(env)
    assert [after[0], after[1], after[3]] == [
        ORIGINAL_LINES[0],
        ORIGINAL_LINES[1],
        ORIGINAL_LINES[3],
    ]
    edited = json.loads(after[2])
    assert edited["root_cause"] == "flaky golden on macOS"
    assert (edited["category"], edited["evidence_lines"], edited["confidence"]) == (
        "test_failure",
        [3],
        2,
    )
    assert edited["reviewer"] == "someone"


def test_unchanged_edit_writes_nothing(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    code, out = edit(monkeypatch, ["11"], "\r\r", "\n\n")

    assert code == 0, out
    assert "No changes; label unchanged." in out
    assert lines(env) == ORIGINAL_LINES


def test_quit_leaves_file_unchanged(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    code, out = edit(monkeypatch, ["11"], "q")

    assert code == 0
    assert "Quit: label unchanged." in out
    assert lines(env) == ORIGINAL_LINES


def test_unknown_job_id_is_an_error(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    code, out = edit(monkeypatch, ["424242"], "")

    assert code == 1
    assert "no label for job 424242" in out
    assert lines(env) == ORIGINAL_LINES


@pytest.mark.parametrize("args", [[], ["11", "--last"]])
def test_needs_exactly_one_of_job_id_or_last(
    env: Path, monkeypatch: pytest.MonkeyPatch, args: list[str]
) -> None:
    code, out = edit(monkeypatch, args, "")

    assert code == 2
    assert "Give a job id or --last" in out


def test_file_stays_valid_jsonl_after_edits(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    edit(monkeypatch, ["11"], "02", "runner lost connection\n\n")
    edit(monkeypatch, ["--last"], "o1", "unclear\n1\n")

    after = lines(env)
    assert len(after) == len(ORIGINAL_LINES)
    assert all(line.endswith("\n") for line in after)
    parsed = [json.loads(line) for i, line in enumerate(after) if i != 1]  # 1: the bad line
    assert [p["job_id"] for p in parsed] == [11, 12, 13]
    assert [lbl.job_id for lbl in load_labels(env / "labels.jsonl")] == [11, 12, 13]
    assert not list(env.glob("*.tmp"))


def test_labeling_session_still_runs_without_subcommand(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(typer, "getchar", lambda: "q")  # never block on a real keypress
    result = CliRunner().invoke(app, ["label", "--n", "1"])

    assert result.exit_code == 0, result.output
    assert "Nothing left to label." in result.output


# --- store helpers --------------------------------------------------------------------


def test_find_label(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    path.write_text("".join(ORIGINAL_LINES), encoding="utf-8")

    assert find_label(path).line_index == 3
    assert find_label(path, 12).record["reviewer"] == "someone"
    with pytest.raises(LabelNotFoundError, match="no label for job 99"):
        find_label(path, 99)  # only on the unreadable line
    with pytest.raises(LabelNotFoundError, match="does not exist"):
        find_label(tmp_path / "missing.jsonl")


def test_replace_label_line_is_atomic_rename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "labels.jsonl"
    path.write_text("".join(ORIGINAL_LINES), encoding="utf-8")

    def crash(_src: object, _dst: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("cidoc.labeling.labels.os.replace", crash)
    with pytest.raises(OSError, match="disk full"):
        replace_label_line(path, 0, record(11, category="other"))

    # The original is untouched if the rename never happens.
    assert path.read_text(encoding="utf-8") == "".join(ORIGINAL_LINES)


def test_load_labels_ignores_unknown_fields(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    path.write_text(json.dumps(record(12, reviewer="someone")) + "\n", encoding="utf-8")

    [label] = load_labels(path)

    assert label.job_id == 12


# --- label review -------------------------------------------------------------------


def review(
    monkeypatch: pytest.MonkeyPatch, args: list[str], keys: str = "", answers: str = ""
) -> tuple[int, str]:
    pressed = iter(keys)
    monkeypatch.setattr(typer, "getchar", lambda: next(pressed))
    result = CliRunner().invoke(app, ["label", "review", *args], input=answers, terminal_width=200)
    return result.exit_code, result.output


REVIEW_LINES = [
    json.dumps(record(11, category="other")) + "\n",  # no split: dev
    json.dumps(record(12, category="other", split="test1")) + "\n",
    json.dumps(record(13, category="signing_secrets", split="dev")) + "\n",
]


@pytest.fixture
def review_env(env: Path) -> Path:
    (env / "labels.jsonl").write_text("".join(REVIEW_LINES), encoding="utf-8")
    return env


def test_review_steps_through_dev_labels_in_the_categories(
    review_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Job 11: category c (ci_config), new cause, keep evidence, keep confidence.
    # Job 13: keep everything. Job 12 is test1 and must not come up.
    code, out = review(
        monkeypatch,
        ["--split", "dev", "--category", "other,ci_config,signing_secrets"],
        "c\r" + "\r\r",
        "token not passed to the step: workflow has no env\n\n" + "\n\n",
    )

    assert code == 0, out
    assert "Reviewing 2 dev labels" in out
    assert "1/2" in out and "2/2" in out
    assert "job 12" not in out
    assert "Reviewed: 1 changed, 1 kept, 0 skipped" in out
    after = lines(review_env)
    assert after[1:] == REVIEW_LINES[1:]
    edited = json.loads(after[0])
    assert (edited["category"], edited["root_cause"]) == (
        "ci_config",
        "token not passed to the step: workflow has no env",
    )
    assert edited["edited_at"] is not None


def test_review_never_shows_predictions_or_hints(
    review_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code, out = review(monkeypatch, ["--category", "other"], "\r\r", "\n\n")

    assert code == 0, out
    lowered = out.lower()
    assert "predict" not in lowered
    assert "hint" not in lowered
    assert "model" not in lowered


@pytest.mark.parametrize("split", ["test1", "test2"])
def test_review_refuses_test_splits(
    review_env: Path, monkeypatch: pytest.MonkeyPatch, split: str
) -> None:
    code, out = review(monkeypatch, ["--split", split, "--category", "other"])

    assert code == 2
    assert f"Refusing to review the {split} split" in out
    assert lines(review_env) == REVIEW_LINES


def test_review_rejects_unknown_categories(
    review_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code, out = review(monkeypatch, ["--category", "other,flaky"])

    assert code == 2
    assert "Unknown categories ['flaky']" in out


def test_review_quit_keeps_earlier_edits(review_env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Job 11: change confidence to 3; then quit on job 13.
    code, out = review(monkeypatch, ["--category", "other,signing_secrets"], "\r3q", "\n\n")

    assert code == 0, out
    assert "Stopped at 2 of 2: job 13 unchanged." in out
    after = lines(review_env)
    assert json.loads(after[0])["confidence"] == 3
    assert after[1:] == REVIEW_LINES[1:]


def test_review_with_nothing_to_review(review_env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    code, out = review(monkeypatch, ["--category", "store_release"])

    assert code == 0
    assert "No dev labels in those categories." in out


# --- turning a skip into a label -----------------------------------------------------


def skip_line(job_id: int) -> str:
    skip = skip_record(
        job_id, "o/a", job_id, f"logs/o__a/{job_id}.log.gz", "2026-11-29", "dev", "main", 4.0
    )
    return json.dumps(asdict(skip)) + "\n"


@pytest.fixture
def skipped(env: Path) -> Path:
    """Job 11 labeled (dev), job 12 skipped by the main labeler."""
    (env / "labels.jsonl").write_text(
        json.dumps(record(11, split="dev")) + "\n" + skip_line(12), encoding="utf-8"
    )
    return env


def test_edit_turns_a_skip_into_a_label_that_eval_scores(
    skipped: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = lines(skipped)
    eval_before = CliRunner().invoke(app, ["eval", "--model", "regex-baseline", "--split", "dev"])
    assert "[1/1] job 11" in eval_before.output  # the skip is not scored
    assert "job 12" not in eval_before.output

    # category 4 (dart_compile), root cause, evidence 5, confidence 3.
    code, out = edit(monkeypatch, ["12"], "43", "missing import in main.dart\n5\n")

    assert code == 0, out
    assert "Job 12 was skipped" in out
    assert "line 10" in out  # the log is shown
    assert "Saved: job 12 labeled dart_compile (was skipped)" in out
    after = lines(skipped)
    assert after[0] == before[0]  # other lines byte for byte
    assert len(after) == 2
    edited = json.loads(after[1])
    assert {k: edited[k] for k in ("job_id", "category", "root_cause", "evidence_lines")} == {
        "job_id": 12,
        "category": "dart_compile",
        "root_cause": "missing import in main.dart",
        "evidence_lines": [5],
    }
    assert (edited["confidence"], edited["annotator"], edited["seconds"]) == (3, None, None)
    assert (edited["split"], edited["hint"]) == ("dev", None)
    assert edited["edited_at"] is not None
    assert all(json.loads(line)["category"] != "skip" for line in after)

    eval_after = CliRunner().invoke(app, ["eval", "--model", "regex-baseline", "--split", "dev"])
    assert eval_after.exit_code == 0, eval_after.output
    assert "[1/2] job 11" in eval_after.output
    assert "[2/2] job 12" in eval_after.output  # now scored


def test_skipping_again_keeps_the_skip(skipped: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    before = lines(skipped)

    code, out = edit(monkeypatch, ["12"], "s")

    assert code == 0, out
    assert "Still skipped; record unchanged." in out
    assert lines(skipped) == before


def test_last_still_passes_over_skips(skipped: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    code, out = edit(monkeypatch, ["--last"], "\r\r", "\n\n")

    assert code == 0, out
    assert "Editing label for job 11" in out
    assert "was skipped" not in out


# --- marking a label as a skip -------------------------------------------------------


def test_edit_marks_a_label_as_skip_and_eval_stops_scoring_it(
    skipped: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (skipped / "labels.jsonl").write_text(
        json.dumps(record(11, split="dev")) + "\n" + json.dumps(record(12, split="dev")) + "\n",
        encoding="utf-8",
    )
    before = lines(skipped)
    eval_before = CliRunner().invoke(app, ["eval", "--model", "regex-baseline", "--split", "dev"])
    assert "[2/2] job 12" in eval_before.output

    code, out = edit(monkeypatch, ["12"], "sy")

    assert code == 0, out
    assert "Replace the test_failure label for job 12 with a skip? (y/n)" in out
    assert "Saved: job 12 is now skipped (was test_failure)." in out
    after = lines(skipped)
    assert len(after) == 2
    assert after[0] == before[0]  # other lines byte for byte
    skip = json.loads(after[1])
    assert {k: skip[k] for k in ("job_id", "category", "annotator", "split")} == {
        "job_id": 12,
        "category": "skip",
        "annotator": "main",
        "split": "dev",
    }
    assert (skip["root_cause"], skip["evidence_lines"], skip["confidence"]) == ("", [], 0)
    assert (skip["hint"], skip["seconds"]) == (None, None)
    assert skip["labeled_at"] == "2026-10-30T00:00:00+00:00"  # when the job was first seen
    assert skip["edited_at"] is not None
    assert find_label(skipped / "labels.jsonl", 12, include_skips=True).label.category == "skip"
    with pytest.raises(LabelNotFoundError):
        find_label(skipped / "labels.jsonl", 12)  # no label left for job 12

    eval_after = CliRunner().invoke(app, ["eval", "--model", "regex-baseline", "--split", "dev"])
    assert eval_after.exit_code == 0, eval_after.output
    assert "[1/1] job 11" in eval_after.output
    assert "job 12" not in eval_after.output  # no longer scored


def test_answering_no_keeps_the_label(skipped: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    before = lines(skipped)

    code, out = edit(monkeypatch, ["11"], "sn")

    assert code == 0, out
    assert "Label unchanged." in out
    assert lines(skipped) == before


def test_a_label_marked_as_skip_can_be_labeled_again(
    skipped: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert edit(monkeypatch, ["11"], "sy")[0] == 0

    code, out = edit(monkeypatch, ["11"], "43", "missing import in main.dart\n5\n")

    assert code == 0, out
    assert "Saved: job 11 labeled dart_compile (was skipped)" in out


# --- frozen labels -------------------------------------------------------------------


@pytest.fixture
def split_labels(env: Path) -> Path:
    """Jobs 11, 12 in test2, 13 in dev; job 12's root cause is a marker."""
    (env / "labels.jsonl").write_text(
        json.dumps(record(11, split="test2")) + "\n"
        + json.dumps(record(12, split="test2", root_cause="SECRET-ROOT-CAUSE")) + "\n"
        + json.dumps(record(13, split="dev")) + "\n",
        encoding="utf-8",
    )  # fmt: skip
    return env


def run(args: list[str]) -> tuple[int, str]:
    result = CliRunner().invoke(app, ["label", *args], terminal_width=200)
    return result.exit_code, " ".join(result.output.split())


FROZEN = Path("docs/frozen")


def freeze_file(tmp: Path) -> Path:
    (path,) = sorted((tmp / FROZEN).glob("*.json"))
    return path


def test_freeze_records_the_split_without_log_text(split_labels: Path) -> None:
    code, out = run(["freeze", "--split", "test2"])

    assert code == 0, out
    assert "Froze 2 test2 labels" in out
    path = freeze_file(split_labels.parent)
    assert path.name == f"test2_{datetime.now(UTC).date().isoformat()}.json"
    text = path.read_text()
    assert "SECRET-ROOT-CAUSE" not in text  # only inside the record hash
    assert "line " not in text  # no log content
    body = json.loads(text)
    assert [e["job_id"] for e in body["labels"]] == [11, 12]
    assert set(body["labels"][0]) == {
        "job_id",
        "category",
        "evidence_lines",
        "confidence",
        "record_sha256",
    }
    assert len(body["set_sha256"]) == 64

    assert run(["freeze", "--split", "test2"]) == (
        0,
        "Nothing new to freeze in test2: 2 labels already frozen.",
    )


def test_edit_of_a_frozen_label_is_refused(
    split_labels: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert run(["freeze", "--split", "test2"])[0] == 0
    before = lines(split_labels)

    code, out = edit(monkeypatch, ["12"], "4", "x\n5\n")

    assert code == 1
    flat = " ".join(out.split())
    assert "Job 12 is frozen in docs/frozen/test2_" in flat
    assert '--unfreeze --reason "<why>"' in flat
    assert lines(split_labels) == before
    # Not frozen: the dev label and --last on it still edit normally.
    assert edit(monkeypatch, ["13"], "\r\r", "\n\n")[0] == 0


def test_unfreeze_needs_a_reason(split_labels: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert run(["freeze", "--split", "test2"])[0] == 0

    for args in (
        ["12", "--unfreeze"],
        ["12", "--reason", "x"],
        ["12", "--unfreeze", "--reason", " "],
    ):
        code, out = edit(monkeypatch, args, "")
        assert code == 2, out
        assert "--unfreeze and --reason" in out


def test_unfreeze_logs_the_change_and_verify_accepts_it(
    split_labels: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert run(["freeze", "--split", "test2"])[0] == 0

    # category 4 (dart_compile), new root cause, evidence 5, confidence 3
    code, out = edit(
        monkeypatch,
        ["12", "--unfreeze", "--reason", "guideline Q2: compile error first"],
        "43",
        "missing import\n5\n",
    )

    assert code == 0, out
    assert "Frozen label changed; logged in docs/frozen/changes.log" in " ".join(out.split())
    (entry,) = [json.loads(x) for x in (split_labels.parent / FROZEN / "changes.log").open()]
    assert entry["job_id"] == 12
    assert entry["reason"] == "guideline Q2: compile error first"
    assert entry["freeze_file"] == freeze_file(split_labels.parent).name
    assert (entry["old"]["category"], entry["new"]["category"]) == ("test_failure", "dart_compile")
    assert (entry["old"]["evidence_lines"], entry["new"]["evidence_lines"]) == ([3], [5])
    assert (entry["old"]["confidence"], entry["new"]["confidence"]) == (2, 3)
    assert "SECRET-ROOT-CAUSE" not in json.dumps(entry)  # root causes only as hashes
    assert entry["old"]["root_cause_sha256"] != entry["new"]["root_cause_sha256"]

    code, out = run(["verify-frozen"])
    assert code == 0, out
    assert "unfrozen test2_" in out
    assert "reason: guideline Q2: compile error first" in out
    assert "0 unlogged differences, 1 logged changes" in out


def test_verify_frozen_detects_a_manual_edit(split_labels: Path) -> None:
    assert run(["freeze", "--split", "test2"])[0] == 0
    assert run(["verify-frozen"]) == (
        0,
        "Checked 2 frozen labels in 1 freeze files: 0 unlogged differences, 0 logged changes.",
    )
    path = split_labels / "labels.jsonl"
    path.write_text(path.read_text().replace('"confidence": 2', '"confidence": 1', 1))

    code, out = run(["verify-frozen"])

    assert code == 1
    assert "DIFFERS test2_" in out
    assert "job 11: confidence: 2 -> 1" in out
    assert "1 unlogged differences" in out


def test_verify_frozen_detects_root_cause_edits_and_removed_labels(split_labels: Path) -> None:
    assert run(["freeze", "--split", "test2"])[0] == 0
    path = split_labels / "labels.jsonl"
    kept = [x for x in path.read_text().splitlines(keepends=True) if '"job_id": 11' not in x]
    path.write_text("".join(kept).replace("SECRET-ROOT-CAUSE", "other"))

    code, out = run(["verify-frozen"])

    assert code == 1
    assert "job 11: no record in labels.jsonl" in out
    assert "job 12: other fields of the record changed (e.g. root cause)" in out


def test_verify_frozen_detects_an_edited_freeze_file(split_labels: Path) -> None:
    assert run(["freeze", "--split", "test2"])[0] == 0
    path = freeze_file(split_labels.parent)
    body = json.loads(path.read_text())
    body["labels"] = body["labels"][:1]  # drop job 12 from the freeze
    path.write_text(json.dumps(body))

    code, out = run(["verify-frozen"])

    assert code == 1
    assert "freeze file edited: set hash does not match" in out


def test_new_labels_after_a_freeze_stay_editable_until_frozen(
    split_labels: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert run(["freeze", "--split", "test2"])[0] == 0
    path = split_labels / "labels.jsonl"
    with path.open("a") as fh:
        fh.write(json.dumps(record(14, split="test2")) + "\n")
    log = split_labels / "logs/o__a/14.log.gz"
    log.write_bytes(gzip.compress(LOG.encode()))

    assert edit(monkeypatch, ["14"], "\r\r", "\n\n")[0] == 0  # new label: allowed

    code, out = run(["freeze", "--split", "test2"])
    assert code == 0, out
    assert "Froze 1 test2 labels" in out
    assert "(2 were already frozen)" in out
    assert len(list((split_labels.parent / FROZEN).glob("*.json"))) == 2  # *_2.json
    assert edit(monkeypatch, ["14"], "\r\r", "\n\n")[0] == 1  # now frozen
    assert run(["verify-frozen"])[0] == 0


def test_review_passes_over_frozen_dev_labels(
    split_labels: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert run(["freeze", "--split", "dev"])[0] == 0

    code, out = review(monkeypatch, [])

    assert code == 0, out
    flat = " ".join(out.split())
    assert "job 13: frozen in docs/frozen/dev_" in flat
    assert "0 changed, 0 kept, 0 skipped (log missing), 1 frozen." in flat
