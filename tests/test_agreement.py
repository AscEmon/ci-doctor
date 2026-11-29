"""Inter-annotator agreement and the second-annotator labeling mode."""

import gzip
import hashlib
import json
from collections.abc import Iterator
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import typer
from typer.testing import CliRunner

from cidoc.cli import app
from cidoc.config import get_settings
from cidoc.db import DB_FILENAME, connect
from cidoc.labeling.agreement import cohen_kappa, compute_agreement
from cidoc.labeling.labels import (
    Label,
    agreement_sample,
    annotator_filename,
    load_labels,
    newest_labels,
)
from cidoc.miner.discover import RepoInfo, save_repo
from cidoc.miner.runs import FailedJob, insert_failure

# --- Cohen's kappa on fixed fixtures -------------------------------------------------


def pairs(*groups: tuple[str, str, int]) -> list[tuple[str, str]]:
    return [(a, b) for a, b, count in groups for _ in range(count)]


def test_kappa_textbook_two_category_example() -> None:
    # 50 items: both yes 20, A yes/B no 5, A no/B yes 10, both no 15.
    # po = 35/50 = 0.7; A yes 25, B yes 30 -> pe = (25*30 + 25*20) / 2500 = 0.5.
    data = pairs(("yes", "yes", 20), ("yes", "no", 5), ("no", "yes", 10), ("no", "no", 15))

    observed, expected, kappa = cohen_kappa(data)

    assert observed == pytest.approx(0.7)
    assert expected == pytest.approx(0.5)
    assert kappa == pytest.approx(0.4)


def test_kappa_three_categories() -> None:
    # po = 8/10; A: x5 y4 z1, B: x4 y4 z2 -> pe = (20 + 16 + 2) / 100 = 0.38.
    data = pairs(("x", "x", 4), ("y", "y", 3), ("z", "z", 1), ("x", "y", 1), ("y", "z", 1))

    observed, expected, kappa = cohen_kappa(data)

    assert observed == pytest.approx(0.8)
    assert expected == pytest.approx(0.38)
    assert kappa == pytest.approx(0.42 / 0.62)


def test_kappa_perfect_and_systematic_disagreement() -> None:
    assert cohen_kappa(pairs(("x", "x", 3), ("y", "y", 2)))[2] == pytest.approx(1.0)
    # Always opposite: po = 0, pe = 0.5 -> kappa = -1.
    assert cohen_kappa([("x", "y"), ("y", "x")])[2] == pytest.approx(-1.0)


def test_kappa_undefined_when_both_use_one_category() -> None:
    assert cohen_kappa(pairs(("x", "x", 4))) == (1.0, 1.0, None)
    assert cohen_kappa([]) == (None, None, None)


# --- compute_agreement ---------------------------------------------------------------


def label(job_id: int, category: str, **extra: object) -> Label:
    values: dict[str, object] = {
        "job_id": job_id,
        "repo": "o/a",
        "run_id": job_id,
        "category": category,
        "root_cause": f"cause {job_id} {category}",
        "evidence_lines": [3],
        "confidence": 2,
        "log_path": f"logs/o__a/{job_id}.log.gz",
        "labeled_at": "2026-11-01T00:00:00+00:00",
        "split": "test2",
        **extra,
    }
    return Label(**values)  # type: ignore[arg-type]


def test_compute_agreement_counts_matrix_and_disagreements() -> None:
    a = newest_labels(
        [
            label(1, "test_failure"),
            label(2, "dart_compile"),
            label(2, "test_failure"),  # newer label for job 2 wins
            label(3, "ci_config"),
            label(4, "infra_flaky"),  # only in A
        ]
    )
    b = newest_labels(
        [
            label(1, "test_failure"),
            label(2, "test_failure"),
            label(3, "infra_flaky"),
            label(5, "other"),  # only in B
            label(1, "skip"),  # not a category: ignored, job 1 keeps its label
        ]
    )

    result = compute_agreement(a, b)

    assert (result.n, result.only_a, result.only_b, result.agreed) == (3, 1, 1, 2)
    assert result.raw == pytest.approx(2 / 3)
    # A: test_failure 2, ci_config 1; B: test_failure 2, infra_flaky 1 -> pe = 4/9.
    assert result.expected == pytest.approx(4 / 9)
    assert result.kappa == pytest.approx((2 / 3 - 4 / 9) / (1 - 4 / 9))
    assert list(result.per_category) == ["test_failure", "infra_flaky", "ci_config"]
    assert result.per_category["test_failure"].specific_agreement == pytest.approx(1.0)
    assert result.per_category["ci_config"].specific_agreement == pytest.approx(0.0)
    assert result.confusion == {
        "test_failure": {"test_failure": 2},
        "ci_config": {"infra_flaky": 1},
    }
    assert [(d.job_id, d.a.category, d.b.category) for d in result.disagreements] == [
        (3, "ci_config", "infra_flaky")
    ]


def test_compute_agreement_with_no_overlap() -> None:
    result = compute_agreement({1: label(1, "other")}, {2: label(2, "other")})

    assert (result.n, result.raw, result.kappa, result.disagreements) == (0, None, None, [])


# --- sampling and names --------------------------------------------------------------


def test_agreement_sample_is_fixed_by_seed_and_ignores_file_order() -> None:
    labels = [label(j, "other", split="test2" if j % 2 else "dev") for j in range(1, 41)]
    forward = newest_labels(labels)
    backward = newest_labels(list(reversed(labels)))

    first = agreement_sample(forward, "test2", 5, seed=42)

    assert [lbl.job_id for lbl in first] == [
        lbl.job_id for lbl in agreement_sample(backward, "test2", 5, seed=42)
    ]
    assert len(first) == 5
    assert all(lbl.split == "test2" for lbl in first)
    assert [lbl.job_id for lbl in first] == sorted(lbl.job_id for lbl in first)
    assert len(agreement_sample(forward, "test2", 100, seed=42)) == 20
    assert agreement_sample(forward, "test1", 5, seed=42) == []


@pytest.mark.parametrize("name", ["", "Bob", "../x", "a b", "-x", "a" * 33])
def test_annotator_filename_rejects_unsafe_names(name: str) -> None:
    with pytest.raises(ValueError, match="annotator name"):
        annotator_filename(name)


def test_annotator_filename() -> None:
    assert annotator_filename("rafi_2") == "labels_rafi_2.jsonl"


# --- CLI -----------------------------------------------------------------------------

# The failed step's log triggers the dependency_resolution hint in a normal session.
LOG = (
    "2026-10-01T00:00:00Z ##[group]Run flutter pub get\n"
    + "".join(f"2026-10-01T00:00:00Z line {i}\n" for i in range(2, 8))
    + "2026-10-01T00:00:00Z Because app depends on foo ^9.0.0, version solving failed.\n"
    + "2026-10-01T00:00:00Z ##[error]Process completed with exit code 1.\n"
)
FIRST_ROOT_CAUSE = "PRIMARY-ROOT-CAUSE-must-not-be-shown"


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Path]:
    data_dir = tmp_path / "data"
    conn = connect(data_dir / DB_FILENAME)
    save_repo(conn, RepoInfo("o/a", 300, "main"), datetime(2026, 11, 1, tzinfo=UTC))
    primary = []
    for job_id in range(1, 7):
        log_path = f"logs/o__a/{job_id}.log.gz"
        (data_dir / log_path).parent.mkdir(parents=True, exist_ok=True)
        (data_dir / log_path).write_bytes(gzip.compress(LOG.encode()))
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
                failed_steps=["Run flutter pub get"],
                runner_os="Linux",
                created_at="2026-10-20T00:00:00Z",
                log_path=log_path,
                log_bytes=1,
                redactions=0,
            ),
        )
        primary.append(
            label(
                job_id,
                "store_release",
                root_cause=FIRST_ROOT_CAUSE,
                hint="dependency_resolution",
                hint_accepted=False,
                split="test2" if job_id <= 4 else "dev",
            )
        )
    conn.close()
    (data_dir / "labels.jsonl").write_text(
        "".join(json.dumps(asdict(lbl)) + "\n" for lbl in primary), encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GITHUB_TOKEN", "test-github-token-value")  # fake, tests only
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    get_settings.cache_clear()
    yield data_dir
    get_settings.cache_clear()


ANNOTATE = ["label", "--annotator", "bob", "--sample", "3", "--split", "test2", "--seed", "42"]


def run(
    monkeypatch: pytest.MonkeyPatch, args: list[str], keys: str = "q", answers: str = ""
) -> tuple[int, str]:
    pressed = iter(keys)
    monkeypatch.setattr(typer, "getchar", lambda: next(pressed))
    result = CliRunner().invoke(app, args, input=answers, terminal_width=200)
    return result.exit_code, " ".join(result.output.split())  # rich wraps long paths


def test_second_annotator_labels_blind_and_resumes(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    primary_before = (env / "labels.jsonl").read_bytes()

    # First job: 1 dependency_resolution, confidence 3; then quit on the second.
    code, out = run(monkeypatch, ANNOTATE, "13" + "q", "pub version conflict\n9\n")

    assert code == 0, out
    assert "Drew 3 of 4 test2 labels (seed 42)" in out
    assert "3 sampled jobs; 0 done, 3 to go" in out
    assert "version solving failed" in out  # the log is shown
    assert "hint:" not in out
    assert FIRST_ROOT_CAUSE not in out
    assert "Stopped: 1 labeled" in out
    assert (env / "labels.jsonl").read_bytes() == primary_before

    saved = load_labels(env / "labels_bob.jsonl")
    assert len(saved) == 1
    assert saved[0].category == "dependency_resolution"
    assert (saved[0].annotator, saved[0].split, saved[0].hint) == ("bob", "test2", None)
    assert saved[0].job_id <= 4  # sampled from test2 only

    code, out = run(monkeypatch, ANNOTATE, "q")
    assert code == 0, out
    assert "1 done, 2 to go" in out


def test_second_annotator_needs_seed_and_valid_name(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code, out = run(monkeypatch, ["label", "--annotator", "bob", "--sample", "3"])
    assert code == 2
    assert "--seed" in out

    code, out = run(monkeypatch, [*ANNOTATE[:2], "../evil", *ANNOTATE[3:]])
    assert code == 2
    assert "annotator name" in out
    assert not list(env.glob("labels_*"))


def test_agreement_command(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    b = env / "labels_bob.jsonl"
    b.write_text(
        json.dumps(asdict(label(1, "store_release", annotator="bob")))
        + "\n"
        + json.dumps(asdict(label(2, "dependency_resolution", annotator="bob")))
        + "\n",
        encoding="utf-8",
    )

    code, out = run(monkeypatch, ["agreement", "--a", str(env / "labels.jsonl"), "--b", str(b)])

    assert code == 0, out
    assert "jobs in both" in out
    assert "50.0% (1/2)" in out
    assert "Cohen's kappa" in out
    assert "1 disagreement job" in out
    assert "B: dependency_resolution (confidence 2)" in out


def test_agreement_command_missing_file(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    code, out = run(monkeypatch, ["agreement", "--b", str(env / "nope.jsonl")])

    assert code == 2
    assert "does not exist" in out


# --- frozen sample manifest ----------------------------------------------------------


def manifest(env: Path) -> dict[str, Any]:
    saved: dict[str, Any] = json.loads((env / "sample_bob.json").read_text(encoding="utf-8"))
    return saved


def add_test2_labels(env: Path, job_ids: range) -> None:
    with (env / "labels.jsonl").open("a", encoding="utf-8") as fh:
        for job_id in job_ids:
            fh.write(json.dumps(asdict(label(job_id, "other"))) + "\n")


def test_first_run_writes_manifest(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    labels_hash = hashlib.sha256((env / "labels.jsonl").read_bytes()).hexdigest()

    code, out = run(monkeypatch, ANNOTATE)

    assert code == 0, out
    saved = manifest(env)
    assert {k: saved[k] for k in ("annotator", "split", "sample", "seed", "labels_sha256")} == {
        "annotator": "bob",
        "split": "test2",
        "sample": 3,
        "seed": 42,
        "labels_sha256": labels_hash,
    }
    expected = agreement_sample(newest_labels(load_labels(env / "labels.jsonl")), "test2", 3, 42)
    assert saved["job_ids"] == [lbl.job_id for lbl in expected]


def test_adding_labels_after_first_run_does_not_change_the_sample(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run(monkeypatch, ANNOTATE)
    frozen = manifest(env)

    add_test2_labels(env, range(100, 140))
    grown = newest_labels(load_labels(env / "labels.jsonl"))
    redrawn = [lbl.job_id for lbl in agreement_sample(grown, "test2", 3, 42)]
    assert redrawn != frozen["job_ids"]  # a fresh draw would pick other jobs

    code, out = run(monkeypatch, ANNOTATE)

    assert code == 0, out
    assert manifest(env) == frozen  # file left as written
    assert "labels.jsonl changed since the sample was drawn" in out
    assert "3 sampled jobs; 0 done, 3 to go" in out
    assert "job " + str(frozen["job_ids"][0]) in out  # the session offers a frozen job


def test_resume_with_other_arguments_stops(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run(monkeypatch, ANNOTATE)
    other = [*ANNOTATE[:4], "4", *ANNOTATE[5:8], "7"]

    code, out = run(monkeypatch, other)

    assert code == 2
    assert "--sample 4 (manifest: 3)" in out
    assert "--seed 7 (manifest: 42)" in out
    assert "--split" not in out.split("different arguments")[1].split(".")[0]
    assert not (env / "labels_bob.jsonl").exists()


def test_invalid_manifest_stops(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (env / "sample_bob.json").write_text("{not json", encoding="utf-8")

    code, out = run(monkeypatch, ANNOTATE)

    assert code == 2
    assert "not a valid sample manifest" in out


def test_agreement_reports_sample_progress(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run(monkeypatch, ANNOTATE, "13" + "q", "pub version conflict\n9\n")

    code, out = run(monkeypatch, ["agreement", "--b", str(env / "labels_bob.jsonl")])

    assert code == 0, out
    assert "Sample progress: 1 of 3 jobs" in out
    assert "2 to go" in out


def test_second_annotator_skip_is_recorded_and_resume_moves_past_it(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code, out = run(monkeypatch, ANNOTATE, "s" + "q")

    assert code == 0, out
    assert "Stopped: 0 labeled, 1 skipped" in out
    saved = load_labels(env / "labels_bob.jsonl")
    assert [(lbl.category, lbl.annotator, lbl.split) for lbl in saved] == [("skip", "bob", "test2")]
    assert saved[0].seconds is not None

    code, out = run(monkeypatch, ANNOTATE, "q")
    assert "1 done, 2 to go" in out

    code, out = run(monkeypatch, ["agreement", "--b", str(env / "labels_bob.jsonl")])
    assert code == 0, out
    assert "Sample progress: 1 of 3 jobs" in out  # the skip counts as done
