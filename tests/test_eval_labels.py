"""`cidoc eval --labels/--manifest`: re-score cached predictions against another annotator."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from cidoc.cli import app
from cidoc.eval.results import RUNS_DIRNAME, load_run
from cidoc.eval.runner import load_cases
from cidoc.labeling.labels import Label, append_label
from cidoc.labeling.manifest import SampleManifest, write_manifest
from tests.datadir import add_label, log_text, store_job
from tests.fakes import VALID_DIAGNOSIS, ScriptedProvider, ok
from tests.test_eval import opener, setup_jobs


def run(*args: str) -> Any:
    return CliRunner().invoke(app, ["eval", *args], env={"COLUMNS": "400"})


def latest_run(data_dir: Path) -> Path:
    return sorted((data_dir / RUNS_DIRNAME).glob("*.json"))[-1]


def bob_label(job_id: int, category: str, split: str = "dev") -> Label:
    return Label(
        job_id=job_id,
        repo="o/a",
        run_id=job_id,
        category=category,
        root_cause="" if category == "skip" else "cause",
        evidence_lines=[5],
        confidence=2,
        log_path=f"logs/o__a/{job_id}.log.gz",
        labeled_at="2026-12-06T00:00:00+00:00",
        split=split,
        annotator="bob",
    )


def write_bob(data_dir: Path, labels: list[Label]) -> Path:
    path = data_dir / "labels_bob.jsonl"
    for label in labels:
        append_label(path, label)
    return path


def write_sample(data_dir: Path, job_ids: list[int], split: str = "dev") -> Path:
    path = data_dir / "sample_bob.json"
    write_manifest(
        path,
        SampleManifest(
            annotator="bob",
            split=split,
            sample=len(job_ids),
            seed=42,
            job_ids=job_ids,
            labels_sha256="",
            created_at="2026-12-06",
        ),
    )
    return path


@pytest.fixture
def cached(data_dir: Path, provider: ScriptedProvider, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Jobs 1-3 predicted (all dart_compile) and cached; afterwards no provider may be made."""
    setup_jobs(data_dir)
    provider.responses = [ok(VALID_DIAGNOSIS) for _ in range(3)]
    assert run("--model", "fake-model").exit_code == 0

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("--labels must not create a provider")

    monkeypatch.setattr("cidoc.cli.create_provider", refuse)
    monkeypatch.setattr("cidoc.cli.create_tool_provider", refuse)
    return data_dir


def test_load_cases_reads_another_file_restricted_to_jobs(data_dir: Path) -> None:
    setup_jobs(data_dir)
    bob = write_bob(
        data_dir, [bob_label(1, "other"), bob_label(2, "skip"), bob_label(3, "ci_config")]
    )

    loaded = load_cases(data_dir, opener(data_dir), labels_path=bob, jobs=frozenset({1, 2}))

    assert [(c.label.job_id, c.label.category) for c in loaded.cases] == [(1, "other")]
    assert loaded.labels_total == 1  # the skip is not a label


def test_scores_cached_predictions_against_other_labels(cached: Path) -> None:
    bob = write_bob(
        cached, [bob_label(1, "dart_compile"), bob_label(2, "other"), bob_label(3, "skip")]
    )
    sample = write_sample(cached, [1, 2, 3])

    result = run("--model", "fake-model", "--labels", str(bob), "--manifest", str(sample))

    assert result.exit_code == 0, result.output
    assert "2 of 3 jobs have a dev label" in result.output
    assert result.output.count("(cached)") == 2
    saved = load_run(latest_run(cached))
    assert [(i.job_id, i.gold) for i in saved.items] == [(1, "dart_compile"), (2, "other")]
    assert saved.metrics["accuracy"] == 0.5
    assert (saved.info.labels_file, saved.info.manifest) == (str(bob), str(sample))
    assert saved.info.not_cached == []


def test_jobs_without_a_cached_prediction_are_reported_not_called(cached: Path) -> None:
    store_job(cached, 4, log_text("Building flavor four"))
    bob = write_bob(cached, [bob_label(1, "dart_compile"), bob_label(4, "other")])

    result = run("--model", "fake-model", "--labels", str(bob))

    assert result.exit_code == 1
    assert "1 jobs have no cached prediction from fake-model" in result.output
    saved = load_run(latest_run(cached))
    assert [i.job_id for i in saved.items] == [1]
    assert saved.info.not_cached == [4]


def test_nothing_cached_exits_1(cached: Path) -> None:
    bob = write_bob(cached, [bob_label(1, "dart_compile")])

    result = run("--model", "other-model", "--labels", str(bob))

    assert result.exit_code == 1
    assert "No cached predictions from other-model" in result.output


def test_agent_with_labels_never_creates_a_tool_provider(cached: Path) -> None:
    bob = write_bob(cached, [bob_label(1, "dart_compile")])

    result = run("--model", "fake-model", "--agent", "--labels", str(bob))

    assert result.exit_code == 1  # Phase 1 cache entries are not agent results
    assert "No cached predictions from fake-model" in result.output


def test_manifest_without_labels_restricts_labels_jsonl(
    data_dir: Path, provider: ScriptedProvider
) -> None:
    setup_jobs(data_dir)
    provider.responses = [ok(VALID_DIAGNOSIS) for _ in range(2)]
    sample = write_sample(data_dir, [1, 3])

    result = run("--model", "fake-model", "--manifest", str(sample))

    assert result.exit_code == 0, result.output
    saved = load_run(latest_run(data_dir))
    assert [i.job_id for i in saved.items] == [1, 3]
    assert (saved.info.labels_file, saved.info.manifest) == (None, str(sample))


def test_without_labels_scoring_uses_labels_jsonl(data_dir: Path) -> None:
    setup_jobs(data_dir)
    write_bob(data_dir, [bob_label(1, "other")])

    result = run("--model", "regex-baseline")

    assert result.exit_code == 0, result.output
    saved = load_run(latest_run(data_dir))
    assert [i.gold for i in saved.items] == [
        "dart_compile",
        "dart_compile",
        "dependency_resolution",
    ]
    assert saved.info.labels_file is None


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--refresh"], "cached predictions only"),
        (["--dry-run"], "cached predictions only"),
        (["--show", "run.json"], "apply to a run"),
    ],
)
def test_labels_option_misuse_exits_2(data_dir: Path, extra: list[str], message: str) -> None:
    bob = write_bob(data_dir, [bob_label(1, "other")])

    result = run("--model", "fake-model", "--labels", str(bob), *extra)

    assert result.exit_code == 2
    assert message in result.output


def test_missing_labels_file_exits_2(data_dir: Path) -> None:
    result = run("--model", "fake-model", "--labels", "nope.jsonl")

    assert result.exit_code == 2
    assert "does not exist" in result.output


def test_manifest_of_another_split_exits_2(data_dir: Path) -> None:
    add_label(data_dir, 1, "dart_compile", split="test2")
    sample = write_sample(data_dir, [1], split="test2")

    result = run("--model", "fake-model", "--split", "dev", "--manifest", str(sample))

    assert result.exit_code == 2
    assert "samples the test2 split, not --split dev" in result.output


def test_a_newer_skip_drops_the_job(data_dir: Path) -> None:
    setup_jobs(data_dir)
    first = bob_label(1, "other")
    bob = write_bob(
        data_dir,
        [first, replace(first, category="skip"), bob_label(2, "skip"), bob_label(2, "ci_config")],
    )

    loaded = load_cases(data_dir, opener(data_dir), labels_path=bob)

    assert [(c.label.job_id, c.label.category) for c in loaded.cases] == [(2, "ci_config")]
