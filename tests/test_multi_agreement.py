"""Multi-annotator agreement: Fleiss' kappa, skips, self-consistency, calibration, CLI."""

import json
import re
from dataclasses import asdict
from pathlib import Path

import pytest
from typer.testing import CliRunner

from cidoc.cli import app
from cidoc.labeling.labels import Label
from cidoc.labeling.manifest import SampleManifest, write_manifest
from cidoc.labeling.multi_agreement import (
    MultiAgreement,
    annotator_name,
    build_annotator,
    compute_multi_agreement,
    fleiss_kappa,
    self_consistency,
)

# --- Fleiss' kappa on fixed fixtures -------------------------------------------------

# Fleiss (1971) worked example as given on Wikipedia ("Fleiss' kappa"): 10 items,
# 14 raters, 5 categories; kappa = 0.210.
FLEISS_COUNTS = [
    [0, 0, 0, 0, 14],
    [0, 2, 6, 4, 2],
    [0, 0, 3, 5, 6],
    [0, 3, 9, 2, 0],
    [2, 2, 8, 1, 1],
    [7, 7, 0, 0, 0],
    [3, 2, 6, 3, 0],
    [2, 5, 3, 2, 2],
    [6, 5, 2, 1, 0],
    [0, 2, 2, 3, 7],
]


def ratings_from_counts(counts: list[list[int]]) -> list[list[str]]:
    return [[f"c{j}" for j, n in enumerate(row) for _ in range(n)] for row in counts]


def test_fleiss_kappa_reference_example() -> None:
    assert fleiss_kappa(ratings_from_counts(FLEISS_COUNTS)) == pytest.approx(0.20993, abs=1e-4)


def test_fleiss_kappa_edge_cases() -> None:
    assert fleiss_kappa([["a", "a"], ["b", "b"], ["c", "c"]]) == pytest.approx(1.0)
    assert fleiss_kappa([["a", "a"], ["a", "a"]]) is None  # one category: undefined
    assert fleiss_kappa([]) is None
    # Two raters always disagreeing on two categories: P = 0, Pe = 0.5 -> -1.
    assert fleiss_kappa([["a", "b"], ["b", "a"]]) == pytest.approx(-1.0)
    with pytest.raises(ValueError, match="same number"):
        fleiss_kappa([["a", "a"], ["a", "a", "b"]])


def test_self_consistency_counts_only_complete_jobs() -> None:
    repeats = {
        1: {0: "test_failure", 1: "test_failure", 2: "test_failure"},
        2: {0: "skip", 1: "skip", 2: "skip"},
        3: {0: "ci_config", 1: "infra_flaky", 2: "ci_config"},
        4: {0: "other", 1: "other"},  # repeat 2 missing: left out
    }

    result = self_consistency(repeats)

    assert result is not None
    assert (result.repeats, result.items, result.all_agree) == (3, 3, 2)
    assert result.all_agree_rate == pytest.approx(2 / 3)
    expected = fleiss_kappa(
        [[c for _, c in sorted(r.items())] for j, r in repeats.items() if j != 4]
    )
    assert result.fleiss_kappa == pytest.approx(expected)
    assert self_consistency({}) is None


# --- pairs, skips, calibration -------------------------------------------------------


def label(job_id: int, category: str, confidence: int = 2, **extra: object) -> Label:
    return Label(
        job_id=job_id,
        repo="o/app",
        run_id=job_id,
        category=category,
        root_cause=f"{category}: cause",
        evidence_lines=[] if category == "skip" else [1],
        confidence=confidence,
        log_path=f"logs/{job_id}.log.gz",
        labeled_at="2026-11-29",
        **extra,  # type: ignore[arg-type]
    )


HUMAN = [
    label(1, "test_failure"),
    label(2, "ci_config"),
    label(3, "dart_compile"),
    label(4, "infra_flaky"),
]
BOB = [label(1, "test_failure"), label(2, "infra_flaky"), label(3, "dart_compile")]
LLM = [
    # job 1: right at confidence 3, consistent over 2 repeats
    label(1, "test_failure", 3, repeat=0, model_family="qwen"),
    label(1, "test_failure", 3, repeat=1, model_family="qwen"),
    # job 2: wrong at confidence 3; repeats disagree
    label(2, "other", 3, repeat=0, model_family="qwen"),
    label(2, "ci_config", 3, repeat=1, model_family="qwen"),
    # job 3: skip
    label(3, "skip", 1, repeat=0, model_family="qwen"),
    label(3, "skip", 1, repeat=1, model_family="qwen"),
    # job 4: right at confidence 1
    label(4, "infra_flaky", 1, repeat=0, model_family="qwen"),
    label(4, "infra_flaky", 1, repeat=1, model_family="qwen"),
]


def result() -> MultiAgreement:
    files = [
        build_annotator("human", "labels.jsonl", HUMAN),
        build_annotator("bob", "labels_bob.jsonl", BOB),
        build_annotator("llm-oai-qwen", "labels_llm-oai-qwen.jsonl", LLM),
    ]
    return compute_multi_agreement(files, "human")


def test_pairs_exclude_skips_and_count_them() -> None:
    r = result()

    human_llm = r.pair("human", "llm-oai-qwen")
    assert human_llm is not None
    assert (human_llm.shared, human_llm.skipped, human_llm.agreement.n) == (4, 1, 3)
    assert human_llm.agreement.agreed == 2
    assert [d.job_id for d in human_llm.agreement.disagreements] == [2]
    human_bob = r.pair("bob", "human")
    assert human_bob is not None
    assert (human_bob.shared, human_bob.skipped, human_bob.agreement.n) == (3, 0, 3)
    assert len(r.pairs) == 3


def test_skip_rate_consistency_and_calibration_per_annotator() -> None:
    stats = {a.name: a for a in result().annotators}

    llm = stats["llm-oai-qwen"]
    assert (llm.answered, llm.skips, llm.skip_rate) == (4, 1, 0.25)
    assert llm.model_family == "qwen"
    assert llm.consistency is not None
    assert (llm.consistency.items, llm.consistency.all_agree) == (4, 3)
    assert llm.calibration is not None
    assert (llm.calibration[3].n, llm.calibration[3].agreed) == (2, 1)
    assert (llm.calibration[1].n, llm.calibration[1].agreed) == (1, 1)  # the skip is left out
    assert llm.calibration[2].rate is None
    assert stats["human"].calibration is None
    assert stats["bob"].consistency is None


def test_primary_is_repeat_zero_and_keeps_skips() -> None:
    f = build_annotator("x", "x", LLM)

    assert f.primary[2].category == "other"
    assert f.primary[3].category == "skip"


@pytest.mark.parametrize(
    ("file_name", "name"),
    [
        ("labels.jsonl", "human"),
        ("labels_bob.jsonl", "bob"),
        ("labels_llm-oai-qwen2-5-7b.jsonl", "llm-oai-qwen2-5-7b"),
        ("other.jsonl", "other"),
    ],
)
def test_annotator_name(file_name: str, name: str) -> None:
    assert annotator_name(file_name) == name


# --- CLI -----------------------------------------------------------------------------

ANSI = re.compile(r"\x1b\[[0-9;]*m")


def write(path: Path, labels: list[Label]) -> Path:
    path.write_text("".join(json.dumps(asdict(lbl)) + "\n" for lbl in labels), encoding="utf-8")
    return path


def invoke(args: list[str]) -> tuple[int, str]:
    out = CliRunner().invoke(app, args, terminal_width=250, env={"COLUMNS": "250"})
    return out.exit_code, " ".join(ANSI.sub("", out.output).split())


@pytest.fixture
def files(data_dir: Path) -> list[Path]:
    data_dir.mkdir(parents=True, exist_ok=True)
    return [
        write(data_dir / "labels_bob.jsonl", BOB),
        write(data_dir / "labels.jsonl", HUMAN),
        write(data_dir / "labels_llm-oai-qwen.jsonl", LLM),
    ]


def test_files_report(files: list[Path]) -> None:
    code, out = invoke(["agreement", "--files", *map(str, files)])

    assert code == 0, out
    assert "human (main)" in out  # labels.jsonl is the main file even when not first
    assert "pairwise Cohen's kappa" in out
    assert "self-consistency across repeats" in out
    assert "confidence calibration: agreement with human" in out
    assert re.search(r"human\W+llm-oai-qwen\W+4\W+1\W+3\W+66\.7%", out)
    assert "human vs llm-oai-qwen: 1 disagreement job 2" in out
    assert "75.0% (3/4)" in out  # all repeats agree


def test_files_repeated_option_form_and_main(files: list[Path]) -> None:
    args = ["agreement"]
    for f in files:
        args += ["--files", str(f)]

    code, out = invoke([*args, "--main", str(files[0])])

    assert code == 0, out
    assert "bob (main)" in out
    assert "confidence calibration: agreement with bob" in out


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--b", "x.jsonl"], "Use --files or --a/--b, not both"),
        (["--main", "nope.jsonl"], "is not one of --files"),
    ],
)
def test_files_usage_errors(files: list[Path], extra: list[str], message: str) -> None:
    code, out = invoke(["agreement", "--files", *map(str, files), *extra])

    assert code == 2
    assert message in out


def test_files_needs_two_distinct_existing_files(files: list[Path], data_dir: Path) -> None:
    assert "at least two" in invoke(["agreement", "--files", str(files[0])])[1]
    assert "same file twice" in invoke(["agreement", "--files", str(files[0]), str(files[0])])[1]
    assert "does not exist" in invoke(["agreement", "--files", str(files[0]), "nope.jsonl"])[1]


def test_two_file_usage_still_works(files: list[Path]) -> None:
    code, out = invoke(["agreement", "--a", str(files[1]), "--b", str(files[0])])

    assert code == 0, out
    assert "annotator agreement" in out
    assert "Cohen's kappa" in out


def test_human_skips_count_like_llm_skips() -> None:
    bob = [
        *BOB,
        Label(4, "o/app", 4, "skip", "", [], 0, "logs/4.log.gz", "2026-11-29", annotator="bob"),
    ]
    files = [
        build_annotator("human", "labels.jsonl", HUMAN),
        build_annotator("bob", "labels_bob.jsonl", bob),
        build_annotator("llm-oai-qwen", "labels_llm-oai-qwen.jsonl", LLM),
    ]

    r = compute_multi_agreement(files, "human")

    stats = {a.name: a for a in r.annotators}
    assert (stats["bob"].answered, stats["bob"].skips, stats["bob"].skip_rate) == (4, 1, 0.25)
    human_bob = r.pair("human", "bob")
    assert human_bob is not None
    assert (human_bob.shared, human_bob.skipped, human_bob.agreement.n) == (4, 1, 3)
    bob_llm = r.pair("bob", "llm-oai-qwen")
    assert bob_llm is not None
    # job 3 skipped by the LLM, job 4 by bob: both left out of the pair's kappa
    assert (bob_llm.shared, bob_llm.skipped, bob_llm.agreement.n) == (4, 2, 2)
    calibration = stats["bob"].calibration
    assert calibration is not None
    assert sum(b.n for b in calibration.values()) == 3  # the skip is not calibrated


# --- --manifest job filter -----------------------------------------------------------


def test_jobs_filter_restricts_every_annotator_and_pair() -> None:
    files = [
        build_annotator("human", "labels.jsonl", HUMAN),
        build_annotator("bob", "labels_bob.jsonl", BOB),
        build_annotator("llm-oai-qwen", "labels_llm-oai-qwen.jsonl", LLM),
    ]

    r = compute_multi_agreement(files, "human", frozenset({2, 4, 99}))

    assert r.jobs == 3
    stats = {a.name: a for a in r.annotators}
    assert (stats["human"].answered, stats["bob"].answered) == (2, 1)
    llm = stats["llm-oai-qwen"]
    assert llm.consistency is not None
    assert (llm.consistency.items, llm.consistency.all_agree) == (2, 1)
    human_llm = r.pair("human", "llm-oai-qwen")
    assert human_llm is not None
    assert (human_llm.shared, human_llm.skipped, human_llm.agreement.n) == (2, 0, 2)
    human_bob = r.pair("human", "bob")
    assert human_bob is not None
    assert (human_bob.shared, human_bob.agreement.n) == (1, 1)


def test_no_jobs_filter_reports_none() -> None:
    assert result().jobs is None


def write_manifest_file(path: Path, job_ids: list[int]) -> Path:
    write_manifest(
        path,
        SampleManifest(
            annotator="bob",
            split="test2",
            sample=len(job_ids),
            seed=42,
            job_ids=job_ids,
            labels_sha256="",
            created_at="2026-12-06",
        ),
    )
    return path


def test_files_with_manifest_reports_jobs_compared_per_pair(
    files: list[Path], data_dir: Path
) -> None:
    manifest = write_manifest_file(data_dir / "sample_x.json", [1, 2, 3])

    code, out = invoke(["agreement", "--files", *map(str, files), "--manifest", str(manifest)])

    assert code == 0, out
    assert f"Restricted every pair to the 3 jobs in {manifest}" in out
    assert "pairs, within the 3 manifest jobs" in out
    assert "bob vs human: 3 of 3 manifest jobs compared (3 answered by both, 0 skipped" in out
    assert (
        "human vs llm-oai-qwen: 2 of 3 manifest jobs compared (3 answered by both, 1 skipped" in out
    )


@pytest.mark.parametrize("content", [None, "not json"])
def test_manifest_missing_or_invalid(
    files: list[Path], data_dir: Path, content: str | None
) -> None:
    manifest = data_dir / "sample_x.json"
    if content is not None:
        manifest.write_text(content, encoding="utf-8")

    code, out = invoke(["agreement", "--files", *map(str, files), "--manifest", str(manifest)])

    assert code == 2
    assert ("does not exist" if content is None else "not a valid sample manifest") in out


def test_manifest_applies_to_files_only(files: list[Path]) -> None:
    code, out = invoke(["agreement", "--b", str(files[0]), "--manifest", "m.json"])

    assert code == 2
    assert "--manifest applies to --files" in out
