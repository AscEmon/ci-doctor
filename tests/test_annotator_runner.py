"""Annotation runner: cache, resume, repeats, failures, budget and the labels.jsonl guard."""

import json
import os
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from cidoc.analyze.costguard import BudgetExceededError, CostGuard
from cidoc.analyze.preprocess import estimate_tokens
from cidoc.analyze.prompt import GUIDELINE_PATH
from cidoc.annotator.cache import AnnotationCache, CachedAnswer, annotation_key, input_hash
from cidoc.annotator.fix import fetch_fix_summary, load_fix_shas
from cidoc.annotator.prompt import HEADER_LAYOUT, FixSummary, build_annotator_prompt
from cidoc.annotator.runner import (
    AnnotationTask,
    CapDetector,
    ContextCapError,
    MixedPromptVersionError,
    ProtectedPathError,
    RunContext,
    append_llm_label,
    guard_output_path,
    llm_annotator_name,
    model_family,
    plan_annotation,
    plan_purge,
    run_annotation,
)
from cidoc.db import DB_FILENAME, connect
from cidoc.labeling.labels import Label, annotator_filename, load_labels, newest_labels
from cidoc.labeling.session import Candidate
from cidoc.llm.base import LLMError, StructuredResponse, Usage
from cidoc.llm.openai_compat import PromptTruncatedError
from cidoc.llm.pricing import Price
from cidoc.miner.discover import RepoInfo, save_repo
from cidoc.miner.runs import FailedJob, insert_failure

NOW = datetime(2026, 11, 29, tzinfo=UTC)
PROMPT = build_annotator_prompt(GUIDELINE_PATH.read_text(encoding="utf-8"))
LOG = "".join(
    f"2026-10-01T00:00:00Z {line}\n"
    for line in ["##[group]Run flutter build apk", "error: foo not found", "##[error]exit 1"]
)
ANSWER: dict[str, Any] = {
    "category": "dependency_resolution",
    "root_cause": "pub get: foo has no matching version",
    "evidence_lines": [2],
    "confidence": 2,
    "rule": "Q4 dependency_resolution: version solving failed",
}
HUMAN = Label(1, "o/app", 10, "other", "c: d", [2], 2, "logs/o__app/1.log.gz", "2026-11-01")
HUMAN_LINE = json.dumps(asdict(HUMAN)) + "\n"


def candidate(job_id: int) -> Candidate:
    return Candidate(
        job_id=job_id,
        repo="o/app",
        run_id=job_id * 10,
        workflow_name="CI",
        workflow_path=".github/workflows/ci.yml",
        event="push",
        head_branch="main",
        failed_steps=["Run flutter build apk"],
        runner_os="Linux",
        log_path=f"logs/o__app/{job_id}.log.gz",
    )


def task(job_id: int, split: str = "test2", log: str = LOG) -> AnnotationTask:
    return AnnotationTask(candidate(job_id), split, log)


class FakeProvider:
    def __init__(
        self, replies: list[str | Exception] | None = None, counted: int | None = None
    ) -> None:
        self.replies = replies
        self.counted = counted
        """Prompt tokens to report; None reports our own estimate (no cap)."""
        self.calls = 0

    @property
    def model(self) -> str:
        return "fake-model"

    def generate_structured(
        self, system: str, user: str, schema: dict[str, Any]
    ) -> StructuredResponse:
        self.calls += 1
        reply: str | Exception = json.dumps(ANSWER)
        if self.replies:
            reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        # Reports what a server with a big enough context window would count.
        counted = self.counted or estimate_tokens(system) + estimate_tokens(user)
        return StructuredResponse(reply, True, "stop", None, Usage(counted, 100, 0.1))


def sent(job_id: int) -> int:
    """Our estimate of the prompt for `job_id`: what FakeProvider reports as counted."""
    return estimate_tokens(PROMPT.system) + estimate_tokens(
        PROMPT.build(candidate(job_id), LOG).user
    )


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    d = tmp_path / "data"
    d.mkdir()
    (d / "labels.jsonl").write_text(HUMAN_LINE, encoding="utf-8")
    return d


def context(
    data_dir: Path,
    provider: FakeProvider,
    guard: CostGuard | None = None,
    prompt: Any = PROMPT,
    name: str = "llm-fake-model",
) -> RunContext:
    return RunContext(
        provider=provider,
        prompt=prompt,
        cache=AnnotationCache.in_data_dir(data_dir),
        annotator=name,
        out_path=data_dir / annotator_filename(name),
        data_dir=data_dir,
        clock=lambda: NOW,
        guard=guard,
    )


# --- names and the labels.jsonl guard ------------------------------------------------


@pytest.mark.parametrize(
    ("provider", "model", "name"),
    [
        ("oai", "llama3.1:8b", "llm-oai-llama3-1-8b"),
        ("gemini", "gemini-3.5-flash-lite", "llm-gemini-gemini-3-5-flash-lite"),
    ],
)
def test_llm_annotator_name(provider: str, model: str, name: str) -> None:
    assert llm_annotator_name(provider, model) == name
    annotator_filename(name)  # valid as a file name


def test_long_names_are_cut_with_a_hash_and_stay_distinct() -> None:
    a = llm_annotator_name("oai", "Qwen/Qwen2.5-72B-Instruct-Turbo-Extra")
    b = llm_annotator_name("oai", "Qwen/Qwen2.5-72B-Instruct-Turbo-Other")

    assert a != b
    assert len(a) == 32
    assert a.startswith("llm-oai-qwen-qwen2-5-72")
    annotator_filename(a)


def test_guard_refuses_the_human_labels_file(data_dir: Path) -> None:
    for path in (data_dir / "labels.jsonl", data_dir / "x" / ".." / "labels.jsonl"):
        with pytest.raises(ProtectedPathError):
            guard_output_path(path, data_dir)
    assert guard_output_path(data_dir / "labels_llm-x.jsonl", data_dir)


def test_guard_refuses_links_to_the_human_labels_file(data_dir: Path) -> None:
    symlink = data_dir / "labels_llm-sym.jsonl"
    symlink.symlink_to(data_dir / "labels.jsonl")
    hardlink = data_dir / "labels_llm-hard.jsonl"
    os.link(data_dir / "labels.jsonl", hardlink)

    for path in (symlink, hardlink):
        with pytest.raises(ProtectedPathError):
            append_llm_label(path, data_dir, HUMAN)
    assert (data_dir / "labels.jsonl").read_text(encoding="utf-8") == HUMAN_LINE


def test_run_never_writes_the_human_labels_file(data_dir: Path) -> None:
    ctx = context(data_dir, FakeProvider())
    bad = RunContext(**{**ctx.__dict__, "out_path": data_dir / "labels.jsonl"})

    with pytest.raises(ProtectedPathError):
        run_annotation(bad, [task(1)], repeats=1)
    run_annotation(ctx, [task(1)], repeats=1)

    assert (data_dir / "labels.jsonl").read_text(encoding="utf-8") == HUMAN_LINE


# --- running -------------------------------------------------------------------------


def test_repeats_write_labels_with_annotator_fields(data_dir: Path) -> None:
    provider = FakeProvider()
    ctx = context(data_dir, provider)

    summary = run_annotation(ctx, [task(1), task(2, split="dev")], repeats=2)

    assert (summary.labeled, summary.calls, summary.cached, summary.failures) == (4, 4, 0, [])
    labels = load_labels(ctx.out_path)
    assert [(lbl.job_id, lbl.repeat) for lbl in labels] == [(1, 0), (1, 1), (2, 0), (2, 1)]
    first = labels[0]
    assert first == Label(
        job_id=1,
        repo="o/app",
        run_id=10,
        category="dependency_resolution",
        root_cause="pub get: foo has no matching version",
        evidence_lines=[2],
        confidence=2,
        log_path="logs/o__app/1.log.gz",
        labeled_at=NOW.isoformat(),
        split="test2",
        annotator="llm-fake-model",
        repeat=0,
        prompt_version=PROMPT.version,
        rule="Q4 dependency_resolution: version solving failed",
        model_family="unknown",
        prompt_tokens=estimate_tokens(PROMPT.system)
        + estimate_tokens(PROMPT.build(candidate(1), LOG).user),
    )
    assert labels[2].split == "dev"


def test_rerun_resumes_and_cache_makes_a_rewrite_free(data_dir: Path) -> None:
    provider = FakeProvider()
    ctx = context(data_dir, provider)
    run_annotation(ctx, [task(1)], repeats=2)

    again = run_annotation(ctx, [task(1), task(2)], repeats=2)
    assert (again.already_done, again.calls, again.labeled) == (2, 2, 2)

    ctx.out_path.unlink()
    rebuilt = run_annotation(ctx, [task(1), task(2)], repeats=2)
    assert (rebuilt.calls, rebuilt.cached, rebuilt.labeled) == (0, 4, 4)
    assert provider.calls == 4


def test_invalid_answer_is_cached_and_api_error_is_not(data_dir: Path) -> None:
    provider = FakeProvider([json.dumps({**ANSWER, "evidence_lines": [99]}), LLMError("down")])
    ctx = context(data_dir, provider)

    summary = run_annotation(ctx, [task(1), task(2)], repeats=1)

    assert summary.labeled == 0
    assert [(f.job_id, f.api_error) for f in summary.failures] == [(1, False), (2, True)]
    assert "were not in the log excerpt" in summary.failures[0].reason

    again = run_annotation(ctx, [task(1), task(2)], repeats=1)
    assert provider.calls == 3  # job 1 from cache (still invalid), job 2 retried
    assert again.labeled == 1
    assert [f.job_id for f in again.failures] == [1]


def test_budget_stops_before_the_call(data_dir: Path) -> None:
    provider = FakeProvider()
    guard = CostGuard(max_cost=0.000001, price=Price(input=1.0, output=1.0))

    with pytest.raises(BudgetExceededError):
        run_annotation(context(data_dir, provider, guard), [task(1)], repeats=1)

    assert provider.calls == 0


def test_budget_is_charged_per_call(data_dir: Path) -> None:
    guard = CostGuard(max_cost=1.0, price=Price(input=1.0, output=1.0))

    run_annotation(context(data_dir, FakeProvider(), guard), [task(1)], repeats=1)

    assert guard.spent == pytest.approx((sent(1) + 100) / 1_000_000)


def test_output_from_another_prompt_version_is_refused(data_dir: Path) -> None:
    run_annotation(context(data_dir, FakeProvider()), [task(1)], repeats=1)
    other = build_annotator_prompt(GUIDELINE_PATH.read_text(encoding="utf-8"), budget_tokens=99)

    with pytest.raises(MixedPromptVersionError, match=PROMPT.version):
        run_annotation(context(data_dir, FakeProvider(), prompt=other), [task(1)], repeats=1)


def test_newest_labels_uses_repeat_zero(data_dir: Path) -> None:
    ctx = context(
        data_dir, FakeProvider([json.dumps(ANSWER), json.dumps({**ANSWER, "category": "other"})])
    )
    run_annotation(ctx, [task(1)], repeats=2)

    assert newest_labels(load_labels(ctx.out_path))[1].category == "dependency_resolution"


def test_cache_key_covers_input_and_repeat() -> None:
    base = annotation_key("v", 1, "m", 0, "u")

    assert base == annotation_key("v", 1, "m", 0, "u")
    for other in (
        annotation_key("v2", 1, "m", 0, "u"),
        annotation_key("v", 2, "m", 0, "u"),
        annotation_key("v", 1, "m2", 0, "u"),
        annotation_key("v", 1, "m", 1, "u"),
        annotation_key("v", 1, "m", 0, "u2"),
    ):
        assert other != base


def test_header_layout_is_part_of_the_prompt_version() -> None:
    assert "event: {event} on {head_branch}" in HEADER_LAYOUT
    assert "url: https://github.com/{repo}/actions/runs/0/job/0" in HEADER_LAYOUT


# --- fix summary ---------------------------------------------------------------------


class FakeGitHub:
    def __init__(self, files: list[dict[str, Any]]) -> None:
        self.files = files
        self.urls: list[str] = []

    def get_json(self, url: str, params: dict[str, Any] | None = None) -> Any:
        self.urls.append(url)
        return {"files": self.files}


def test_fetch_fix_summary() -> None:
    github = FakeGitHub([{"filename": "pubspec.yaml", "status": "modified", "additions": 1}])

    summary = fetch_fix_summary(github, "o/app", "a" * 40, "b" * 40)  # type: ignore[arg-type]

    assert github.urls == [f"/repos/o/app/compare/{'a' * 40}...{'b' * 40}"]
    assert summary is not None
    assert summary.files[0].path == "pubspec.yaml"
    assert fetch_fix_summary(github, "o/app", "a" * 40, "a" * 40) == FixSummary(True)  # type: ignore[arg-type]
    assert fetch_fix_summary(github, "o/app", "a" * 40, None) is None  # type: ignore[arg-type]
    assert fetch_fix_summary(github, "o/app", "../x", "b" * 40) is None  # type: ignore[arg-type]
    assert len(github.urls) == 1


def test_load_fix_shas(tmp_path: Path) -> None:
    conn = connect(tmp_path / DB_FILENAME)
    save_repo(conn, RepoInfo("o/app", 1, "main"), NOW)
    insert_failure(
        conn,
        FailedJob(
            job_id=5,
            repo="o/app",
            run_id=50,
            workflow_name="CI",
            workflow_path="ci.yml",
            event="push",
            head_branch="main",
            head_sha="a" * 40,
            fix_sha="b" * 40,
            failed_steps=[],
            runner_os="Linux",
            created_at="2026-10-20T00:00:00Z",
            log_path="logs/x.log.gz",
            log_bytes=1,
            redactions=0,
        ),
    )

    assert load_fix_shas(conn, 5) == ("a" * 40, "b" * 40)
    assert load_fix_shas(conn, 6) == (None, None)
    conn.close()


def test_label_json_round_trip_keeps_llm_fields(data_dir: Path) -> None:
    run_annotation(context(data_dir, FakeProvider()), [task(1)], repeats=1)
    record = json.loads((data_dir / "labels_llm-fake-model.jsonl").read_text().splitlines()[0])

    assert {k: record[k] for k in ("annotator", "repeat", "prompt_version", "rule")} == {
        "annotator": "llm-fake-model",
        "repeat": 0,
        "prompt_version": PROMPT.version,
        "rule": ANSWER["rule"],
    }
    assert asdict(load_labels(data_dir / "labels_llm-fake-model.jsonl")[0])["repeat"] == 0


# --- model family and --retry-invalid ------------------------------------------------


@pytest.mark.parametrize(
    ("model", "family"),
    [
        ("gemini-3.5-flash-lite", "gemini"),
        ("models/gemini-2.5-pro", "gemini"),
        ("gemma3:12b", "gemma"),
        ("qwen2.5:7b", "qwen"),
        ("Qwen/Qwen2.5-72B-Instruct", "qwen"),
        ("llama3.1:8b", "llama"),
        ("meta-llama/Llama-3.3-70B", "llama"),
        ("mistral-small", "mistral"),
        ("gpt-4.1-mini", "openai"),
        ("deepseek-r1:14b", "deepseek"),
        ("my-finetune", "unknown"),
    ],
)
def test_model_family(model: str, family: str) -> None:
    assert model_family(model) == family


def test_labels_record_the_model_family(data_dir: Path) -> None:
    ctx = context(data_dir, FakeProvider())

    run_annotation(ctx, [task(1)], repeats=1)

    assert load_labels(ctx.out_path)[0].model_family == "unknown"  # "fake-model"


def test_retry_invalid_asks_again_only_for_invalid_cached_answers(data_dir: Path) -> None:
    invalid = json.dumps({**ANSWER, "confidence": 9})
    provider = FakeProvider([invalid, json.dumps(ANSWER), json.dumps(ANSWER)])
    ctx = context(data_dir, provider)
    first = run_annotation(ctx, [task(1), task(2)], repeats=1)
    assert ([f.job_id for f in first.failures], first.labeled) == ([1], 1)

    plain = run_annotation(ctx, [task(1), task(2)], repeats=1)
    assert provider.calls == 2  # default rerun: free, job 1 still invalid from cache
    assert [f.job_id for f in plain.failures] == [1]

    plan = plan_annotation(
        PROMPT, ctx.cache, "fake-model", ctx.out_path, data_dir, [task(1), task(2)], 1, True
    )
    assert (len(plan.calls), plan.cached, plan.already_done) == (1, 0, 1)

    retry = RunContext(**{**ctx.__dict__, "retry_invalid": True})
    again = run_annotation(retry, [task(1), task(2)], repeats=1)
    assert provider.calls == 3  # only job 1 asked again; job 2 already written
    assert (again.labeled, again.failures, again.already_done) == (1, [], 1)
    assert sorted(lbl.job_id for lbl in load_labels(ctx.out_path)) == [1, 2]


def test_truncated_prompt_is_invalid_charged_and_not_cached(data_dir: Path) -> None:
    truncated = PromptTruncatedError(40, 3000, Usage(40, 5, 0.1))
    provider = FakeProvider([truncated, json.dumps(ANSWER)])
    guard = CostGuard(max_cost=1.0, price=Price(input=1.0, output=1.0))
    ctx = context(data_dir, provider, guard)

    first = run_annotation(ctx, [task(1)], repeats=1)

    assert (first.labeled, first.calls, first.truncated, first.truncated_max_expected) == (
        0,
        1,
        1,
        3000,
    )
    failure = first.failures[0]
    assert failure.reason.startswith("prompt truncated by server context window")
    assert failure.api_error is False
    assert guard.spent == pytest.approx(45 / 1_000_000)  # the cut call was billed
    assert not list(ctx.cache.directory.glob("*.json"))  # not cached

    again = run_annotation(ctx, [task(1)], repeats=1)
    assert provider.calls == 2  # asked again, not served from cache
    assert (again.labeled, again.failures) == (1, [])


# --- lenient evidence_lines: cached invalid answers are parsed again ---------------------

TWELVE = {**ANSWER, "evidence_lines": [2, 1, 3, 2, 1, 3, 2, 1, 3, 2, 1, 3]}


def cache_old_invalid(ctx: RunContext, job_id: int, text: str, failure: str) -> str:
    """An entry as the strict rule cached it: invalid, with the raw answer kept."""
    item = ctx.prompt.build(candidate(job_id), LOG)
    key = annotation_key(ctx.prompt.version, job_id, "fake-model", 0, input_hash(item.user))
    ctx.cache.put(key, CachedAnswer(None, failure, text, Usage(1000, 100, 0.1)), {})
    return key


def test_cached_invalid_answer_is_reparsed_into_a_valid_label(data_dir: Path) -> None:
    provider = FakeProvider()
    ctx = context(data_dir, provider)
    key = cache_old_invalid(
        ctx, 1, json.dumps(TWELVE), "schema mismatch: evidence_lines: List should have at most 4"
    )
    plan = plan_annotation(PROMPT, ctx.cache, "fake-model", ctx.out_path, data_dir, [task(1)], 1)
    assert (len(plan.calls), plan.cached) == (0, 1)  # the dry run sees it as free

    summary = run_annotation(ctx, [task(1)], repeats=1)

    assert provider.calls == 0  # no new model call
    assert (summary.labeled, summary.cached, summary.failures) == (1, 1, [])
    label = load_labels(ctx.out_path)[0]
    assert label.evidence_lines == [2, 1, 3, 2]
    assert label.warnings == ["evidence_lines had 12 entries; kept the first 4 [2, 1, 3, 2]"]
    entry = ctx.cache.get(key)
    assert entry is not None and entry.annotation is not None  # cache updated to valid
    assert entry.warnings == label.warnings


def test_cached_invalid_without_raw_text_needs_retry_invalid(data_dir: Path) -> None:
    provider = FakeProvider()
    ctx = context(data_dir, provider)
    cache_old_invalid(ctx, 1, "", "schema mismatch: evidence_lines: too long")

    still = run_annotation(ctx, [task(1)], repeats=1)
    assert (provider.calls, still.labeled) == (0, 0)

    retry = RunContext(**{**ctx.__dict__, "retry_invalid": True})
    again = run_annotation(retry, [task(1)], repeats=1)
    assert (provider.calls, again.labeled) == (1, 1)


def test_cached_incomplete_answer_is_not_reparsed(data_dir: Path) -> None:
    provider = FakeProvider()
    ctx = context(data_dir, provider)
    cache_old_invalid(ctx, 1, json.dumps(ANSWER), "incomplete answer (length)")

    summary = run_annotation(ctx, [task(1)], repeats=1)

    assert (provider.calls, summary.labeled) == (0, 0)
    assert summary.failures[0].reason == "incomplete answer (length)"


def test_new_answer_with_twelve_lines_is_labeled_with_a_warning(data_dir: Path) -> None:
    ctx = context(data_dir, FakeProvider([json.dumps(TWELVE)]))

    run_annotation(ctx, [task(1)], repeats=1)

    label = load_labels(ctx.out_path)[0]
    assert (label.evidence_lines, len(label.warnings or [])) == ([2, 1, 3, 2], 1)


def test_plan_purge_refuses_names_that_are_not_llm_annotators(tmp_path: Path) -> None:
    for name in ("bob", "main", "human"):
        with pytest.raises(ProtectedPathError, match="not an LLM annotator"):
            plan_purge(tmp_path, name, "m")


# --- context cap: the same prompt_tokens for prompts of different sizes -----------------


def long_log(lines: int) -> str:
    return LOG + "".join(f"2026-10-01T00:00:01Z step output {i}\n" for i in range(lines))


def test_cap_detector() -> None:
    caps = CapDetector()
    assert caps.add(2050, 9000) is None
    assert caps.add(2050, 9000) is None
    assert caps.add(2050, 9000) is None  # same prompt three times: no evidence of a cap
    assert caps.add(2050, 7000) == 2050

    caps = CapDetector()
    assert [caps.add(0, e) for e in (1, 2, 3, 4)] == [None] * 4  # nothing reported
    assert [caps.add(c, e) for c, e in ((10, 1), (20, 2), (30, 3))] == [None] * 3
    assert caps.max_expected == 4


def test_labels_store_the_servers_prompt_tokens(data_dir: Path) -> None:
    ctx = context(data_dir, FakeProvider(counted=1234))

    run_annotation(ctx, [task(1)], repeats=2)

    assert [lbl.prompt_tokens for lbl in load_labels(ctx.out_path)] == [1234, 1234]


def test_a_capped_server_stops_the_run(data_dir: Path) -> None:
    provider = FakeProvider(counted=2050)
    ctx = context(data_dir, provider)
    tasks = [task(1), task(2, log=long_log(20)), task(3, log=long_log(40)), task(4)]

    with pytest.raises(ContextCapError, match="server context window is capped at ~2050 tokens"):
        run_annotation(ctx, tasks, repeats=1)

    assert provider.calls == 3  # stopped at the third call, job 4 never asked
    labels = load_labels(ctx.out_path)
    assert [(lbl.job_id, lbl.prompt_tokens) for lbl in labels] == [(1, 2050), (2, 2050)]


def test_cap_error_carries_the_run_so_far(data_dir: Path) -> None:
    ctx = context(data_dir, FakeProvider(counted=2050))
    tasks = [task(1), task(2, log=long_log(20)), task(3, log=long_log(40))]

    with pytest.raises(ContextCapError) as caught:
        run_annotation(ctx, tasks, repeats=1)

    assert (caught.value.cap, caught.value.calls) == (2050, 3)
    longest = PROMPT.build(candidate(3), long_log(40)).user
    assert caught.value.max_expected == estimate_tokens(PROMPT.system) + estimate_tokens(longest)
    assert caught.value.summary.labeled == 2


def test_truncated_calls_count_towards_the_cap(data_dir: Path) -> None:
    truncated = [PromptTruncatedError(2050, 9000, Usage(2050, 5, 0.1)) for _ in range(2)]
    provider = FakeProvider([*truncated], counted=2050)
    ctx = context(data_dir, provider)

    with pytest.raises(ContextCapError):
        run_annotation(ctx, [task(1), task(2, log=long_log(20)), task(3)], repeats=1)


def test_repeats_of_one_prompt_at_one_count_are_not_a_cap(data_dir: Path) -> None:
    ctx = context(data_dir, FakeProvider(counted=2050))

    summary = run_annotation(ctx, [task(1)], repeats=4)

    assert (summary.labeled, summary.failures) == (4, [])


def test_cached_answers_do_not_count_towards_the_cap(data_dir: Path) -> None:
    ctx = context(data_dir, FakeProvider(counted=2050))
    tasks = [task(1), task(2, log=long_log(20))]
    run_annotation(ctx, tasks, repeats=1)
    ctx.out_path.unlink()  # labels gone, answers still cached

    summary = run_annotation(ctx, [*tasks, task(3)], repeats=1)  # one new call only

    assert (summary.labeled, summary.cached, summary.calls) == (3, 2, 1)
