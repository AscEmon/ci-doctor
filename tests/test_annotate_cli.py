"""`cidoc annotate-llm`: registration, options and end-to-end runs with a fake provider."""

import gzip
import json
import re
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from cidoc.analyze.preprocess import estimate_tokens
from cidoc.cli import app, context_length_hint
from cidoc.config import Settings
from cidoc.db import DB_FILENAME, connect
from cidoc.labeling.labels import Label, load_labels
from cidoc.llm.base import StructuredResponse, Usage
from cidoc.llm.openai_compat import OpenAICompatibleProvider
from cidoc.miner.discover import RepoInfo, save_repo
from cidoc.miner.runs import FailedJob, insert_failure
from tests.test_llm_oai import FakeServer, completion

OPTIONS = (
    "--provider",
    "--model",
    "--split",
    "--manifest",
    "--all",
    "--repeats",
    "--max-cost",
    "--dry-run",
    "--allow-same-model",
    "--with-fix",
    "--retry-invalid",
    "--purge",
    "--yes",
)
LOG = "".join(
    f"2026-10-01T00:00:00Z {line}\n"
    for line in ["##[group]Run flutter build apk", "error: foo not found", "##[error]exit 1"]
)
ANSWER = {
    "category": "dependency_resolution",
    "root_cause": "pub get: foo has no matching version",
    "evidence_lines": [2],
    "confidence": 2,
    "rule": "Q4 dependency_resolution: version solving failed",
}
OUT = "labels_llm-oai-fake-model.jsonl"
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def invoke(args: list[str]) -> tuple[int, str]:
    result = CliRunner().invoke(app, args, terminal_width=200, env={"COLUMNS": "200"})
    return result.exit_code, " ".join(ANSI.sub("", result.output).split())


class FakeProvider:
    def __init__(self) -> None:
        self.counted: int | None = None
        """Prompt tokens to report; None reports our own estimate (no cap)."""
        self.calls = 0
        self.users: list[str] = []
        self.model_name = "fake-model"

    @property
    def model(self) -> str:
        return self.model_name

    def generate_structured(
        self, system: str, user: str, schema: dict[str, Any]
    ) -> StructuredResponse:
        self.calls += 1
        self.users.append(user)
        counted = self.counted or estimate_tokens(system) + estimate_tokens(user)
        return StructuredResponse(json.dumps(ANSWER), True, "stop", None, Usage(counted, 50, 0.1))


@pytest.fixture
def env(data_dir: Path) -> Path:
    conn = connect(data_dir / DB_FILENAME)
    save_repo(conn, RepoInfo("o/app", 1, "main"), datetime(2026, 11, 1, tzinfo=UTC))
    labels = []
    for job_id, split in ((1, "test2"), (2, "test2"), (3, "dev")):
        log_path = f"logs/o__app/{job_id}.log.gz"
        (data_dir / log_path).parent.mkdir(parents=True, exist_ok=True)
        (data_dir / log_path).write_bytes(gzip.compress(LOG.encode()))
        insert_failure(
            conn,
            FailedJob(
                job_id=job_id,
                repo="o/app",
                run_id=job_id * 10,
                workflow_name="CI",
                workflow_path=".github/workflows/ci.yml",
                event="push",
                head_branch="main",
                head_sha="a" * 40,
                fix_sha="b" * 40,
                failed_steps=["Run flutter build apk"],
                runner_os="Linux",
                created_at="2026-10-20T00:00:00Z",
                log_path=log_path,
                log_bytes=1,
                redactions=0,
            ),
        )
        labels.append(
            Label(
                job_id,
                "o/app",
                job_id * 10,
                "other",
                "HUMAN-ROOT-CAUSE-never-in-prompt",
                [2],
                3,
                log_path,
                "2026-11-01",
                hint="infra_flaky",
                split=split,
            )
        )
    conn.close()
    (data_dir / "labels.jsonl").write_text(
        "".join(json.dumps(asdict(lbl)) + "\n" for lbl in labels), encoding="utf-8"
    )
    return data_dir


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeProvider:
    """The provider annotate-llm gets; it reports the model it was created for."""
    provider = FakeProvider()

    def create(settings: Settings, model: str | None = None, provider: str = "gemini") -> Any:
        fake_provider.model_name = model or settings.cidoc_model
        return fake_provider

    fake_provider = provider
    monkeypatch.setattr("cidoc.cli.create_provider", create)
    return provider


# --- registration --------------------------------------------------------------------


def test_root_help_lists_annotate_llm() -> None:
    code, out = invoke(["--help"])

    assert code == 0, out
    assert "annotate-llm" in out


def test_annotate_llm_help_shows_every_option() -> None:
    code, out = invoke(["annotate-llm", "--help"])

    assert code == 0, out
    for option in OPTIONS:
        assert option in out, option


# --- runs ----------------------------------------------------------------------------

RUN = ["annotate-llm", "--provider", "oai", "--model", "fake-model"]


def test_all_labels_the_split_and_never_touches_labels_jsonl(env: Path, fake: FakeProvider) -> None:
    human_before = (env / "labels.jsonl").read_bytes()

    code, out = invoke([*RUN, "--all", "--repeats", "2"])

    assert code == 0, out
    assert "Done: 4 labeled (0 from cache), 4 calls" in out
    labels = load_labels(env / OUT)
    assert [(lbl.job_id, lbl.repeat, lbl.split) for lbl in labels] == [
        (1, 0, "test2"),
        (1, 1, "test2"),
        (2, 0, "test2"),
        (2, 1, "test2"),
    ]
    assert {lbl.annotator for lbl in labels} == {"llm-oai-fake-model"}
    assert (env / "labels.jsonl").read_bytes() == human_before
    assert all("HUMAN-ROOT-CAUSE" not in u and "infra_flaky" not in u for u in fake.users)

    code, out = invoke([*RUN, "--all", "--repeats", "2"])
    assert code == 0, out
    assert "0 calls, 4 already done" in out


def test_manifest_labels_exactly_its_jobs(env: Path, fake: FakeProvider) -> None:
    manifest = env / "sample_bob.json"
    manifest.write_text(
        json.dumps(
            {
                "annotator": "bob",
                "split": "test2",
                "sample": 1,
                "seed": 42,
                "job_ids": [2],
                "labels_sha256": "",
                "created_at": "2026-11-29",
            }
        ),
        encoding="utf-8",
    )

    code, out = invoke([*RUN, "--manifest", str(manifest)])

    assert code == 0, out
    assert [lbl.job_id for lbl in load_labels(env / OUT)] == [2]

    code, out = invoke([*RUN, "--manifest", str(manifest), "--split", "dev"])
    assert code == 2
    assert "samples the test2 split, not --split dev" in out


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ([*RUN], "Give --manifest <file> or --all"),
        ([*RUN, "--all", "--manifest", "x.json"], "Give --manifest <file> or --all"),
        (["annotate-llm", "--provider", "oai", "--all"], "--provider oai needs --model"),
        (["annotate-llm", "--provider", "claude", "--all"], "--provider must be one of"),
        ([*RUN, "--all", "--split", "nope"], "--split must be one of"),
        ([*RUN, "--all", "--max-cost", "1"], "--max-cost needs a price for fake-model"),
    ],
)
def test_usage_errors(env: Path, fake: FakeProvider, args: list[str], message: str) -> None:
    code, out = invoke(args)

    assert code == 2, out
    assert message in out
    assert fake.calls == 0
    assert not (env / OUT).exists()


def test_gemini_with_the_analyzer_model_needs_allow_same_model(
    env: Path, fake: FakeProvider
) -> None:
    code, out = invoke(["annotate-llm", "--provider", "gemini", "--all"])
    assert code == 2
    assert "Refusing" in out
    assert "weakens the independence" in out
    assert fake.calls == 0

    code, out = invoke(["annotate-llm", "--provider", "gemini", "--all", "--allow-same-model"])
    assert code == 0, out
    assert "Warning:" in out
    assert "weakens the independence" in out


def test_dry_run_calls_no_model(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("dry run must not create a provider")

    monkeypatch.setattr("cidoc.cli.create_provider", refuse)

    code, out = invoke([*RUN, "--all", "--repeats", "3", "--dry-run"])

    assert code == 0, out
    assert "dry run: fake-model" in out
    assert re.search(r"API calls\W+6\b", out)
    assert not (env / OUT).exists()


def test_any_gemini_model_gets_the_independence_warning(env: Path, fake: FakeProvider) -> None:
    code, out = invoke(["annotate-llm", "--provider", "gemini", "--model", "gemini-9-pro", "--all"])

    assert code == 0, out
    assert "Warning: gemini-9-pro is a gemini model, the same family as the analyzer" in out
    assert "Refusing" not in out
    assert "(gemini family)" in out
    labels = load_labels(env / "labels_llm-gemini-gemini-9-pro.jsonl")
    assert {lbl.model_family for lbl in labels} == {"gemini"}


def test_gemini_through_an_openai_endpoint_is_checked_too(env: Path, fake: FakeProvider) -> None:
    code, out = invoke(
        ["annotate-llm", "--provider", "oai", "--model", "gemini-3.5-flash-lite", "--all"]
    )
    assert code == 2
    assert "Refusing" in out

    code, out = invoke(["annotate-llm", "--provider", "oai", "--model", "gemini-9-pro", "--all"])
    assert code == 0, out
    assert "same family as the analyzer" in out


def test_other_families_get_no_warning(env: Path, fake: FakeProvider) -> None:
    code, out = invoke(["annotate-llm", "--provider", "oai", "--model", "qwen2.5:7b", "--all"])

    assert code == 0, out
    assert "Warning" not in out
    assert "(qwen family)" in out
    assert {lbl.model_family for lbl in load_labels(env / "labels_llm-oai-qwen2-5-7b.jsonl")} == {
        "qwen"
    }


def test_retry_invalid_flag_reasks_invalid_answers(env: Path, fake: FakeProvider) -> None:
    replies = [json.dumps({**ANSWER, "evidence_lines": [99]}), json.dumps(ANSWER)]

    def answer(system: str, user: str, schema: dict[str, Any]) -> StructuredResponse:
        fake.calls += 1
        return StructuredResponse(
            replies.pop(0) if replies else json.dumps(ANSWER), True, "stop", None, Usage(0, 1, 0.1)
        )

    fake.generate_structured = answer  # type: ignore[method-assign]

    code, out = invoke([*RUN, "--all"])
    assert code == 1, out
    assert "1 invalid answers" in out

    code, out = invoke([*RUN, "--all"])
    assert code == 1
    assert fake.calls == 2  # cached invalid answer: no new call

    code, out = invoke([*RUN, "--all", "--retry-invalid"])
    assert code == 0, out
    assert fake.calls == 3
    assert sorted(lbl.job_id for lbl in load_labels(env / OUT)) == [1, 2]


def test_truncated_prompts_print_the_context_hint(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = FakeServer()

    def create(settings: Settings, model: str | None = None, provider: str = "gemini") -> Any:
        return OpenAICompatibleProvider(model=model or "m", base_url=server.base_url, rpm=1000)

    monkeypatch.setattr("cidoc.cli.create_provider", create)
    try:
        server.replies = [completion(json.dumps(ANSWER), prompt_tokens=30) for _ in range(2)]
        code, out = invoke([*RUN, "--all"])

        assert code == 1, out
        assert "invalid: prompt truncated by server context window" in out
        assert "2 answers were rejected: the server cut the prompt" in out
        assert re.search(r"OLLAMA_CONTEXT_LENGTH=\d+ ollama serve", out)
        assert "lower --token-budget (now 8000)" in out
        assert not (env / OUT).exists()
        assert not list((env / "cache" / "annotate").glob("*.json"))

        server.replies = [completion(json.dumps(ANSWER), prompt_tokens=50_000) for _ in range(2)]
        code, out = invoke([*RUN, "--all"])
        assert code == 0, out
        assert len(load_labels(env / OUT)) == 2
    finally:
        server.close()


@pytest.mark.parametrize(("tokens", "size"), [(1000, 2048), (6000, 8192), (7000, 16384)])
def test_context_length_hint(tokens: int, size: int) -> None:
    assert context_length_hint(tokens) == size


def test_a_capped_context_stops_the_run_with_the_restart_hint(
    env: Path, fake: FakeProvider
) -> None:
    longer = LOG + "".join(f"2026-10-01T00:00:01Z output {i}\n" for i in range(30))
    (env / "logs/o__app/2.log.gz").write_bytes(gzip.compress(longer.encode()))
    fake.counted = 2050

    code, out = invoke([*RUN, "--all", "--repeats", "2"])

    assert code == 1, out
    assert "Stopped: server context window is capped at ~2050 tokens" in out
    assert "3 calls were counted at 2050 prompt tokens" in out
    assert re.search(r"OLLAMA_CONTEXT_LENGTH=\d+ ollama serve", out)
    assert "lower --token-budget (now 8000)" in out
    assert "cidoc annotate-llm --provider oai --model fake-model --purge" in out
    assert fake.calls == 3  # job 1 twice, then job 2 revealed the cap
    assert [lbl.prompt_tokens for lbl in load_labels(env / OUT)] == [2050, 2050]


# --- --purge -------------------------------------------------------------------------

CACHE = Path("cache/annotate")


def cache_owners(data_dir: Path) -> list[str]:
    return sorted(json.loads(p.read_text())["annotator"] for p in (data_dir / CACHE).glob("*.json"))


def test_purge_deletes_only_this_annotators_file_and_cache(env: Path, fake: FakeProvider) -> None:
    assert invoke([*RUN, "--all"])[0] == 0
    other = ["annotate-llm", "--provider", "oai", "--model", "qwen2.5:7b", "--all"]
    assert invoke(other)[0] == 0
    # An entry from another prompt version, written before entries recorded the annotator.
    (env / CACHE / "old.json").write_text(
        json.dumps({"prompt_version": "old1", "model": "fake-model"})
    )
    (env / "labels_bob.jsonl").write_text("{}\n")
    human_before = (env / "labels.jsonl").read_bytes()

    code, out = invoke([*RUN, "--purge", "--yes"])

    assert code == 0, out
    assert f"{OUT} (2 labels)" in out
    assert "3 cached answers" in out
    assert "old1" in out
    assert not (env / OUT).exists()
    assert not (env / CACHE / "old.json").exists()
    assert cache_owners(env) == ["llm-oai-qwen2-5-7b"] * 2
    assert (env / "labels_llm-oai-qwen2-5-7b.jsonl").exists()
    assert (env / "labels_bob.jsonl").exists()
    assert (env / "labels.jsonl").read_bytes() == human_before

    # Purged: the next run asks the model again.
    calls = fake.calls
    assert invoke([*RUN, "--all"])[0] == 0
    assert fake.calls == calls + 2


def test_purge_asks_first_and_keeps_everything_on_no(env: Path, fake: FakeProvider) -> None:
    assert invoke([*RUN, "--all"])[0] == 0

    result = CliRunner().invoke(app, [*RUN, "--purge"], input="n\n")

    assert result.exit_code == 1
    assert "Delete these files?" in result.output
    assert "Nothing deleted." in result.output
    assert (env / OUT).exists()
    assert len(cache_owners(env)) == 2

    result = CliRunner().invoke(app, [*RUN, "--purge"], input="y\n")
    assert result.exit_code == 0, result.output
    assert not (env / OUT).exists()
    assert cache_owners(env) == []


def test_purge_with_nothing_to_delete(env: Path) -> None:
    code, out = invoke([*RUN, "--purge"])

    assert code == 0, out
    assert "Nothing to purge for llm-oai-fake-model." in out


def test_purge_refuses_a_file_linked_to_labels_jsonl(env: Path) -> None:
    (env / OUT).hardlink_to(env / "labels.jsonl")
    human_before = (env / "labels.jsonl").read_bytes()

    code, out = invoke([*RUN, "--purge", "--yes"])

    assert code == 2
    assert "refusing" in out
    assert (env / OUT).exists()
    assert (env / "labels.jsonl").read_bytes() == human_before


def test_purge_takes_no_run_options(env: Path) -> None:
    code, out = invoke([*RUN, "--purge", "--all"])

    assert code == 2
    assert "--purge takes only --provider and --model" in out
