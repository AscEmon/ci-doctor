"""Visible waiting: one line per retry, request timeouts, and a clean stop at the daily quota."""

from pathlib import Path
from typing import Any

import httpx
import pytest
from google.genai import errors
from pydantic import SecretStr
from typer.testing import CliRunner

from cidoc.annotator.runner import run_annotation
from cidoc.cli import app
from cidoc.config import Settings
from cidoc.eval.results import RUNS_DIRNAME, load_run
from cidoc.llm.base import RateLimitedError, ServerUnavailableError, UsageLimitError
from cidoc.llm.factory import create_provider
from cidoc.llm.gemini import quota_ids
from cidoc.llm.ratelimit import (
    DAILY_QUOTA_MESSAGE,
    PER_DAY,
    PER_MINUTE,
    RateLimiter,
    call_with_backoff,
    limit_window,
    retry_line,
)
from tests.fakes import VALID_DIAGNOSIS, ScriptedProvider, ok
from tests.test_annotator_runner import FakeProvider, context, task
from tests.test_eval import setup_jobs
from tests.test_llm import (
    RETRY_INFO,
    SCHEMA,
    FakeClient,
    FakeTime,
    provider,
    response,
    server_error,
)


@pytest.fixture(autouse=True)
def no_real_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Never read the developer's .env (it may set CIDOC_REQUEST_TIMEOUT) or real keys."""
    monkeypatch.chdir(tmp_path)
    for name in ("GEMINI_API_KEY", "CIDOC_MODEL", "CIDOC_RPM", "CIDOC_REQUEST_TIMEOUT"):
        monkeypatch.delenv(name, raising=False)


PER_MINUTE_ID = "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"
PER_DAY_ID = "GenerateRequestsPerDayPerProjectPerModel-FreeTier"


def quota_error(quota_id: str, delay: str | None = "7s") -> errors.ClientError:
    details: list[dict[str, Any]] = [
        {
            "@type": "type.googleapis.com/google.rpc.QuotaFailure",
            "violations": [{"quotaMetric": "generativelanguage/requests", "quotaId": quota_id}],
        }
    ]
    if delay:
        details.append({"@type": RETRY_INFO, "retryDelay": delay})
    body = {
        "error": {
            "code": 429,
            "message": "You exceeded your current quota.",
            "status": "RESOURCE_EXHAUSTED",
            "details": details,
        }
    }
    return errors.ClientError(429, body)


# --- classifying the limit -----------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "window"),
    [
        (PER_MINUTE_ID, PER_MINUTE),
        (PER_DAY_ID, PER_DAY),
        ("Quota exceeded: requests per day", PER_DAY),
        ("rate limit: 15 RPM", PER_MINUTE),
        ("daily limit hit", PER_DAY),
        (f"{PER_MINUTE_ID}, {PER_DAY_ID}", PER_DAY),  # the day limit decides
        ("Resource has been exhausted (e.g. check quota).", None),
    ],
)
def test_limit_window(text: str, window: str | None) -> None:
    assert limit_window(text) == window


def test_quota_ids_read_the_violations() -> None:
    assert quota_ids(quota_error(PER_DAY_ID).details) == [PER_DAY_ID]
    assert quota_ids({"error": {"details": []}}) == []


def test_retry_line_names_attempt_status_wait_and_window() -> None:
    limited = RateLimitedError(f"429 [quota: {PER_MINUTE_ID}]", status="429")
    unknown = RateLimitedError("429 exhausted", status="429")
    down = ServerUnavailableError("503 overloaded", status="503")

    assert retry_line(1, 5, limited, 7.0) == (
        "attempt 1/5 failed: 429, waiting 7s; limit looks per-minute"
    )
    assert retry_line(2, 5, unknown, 2.4).endswith("waiting 2s; limit window unknown")
    assert retry_line(3, 5, down, 4.0) == "attempt 3/5 failed: 503, waiting 4s"


def test_backoff_notifies_once_per_retry_not_on_success() -> None:
    fake = FakeTime()
    lines: list[str] = []
    outcomes: list[Exception | str] = [
        RateLimitedError("x RPM", retry_after=5, status="429"),
        ServerUnavailableError("y", status="timeout"),
        "done",
    ]

    def fn() -> str:
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    result, attempts = call_with_backoff(
        fn, RateLimiter(100, fake.clock, fake.sleep), fake.sleep, notify=lines.append
    )

    assert (result, attempts) == ("done", 3)
    assert lines == [
        "attempt 1/5 failed: 429, waiting 5s; limit looks per-minute",
        "attempt 2/5 failed: timeout, waiting 2s",
    ]


# --- Gemini --------------------------------------------------------------------------


def test_gemini_prints_a_line_per_retry(capsys: pytest.CaptureFixture[str]) -> None:
    client = FakeClient(quota_error(PER_MINUTE_ID), server_error(503), response())

    provider(client, FakeTime()).generate_structured("s", "u", SCHEMA)

    err = capsys.readouterr().err.splitlines()
    assert err == [
        "attempt 1/5 failed: 429, waiting 7s; limit looks per-minute",
        "attempt 2/5 failed: 503, waiting 2s",
    ]


def test_gemini_daily_quota_stops_without_retrying() -> None:
    fake = FakeTime()
    client = FakeClient(quota_error(PER_DAY_ID), response())

    with pytest.raises(UsageLimitError) as raised:
        provider(client, fake).generate_structured("s", "u", SCHEMA)

    assert str(raised.value).startswith(DAILY_QUOTA_MESSAGE)
    assert PER_DAY_ID in str(raised.value)
    assert len(client.models.calls) == 1
    assert fake.sleeps == []


def test_gemini_timeout_is_retried_with_a_timeout_line(
    capsys: pytest.CaptureFixture[str],
) -> None:
    client = FakeClient(httpx.ReadTimeout("read timed out"), response())

    result = provider(client, FakeTime()).generate_structured("s", "u", SCHEMA)

    assert result.usage.attempts == 2
    assert "attempt 1/5 failed: timeout, waiting 1s" in capsys.readouterr().err


def test_gemini_client_gets_the_request_timeout_in_ms(monkeypatch: pytest.MonkeyPatch) -> None:
    made: dict[str, Any] = {}
    monkeypatch.setattr("cidoc.llm.gemini.genai.Client", lambda **kwargs: made.update(kwargs))
    settings = Settings(
        github_token=SecretStr("test-github-token-value"),
        gemini_api_key=SecretStr("test-gemini-key-value"),
    )

    create_provider(settings)
    assert made["http_options"].timeout == 120_000  # CIDOC_REQUEST_TIMEOUT default

    create_provider(settings.model_copy(update={"cidoc_request_timeout": 30.0}))
    assert made["http_options"].timeout == 30_000


def test_claude_cli_gets_the_request_timeout() -> None:
    settings = Settings(github_token=SecretStr("t"), cidoc_request_timeout=45.0)

    made = create_provider(settings, "claude-cli:claude-opus-5-5")

    assert made._timeout_s == 45.0  # type: ignore[attr-defined]


# --- runs stop cleanly ---------------------------------------------------------------


def test_eval_stops_cleanly_at_the_daily_quota(data_dir: Path, provider: ScriptedProvider) -> None:
    setup_jobs(data_dir)
    provider.responses = [ok(VALID_DIAGNOSIS), UsageLimitError(DAILY_QUOTA_MESSAGE)]

    result = CliRunner().invoke(app, ["eval", "--model", "fake-model"], env={"COLUMNS": "300"})

    assert result.exit_code == 1
    assert DAILY_QUOTA_MESSAGE in result.output
    assert "Stopped after 1 of 3" in result.output
    [path] = (data_dir / RUNS_DIRNAME).glob("*.json")
    saved = load_run(path)
    assert [i.job_id for i in saved.items] == [1]
    assert not saved.info.complete


def test_annotation_stops_at_the_daily_quota(data_dir: Path) -> None:
    fake = FakeProvider([UsageLimitError(DAILY_QUOTA_MESSAGE)])

    with pytest.raises(UsageLimitError):
        run_annotation(context(data_dir, fake), [task(1), task(2)], repeats=1)

    assert fake.calls == 1  # job 2 is never asked
