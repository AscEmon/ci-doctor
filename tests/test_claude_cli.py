"""The claude-cli provider, against a fake `claude` executable that records every call."""

import json
import os
import stat
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from cidoc.analyze.analyzer import analyze_log
from cidoc.analyze.cache import ResponseCache, analyze_cached
from cidoc.analyze.preprocess import PreprocessedLog, preprocess
from cidoc.analyze.prompt import load_prompt
from cidoc.cli import app
from cidoc.config import get_settings
from cidoc.eval.results import RUNS_DIRNAME, load_run
from cidoc.llm.base import LLMError, UsageLimitError
from cidoc.llm.claude_cli import (
    SYSTEM_PROMPT_METHOD,
    USAGE_LIMIT_MESSAGE,
    ClaudeCliProvider,
    cli_model,
)
from cidoc.llm.factory import create_provider, create_tool_provider
from tests.fakes import VALID_DIAGNOSIS
from tests.test_eval import setup_jobs

REPO = Path(__file__).resolve().parents[1]
PROMPT = load_prompt()
TS = "2026-10-01T12:34:56.1234567Z "

FAKE_CLAUDE = r'''#!{python}
"""Fake claude CLI: records the call, answers from the FAKE_CLAUDE_ANSWERS queue."""
import json, os, sys
log = os.environ["FAKE_CLAUDE_LOG"]
if sys.argv[1:] == ["--version"]:
    print("9.9.9 (Claude Code)")
    sys.exit(0)
stdin = sys.stdin.read()
cwd = os.getcwd()
record = {{
    "argv": sys.argv[1:],
    "cwd": cwd,
    "cwd_entries": os.listdir(cwd),
    "stdin": stdin,
    "env": sorted(os.environ),
}}
with open(log, "a") as fh:
    fh.write(json.dumps(record) + "\n")
queue = os.environ["FAKE_CLAUDE_ANSWERS"]
with open(queue) as fh:
    answers = json.load(fh)
answer = answers.pop(0) if len(answers) > 1 else answers[0]
with open(queue, "w") as fh:
    json.dump(answers, fh)
model = sys.argv[sys.argv.index("--model") + 1]
kind = answer["kind"]
base = {{"type": "result", "session_id": "s", "usage": {{"input_tokens": 3,
        "cache_creation_input_tokens": 100, "cache_read_input_tokens": 0, "output_tokens": 40}},
        "modelUsage": {{answer.get("served", model): {{}}}}}}
if kind == "ok":
    print(json.dumps({{**base, "subtype": "success", "is_error": False, "num_turns": 1,
                      "stop_reason": "end_turn", "result": answer["text"],
                      **answer.get("extra", {{}})}}))
else:
    print(json.dumps({{**base, "subtype": "error", "is_error": True,
                      "api_error_status": answer.get("status"), "result": answer["text"]}}))
    sys.exit(1)
'''


def ok(payload: Any = VALID_DIAGNOSIS) -> dict[str, Any]:
    return {"kind": "ok", "text": payload if isinstance(payload, str) else json.dumps(payload)}


@pytest.fixture
def fake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    binary = bin_dir / "claude"
    binary.write_text(FAKE_CLAUDE.format(python=sys.executable), encoding="utf-8")
    binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
    log = tmp_path / "calls.jsonl"
    queue = tmp_path / "answers.json"
    queue.write_text(json.dumps([ok()]), encoding="utf-8")
    monkeypatch.setenv("FAKE_CLAUDE_LOG", str(log))
    monkeypatch.setenv("FAKE_CLAUDE_ANSWERS", str(queue))
    monkeypatch.setenv("GITHUB_TOKEN", "test-github-token-value")
    monkeypatch.setenv("CIDOC_SOMETHING", "x")
    return {"binary": binary, "log": log, "queue": queue}


def answers(fake: dict[str, Path], *queued: dict[str, Any]) -> None:
    fake["queue"].write_text(json.dumps(list(queued)), encoding="utf-8")


def calls(fake: dict[str, Path]) -> list[dict[str, Any]]:
    if not fake["log"].exists():
        return []
    return [json.loads(line) for line in fake["log"].read_text(encoding="utf-8").splitlines()]


def provider(fake: dict[str, Path], **kwargs: Any) -> ClaudeCliProvider:
    return ClaudeCliProvider(
        "claude-opus-5-5",
        rpm=1000,
        binary=str(fake["binary"]),
        forbidden_dir=REPO,
        sleep=lambda s: None,
        **kwargs,
    )


def log() -> PreprocessedLog:
    """Long enough for VALID_DIAGNOSIS's evidence line 5."""
    lines = (
        "##[group]Run flutter build apk",
        "##[endgroup]",
        "Compiling",
        "Compiling",
        "lib/main.dart:3:5: Error: Undefined name 'foo'.",
        "##[error]exit 1",
    )
    return preprocess("".join(f"{TS}{line}\n" for line in lines))


# --- isolation ---------------------------------------------------------------------


def test_each_call_runs_in_a_fresh_empty_temp_dir_outside_the_repo(fake: dict[str, Path]) -> None:
    p = provider(fake)
    answers(fake, ok(), ok())

    p.generate_structured("SYSTEM", "log one", {"type": "object"})
    p.generate_structured("SYSTEM", "log two", {"type": "object"})

    first, second = calls(fake)
    for call in (first, second):
        cwd = Path(call["cwd"]).resolve()
        assert call["cwd_entries"] == []
        assert not cwd.is_relative_to(REPO)
        assert cwd.is_relative_to(Path(tempfile.gettempdir()).resolve())
        assert not cwd.exists()  # deleted after the call
    assert first["cwd"] != second["cwd"]  # one fresh session per item


def test_no_tools_no_mcp_no_memory_and_the_system_prompt_is_replaced(
    fake: dict[str, Path],
) -> None:
    provider(fake).generate_structured("FROZEN PROMPT", "the log", {"type": "object"})

    [call] = calls(fake)
    argv = call["argv"]
    assert argv[argv.index("--tools") + 1] == ""
    assert argv[argv.index("--system-prompt") + 1] == "FROZEN PROMPT"
    assert argv[argv.index("--mcp-config") + 1] == '{"mcpServers":{}}'
    assert argv[argv.index("--model") + 1] == "claude-opus-5-5"
    assert argv[argv.index("--permission-prompts") + 1] == "none"
    for flag in ("--print", "--strict-mcp-config", "--safe-mode", "--no-session-persistence"):
        assert flag in argv
    enabling = (
        "--allowedTools",
        "--allowed-tools",
        "--add-dir",
        "--dangerously-skip-permissions",
        "--allow-dangerously-skip-permissions",
        "--continue",
        "-c",
        "--resume",
        "-r",
        "--append-system-prompt",
        "--json-schema",
        "--agents",
        "--plugin-dir",
        "--chrome",
    )
    assert not set(argv) & set(enabling)
    assert "the log" not in argv  # the log goes on stdin
    assert call["stdin"].startswith("the log")
    assert "exactly one JSON object" in call["stdin"]


def test_child_gets_no_cidoc_settings_or_secrets(fake: dict[str, Path]) -> None:
    provider(fake).generate_structured("S", "u", {"type": "object"})

    env = calls(fake)[0]["env"]
    assert "GITHUB_TOKEN" not in env
    assert not [k for k in env if k.startswith("CIDOC_")]


def test_refuses_a_temp_dir_inside_the_repo(
    fake: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inside = tmp_path / "repo" / "tmp"
    inside.mkdir(parents=True)
    monkeypatch.setattr(tempfile, "tempdir", str(inside))
    p = ClaudeCliProvider(
        "claude-opus-5-5", rpm=1000, binary=str(fake["binary"]), forbidden_dir=tmp_path / "repo"
    )

    with pytest.raises(LLMError, match="inside"):
        p.generate_structured("S", "u", {"type": "object"})
    assert calls(fake) == []


# --- answers and errors ------------------------------------------------------------


def test_invalid_json_is_retried_once_then_validated(fake: dict[str, Path]) -> None:
    answers(fake, ok("not json"), ok())

    result = analyze_log(provider(fake), log(), PROMPT)

    assert result.ok
    assert len(calls(fake)) == 2
    assert result.calls[0].input_tokens == 103  # input + cache creation + cache read


def test_a_fenced_answer_is_accepted(fake: dict[str, Path]) -> None:
    answers(fake, ok("```json\n" + json.dumps(VALID_DIAGNOSIS) + "\n```"))

    assert analyze_log(provider(fake), log(), PROMPT).ok


def test_usage_limit_stops_without_retrying(fake: dict[str, Path]) -> None:
    answers(fake, {"kind": "error", "status": 429, "text": "Claude AI usage limit reached|1765"})

    with pytest.raises(UsageLimitError, match=USAGE_LIMIT_MESSAGE):
        provider(fake).generate_structured("S", "u", {"type": "object"})
    assert len(calls(fake)) == 1


def test_a_plain_429_or_5xx_is_retried(fake: dict[str, Path]) -> None:
    answers(
        fake,
        {"kind": "error", "status": 429, "text": "rate_limit_error"},
        {"kind": "error", "status": 529, "text": "overloaded"},
        ok(),
    )

    response = provider(fake).generate_structured("S", "u", {"type": "object"})

    assert response.usage.attempts == 3
    assert len(calls(fake)) == 3


def test_an_answer_from_another_model_is_refused(fake: dict[str, Path]) -> None:
    answers(fake, {**ok(), "served": "claude-haiku-5-5"})

    with pytest.raises(LLMError, match="billed to claude-haiku-5-5"):
        provider(fake).generate_structured("S", "u", {"type": "object"})


def test_the_advisor_tool_is_disabled_for_every_call(fake: dict[str, Path]) -> None:
    provider(fake).generate_structured("S", "u", {"type": "object"})

    assert "CLAUDE_CODE_DISABLE_ADVISOR_TOOL" in calls(fake)[0]["env"]


@pytest.mark.parametrize(
    ("extra", "reason"),
    [
        # an advisor consulted: tokens billed to a second model
        ({"modelUsage": {"claude-opus-5-5": {}, "claude-sonnet-5-5": {}}}, "usage billed to"),
        ({"num_turns": 2}, "2 turns"),
        (
            {
                "usage": {
                    "input_tokens": 3,
                    "output_tokens": 4,
                    "server_tool_use": {"advisor_requests": 1},
                }
            },
            "server tool use",
        ),
    ],
)
def test_any_tool_activity_refuses_the_answer(
    fake: dict[str, Path], extra: dict[str, Any], reason: str
) -> None:
    answers(fake, {**ok(), "extra": extra})

    with pytest.raises(LLMError, match=f"tool activity: {reason}"):
        provider(fake).generate_structured("S", "u", {"type": "object"})


def test_a_refused_answer_is_not_cached(fake: dict[str, Path], tmp_path: Path) -> None:
    cache = ResponseCache.in_data_dir(tmp_path / "data")
    answers(fake, {**ok(), "extra": {"num_turns": 3}})

    with pytest.raises(LLMError):
        analyze_cached(provider(fake), log(), PROMPT, cache)

    assert not list(cache.directory.glob("*.json"))


def test_run_files_say_the_cli_adds_its_own_preamble() -> None:
    assert "preamble" in SYSTEM_PROMPT_METHOD


def test_missing_binary_is_an_llm_error(tmp_path: Path) -> None:
    p = ClaudeCliProvider("m", rpm=10, binary=str(tmp_path / "nope"), forbidden_dir=REPO)

    with pytest.raises(LLMError, match="not found"):
        p.generate_structured("S", "u", {"type": "object"})


def test_version_and_prompt_method_are_reported(fake: dict[str, Path]) -> None:
    p = provider(fake)

    assert (p.cli_version, p.system_prompt_method) == ("9.9.9 (Claude Code)", SYSTEM_PROMPT_METHOD)


# --- cache and selection -----------------------------------------------------------


def test_cache_key_covers_provider_and_model(fake: dict[str, Path], tmp_path: Path) -> None:
    cache = ResponseCache.in_data_dir(tmp_path / "data")
    opus, sonnet = (
        provider(fake),
        ClaudeCliProvider(
            "claude-sonnet-5-5", rpm=1000, binary=str(fake["binary"]), forbidden_dir=REPO
        ),
    )
    answers(fake, ok(), ok())

    analyze_cached(opus, log(), PROMPT, cache)
    analyze_cached(sonnet, log(), PROMPT, cache)
    again = analyze_cached(opus, log(), PROMPT, cache)

    assert again.cached
    assert len(calls(fake)) == 2
    models = sorted(json.loads(p.read_text())["model"] for p in cache.directory.glob("*.json"))
    assert models == ["claude-cli:claude-opus-5-5", "claude-cli:claude-sonnet-5-5"]


def test_factory_routes_the_prefix(data_dir: Path) -> None:
    settings = get_settings()

    made = create_provider(settings, "claude-cli:claude-sonnet-5-5")

    assert isinstance(made, ClaudeCliProvider)
    assert made.model == "claude-cli:claude-sonnet-5-5"
    with pytest.raises(ValueError):
        cli_model("claude-cli:")
    with pytest.raises(ValueError, match="Gemini"):
        create_tool_provider(settings, "claude-cli:claude-opus-5-5")


# --- cidoc eval ---------------------------------------------------------------------


def run_eval(*args: str) -> Any:
    return CliRunner().invoke(app, ["eval", *args], env={"COLUMNS": "200"})


def test_eval_records_model_cli_version_and_prompt_method(
    data_dir: Path, fake: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CIDOC_CLAUDE_BIN", str(fake["binary"]))
    setup_jobs(data_dir)
    answers(fake, ok())

    result = run_eval("--model", "claude-cli:claude-opus-5-5")

    assert result.exit_code == 0, result.output
    [path] = (data_dir / RUNS_DIRNAME).glob("*.json")
    info = load_run(path).info
    assert info.model == "claude-cli:claude-opus-5-5"
    assert (info.cli_version, info.system_prompt_method) == (
        "9.9.9 (Claude Code)",
        SYSTEM_PROMPT_METHOD,
    )
    for call in calls(fake):
        assert not Path(call["cwd"]).resolve().is_relative_to(REPO)
        assert not Path(call["cwd"]).resolve().is_relative_to(data_dir.resolve())


def test_eval_stops_cleanly_at_the_usage_limit(
    data_dir: Path, fake: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CIDOC_CLAUDE_BIN", str(fake["binary"]))
    setup_jobs(data_dir)
    answers(fake, ok(), {"kind": "error", "status": 429, "text": "You've hit your limit"})

    result = run_eval("--model", "claude-cli:claude-opus-5-5")

    assert result.exit_code == 1
    assert USAGE_LIMIT_MESSAGE in result.output
    assert "Stopped after 1 of 3" in result.output
    [path] = (data_dir / RUNS_DIRNAME).glob("*.json")
    assert [i.job_id for i in load_run(path).items] == [1]


def test_eval_refuses_agent_with_claude_cli(data_dir: Path) -> None:
    result = run_eval("--model", "claude-cli:claude-opus-5-5", "--agent")

    assert result.exit_code == 2
    assert "needs a Gemini model" in result.output


def test_no_cidoc_env_reaches_the_cli_even_in_eval(
    data_dir: Path, fake: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CIDOC_CLAUDE_BIN", str(fake["binary"]))
    setup_jobs(data_dir)

    run_eval("--model", "claude-cli:claude-opus-5-5")

    assert all("DATA_DIR" not in c["env"] for c in calls(fake))
    assert os.environ["DATA_DIR"]  # still set for cidoc itself
