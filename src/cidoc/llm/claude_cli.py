"""The local Claude Code CLI as an LLM provider, in headless (print) mode.

Selected with `--model claude-cli:<model>` (e.g. claude-cli:claude-opus-5-5); the part
after the prefix goes to `claude --model`. The prefixed name is what the response cache
and run files record, so the cache key covers (prompt version, log hash, provider, model)
and never collides with a Gemini entry, whose keys are unchanged.

Isolation, because this is an evaluation (flags as listed by `claude --help`, 2.1.x):
- every call runs with cwd set to a fresh, empty temporary directory outside the repo,
  deleted afterwards: the CLI never sees the repo, data/, labels or a project CLAUDE.md;
- --safe-mode: no CLAUDE.md (user-level included), skills, plugins, hooks, MCP servers,
  custom agents or auto-memory; --strict-mcp-config with an empty --mcp-config: no MCP;
- --tools "": no built-in tools (no file reads, no shell, no web);
  --permission-prompts none: anything that would still prompt is denied;
- --system-prompt replaces Claude Code's system prompt with the analyzer prompt
  (SYSTEM_PROMPT_METHOD records this);
- --no-session-persistence and no --continue/--resume: one fresh session per call;
- the log goes in on stdin, never in argv; the child gets no cidoc secrets in its env;
- CLAUDE_CODE_DISABLE_ADVISOR_TOOL=1: without it the CLI attaches a server-side advisor
  tool (claude-opus-5-5) that --tools "" does not remove. The variable is not in
  `claude --help`; it was found in the 2.1.337 binary and checked in its debug log. As a
  backstop, an answer is refused when the result shows any tool activity: more than one
  turn, server tool use, or usage billed to a model other than the requested one.

Not ours: the CLI still adds a fixed preamble of its own (~900 input tokens on 2.1.337,
the same for every call, cwd and model); SYSTEM_PROMPT_METHOD says so in run files.

--json-schema is not used: the CLI implements it with an internal tool call. The JSON is
asked for in the message and validated by the analyzer (pydantic, one retry).
"""

import json
import os
import re
import subprocess
import tempfile
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from cidoc.llm.base import (
    LLMError,
    RateLimitedError,
    ServerUnavailableError,
    StructuredResponse,
    Usage,
    UsageLimitError,
)
from cidoc.llm.ratelimit import RateLimiter, call_with_backoff

PROVIDER = "claude-cli"
MODEL_PREFIX = f"{PROVIDER}:"
SYSTEM_PROMPT_METHOD = "system-prompt-flag; the CLI adds a fixed preamble of its own"
"""How the analyzer prompt reaches the model: `claude --system-prompt` replaces Claude
Code's system prompt (not appended, not sent in the user message), but the CLI still
sends a fixed preamble of its own that cannot be removed or inspected from here."""
ISOLATION_ENV = {"CLAUDE_CODE_DISABLE_ADVISOR_TOOL": "1"}
"""Set on every call: no server-side advisor tool."""
DEFAULT_TIMEOUT_S = 300.0
EMPTY_MCP_CONFIG = '{"mcpServers":{}}'
USAGE_LIMIT_MESSAGE = "usage limit reached; rerun later, finished items are cached"
JSON_INSTRUCTION = (
    "\n\nAnswer with exactly one JSON object that matches this JSON schema, and nothing"
    " else: no prose, no code fences.\n"
)
SECRET_ENV_PREFIXES = ("CIDOC_",)
SECRET_ENV_NAMES = frozenset({"GITHUB_TOKEN", "GEMINI_API_KEY", "DATA_DIR"})
_USAGE_LIMIT = re.compile(r"usage limit|limit reached|hit your limit|out of usage|quota", re.I)
_FENCE = re.compile(r"\A```(?:json)?\s*\n(.*)\n```\s*\Z", re.S)

Runner = Callable[..., "subprocess.CompletedProcess[str]"]


def is_claude_cli_model(name: str) -> bool:
    return name.startswith(MODEL_PREFIX)


def cli_model(name: str) -> str:
    """claude-cli:claude-opus-5-5 -> claude-opus-5-5; ValueError if nothing follows."""
    model = name.removeprefix(MODEL_PREFIX)
    if not model or model == name:
        raise ValueError(f"expected {MODEL_PREFIX}<model>, e.g. {MODEL_PREFIX}claude-opus-5-5")
    return model


def cli_command(binary: str, model: str, system: str) -> list[str]:
    """The argv of one isolated headless call (the user message goes on stdin)."""
    return [
        binary,
        "--print",
        "--model",
        model,
        "--output-format",
        "json",
        "--system-prompt",
        system,
        "--tools",
        "",
        "--strict-mcp-config",
        "--mcp-config",
        EMPTY_MCP_CONFIG,
        "--safe-mode",
        "--disable-slash-commands",
        "--permission-prompts",
        "none",
        "--no-session-persistence",
    ]


def child_env(env: Mapping[str, str]) -> dict[str, str]:
    """The parent environment without cidoc's own settings and secrets, plus ISOLATION_ENV."""
    kept = {
        k: v
        for k, v in env.items()
        if k not in SECRET_ENV_NAMES and not k.startswith(SECRET_ENV_PREFIXES)
    }
    return {**kept, **ISOLATION_ENV}


def tool_activity(data: Mapping[str, Any], model: str) -> str | None:
    """Why a result shows tool use (none is allowed), or None.

    Signals in the CLI's JSON result: more than one turn; server tool use counted in
    usage; tokens billed to a model other than `model` (an advisor or subagent).
    """
    turns = data.get("num_turns")
    if isinstance(turns, int) and turns != 1:
        return f"{turns} turns (expected 1: no tools)"
    usage = data.get("usage") or {}
    server = usage.get("server_tool_use") if isinstance(usage, dict) else None
    if isinstance(server, dict) and any(v for v in server.values() if isinstance(v, int)):
        return f"server tool use {server}"
    served = data.get("modelUsage")
    if isinstance(served, dict) and served:
        others = sorted(name for name in served if name != model)
        if others:
            return f"usage billed to {', '.join(others)}, not only {model}"
    return None


def fresh_workdir(forbidden: Path) -> tempfile.TemporaryDirectory[str]:
    """A new empty temp dir; LLMError if it would be inside `forbidden` (the repo)."""
    workdir = tempfile.TemporaryDirectory(prefix="cidoc-claude-")
    path = Path(workdir.name).resolve()
    if path == forbidden or path.is_relative_to(forbidden):
        workdir.cleanup()
        raise LLMError(f"temporary directory {path} is inside {forbidden}; set TMPDIR elsewhere")
    return workdir


def strip_fence(text: str) -> str:
    match = _FENCE.match(text.strip())
    return match.group(1) if match else text


def classify_error(data: Mapping[str, Any] | None, stderr: str) -> LLMError:
    """The LLMError for a failed call: usage limit (stop), 429/5xx (retry), or other."""
    detail = ""
    status: int | None = None
    if data is not None:
        detail = str(data.get("result") or data.get("subtype") or "")
        raw = data.get("api_error_status")
        status = raw if isinstance(raw, int) else None
    text = f"{detail} {stderr}".strip()
    message = f"claude CLI error{f' {status}' if status else ''}: {text[:300] or 'no output'}"
    if _USAGE_LIMIT.search(text):
        return UsageLimitError(USAGE_LIMIT_MESSAGE)
    if status == 429:
        return RateLimitedError(message, status="429")
    if status is not None and status >= 500:
        return ServerUnavailableError(message, status=str(status))
    return LLMError(message)


def to_usage(data: Mapping[str, Any], latency_s: float, attempts: int) -> Usage:
    usage = data.get("usage") or {}
    prompt = sum(
        int(usage.get(k) or 0)
        for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
    )
    return Usage(
        input_tokens=prompt,
        output_tokens=int(usage.get("output_tokens") or 0),
        latency_s=latency_s,
        attempts=attempts,
    )


class ClaudeCliProvider:
    def __init__(
        self,
        model: str,
        rpm: int,
        binary: str = "claude",
        timeout_s: float = DEFAULT_TIMEOUT_S,
        runner: Runner = subprocess.run,
        forbidden_dir: Path | None = None,
        env: Mapping[str, str] | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._model = model
        self._binary = binary
        self._timeout_s = timeout_s
        self._runner = runner
        self._forbidden = (forbidden_dir or Path.cwd()).resolve()
        self._env = child_env(os.environ if env is None else env)
        self._clock = clock
        self._sleep = sleep
        self._limiter = RateLimiter(rpm, clock=clock, sleep=sleep)
        self._version: str | None = None

    @property
    def model(self) -> str:
        """The recorded name: claude-cli:<model>."""
        return f"{MODEL_PREFIX}{self._model}"

    @property
    def system_prompt_method(self) -> str:
        return SYSTEM_PROMPT_METHOD

    @property
    def cli_version(self) -> str:
        """`claude --version`, asked once (also from an empty temp dir)."""
        if self._version is None:
            with fresh_workdir(self._forbidden) as cwd:
                proc = self._run([self._binary, "--version"], "", cwd)
            if proc.returncode != 0:
                raise LLMError(f"claude --version failed: {proc.stderr.strip()[:300]}")
            self._version = proc.stdout.strip()
        return self._version

    def _run(self, argv: list[str], stdin: str, cwd: str) -> "subprocess.CompletedProcess[str]":
        try:
            return self._runner(
                argv,
                input=stdin,
                cwd=cwd,
                env=self._env,
                capture_output=True,
                text=True,
                timeout=self._timeout_s,
                check=False,
            )
        except FileNotFoundError:
            raise LLMError(f"claude CLI not found: {self._binary}") from None
        except subprocess.TimeoutExpired:
            raise ServerUnavailableError(
                f"claude CLI gave no answer within {self._timeout_s:.0f}s", status="timeout"
            ) from None

    def generate_structured(
        self, system: str, user: str, schema: dict[str, Any]
    ) -> StructuredResponse:
        argv = cli_command(self._binary, self._model, system)
        message = user + JSON_INSTRUCTION + json.dumps(schema)

        def request() -> tuple[dict[str, Any], float]:
            start = self._clock()
            with fresh_workdir(self._forbidden) as cwd:
                proc = self._run(argv, message, cwd)
            latency = self._clock() - start
            try:
                data = json.loads(proc.stdout)
            except json.JSONDecodeError:
                data = None
            if not isinstance(data, dict) or data.get("type") != "result":
                raise classify_error(None, proc.stderr or proc.stdout)
            if data.get("is_error") or proc.returncode != 0:
                raise classify_error(data, proc.stderr)
            activity = tool_activity(data, self._model)
            if activity is not None:
                raise LLMError(f"claude CLI answer refused, tool activity: {activity}")
            return data, latency

        (data, latency), attempts = call_with_backoff(request, self._limiter, self._sleep)
        stop = data.get("stop_reason")
        return StructuredResponse(
            text=strip_fence(str(data.get("result") or "")),
            complete=data.get("subtype") == "success" and stop in (None, "end_turn"),
            finish_reason=str(stop) if stop is not None else None,
            block_reason="refusal" if stop == "refusal" else None,
            usage=to_usage(data, latency, attempts),
        )
