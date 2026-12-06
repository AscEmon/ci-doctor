"""Any OpenAI-compatible chat completions endpoint (Ollama, vLLM, hosted services), via httpx.

Request and response shapes follow the OpenAI Chat Completions API:
POST {base_url}/chat/completions with {model, messages, temperature, response_format};
the answer is choices[0].message.content, with finish_reason and optional message.refusal;
usage is {prompt_tokens, completion_tokens}. Ollama serves the same API under
http://localhost:11434/v1.

Structured output: response_format {"type": "json_schema"} constrains the answer to the
schema where the endpoint supports it. An endpoint that rejects it gets JSON mode
({"type": "json_object"}) with the schema in the system prompt instead, for the rest of
this provider's life. JSON mode only promises JSON, so the answer is validated (against
`model_type` when given, else the schema's required keys) and asked for once more on
failure.

Truncation: after every call, the server's prompt_tokens is compared with our estimate
of the prompt sent; far fewer means the server cut the prompt to fit its context window
and answered anyway (PromptTruncatedError, which carries the call's usage).
"""

import ipaddress
import json
import time
from collections.abc import Callable
from typing import Any, Literal
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, SecretStr, ValidationError

from cidoc.analyze.preprocess import estimate_tokens
from cidoc.llm.base import (
    LLMError,
    RateLimitedError,
    ServerUnavailableError,
    StructuredResponse,
    TransientError,
    Usage,
)
from cidoc.llm.ratelimit import RateLimiter, call_with_backoff

StructuredMode = Literal["auto", "json_schema", "json_object"]
STRUCTURED_MODES: tuple[str, ...] = ("auto", "json_schema", "json_object")
LOCAL_TIMEOUT_S = 300.0
"""Default for localhost: a local model on a laptop can take minutes for a long prompt."""
HOSTED_TIMEOUT_S = 120.0
"""Default for other hosts: a hosted endpoint that is silent this long has a problem."""
ERROR_BODY_CHARS = 300
SCHEMA_NAME = "response"

_SERVER_CODES = frozenset({500, 502, 503, 504})
_UNSUPPORTED_HINTS = ("response_format", "json_schema")
_LOCAL_HOSTS = frozenset({"localhost"})

Message = dict[str, str]


def _is_local(host: str) -> bool:
    if host in _LOCAL_HOSTS:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def check_base_url(base_url: str, has_key: bool) -> str:
    """The base URL without a trailing slash; ValueError if unusable or unsafe.

    An API key is never sent over plain http to a host other than this machine.
    """
    parts = urlsplit(base_url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(f"CIDOC_OAI_BASE_URL must be an http(s) URL, got {base_url!r}")
    if has_key and parts.scheme == "http" and not _is_local(parts.hostname):
        raise ValueError(
            "refusing to send CIDOC_OAI_API_KEY over plain http to"
            f" {parts.hostname}; use https (plain http is allowed only for localhost)"
        )
    return base_url.rstrip("/")


def default_timeout(base_url: str) -> float:
    """Request timeout when none is configured: longer for this machine (localhost)."""
    host = urlsplit(base_url).hostname or ""
    return LOCAL_TIMEOUT_S if _is_local(host) else HOSTED_TIMEOUT_S


def _retry_after(response: httpx.Response) -> float | None:
    try:
        return float(response.headers.get("retry-after", ""))
    except ValueError:
        return None


def _body_snippet(response: httpx.Response) -> str:
    text = " ".join(response.text.split())
    return text[:ERROR_BODY_CHARS] + ("..." if len(text) > ERROR_BODY_CHARS else "")


TRUNCATION_RATIO = 0.8
"""A prompt counted at under this share of our estimate was cut by the server."""


class PromptTruncatedError(LLMError):
    """The server answered, but counted far fewer prompt tokens than were sent: it cut the
    prompt to fit its context window. The answer was made without the full input."""

    REASON = "prompt truncated by server context window"

    def __init__(self, counted: int, expected: int, usage: Usage) -> None:
        super().__init__(
            f"{self.REASON}: the server counted {counted} prompt tokens, ~{expected} were sent"
        )
        self.counted = counted
        self.expected = expected
        self.usage = usage
        """What the call cost: it was billed even though its answer is unusable."""


class _UnsupportedFormatError(LLMError):
    """The endpoint rejected response_format json_schema."""


def _add(a: Usage, b: Usage) -> Usage:
    return Usage(
        input_tokens=a.input_tokens + b.input_tokens,
        output_tokens=a.output_tokens + b.output_tokens,
        latency_s=a.latency_s + b.latency_s,
        attempts=a.attempts + b.attempts,
    )


def check_required(text: str, schema: dict[str, Any]) -> None:
    """ValueError unless `text` is a JSON object with every key the schema requires."""
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"expected a JSON object, got {type(data).__name__}")
    missing = [key for key in schema.get("required", []) if key not in data]
    if missing:
        raise ValueError(f"missing required keys: {', '.join(missing)}")


class OpenAICompatibleProvider:
    def __init__(
        self,
        model: str,
        base_url: str,
        rpm: int,
        api_key: SecretStr | None = None,
        structured: StructuredMode = "auto",
        timeout_s: float | None = None,
        client: httpx.Client | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        truncation_ratio: float | None = TRUNCATION_RATIO,
    ) -> None:
        if not model:
            raise ValueError("an OpenAI-compatible provider needs a model name")
        key = api_key.get_secret_value() if api_key is not None else ""
        self._url = check_base_url(base_url, bool(key)) + "/chat/completions"
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        self._timeout_s = timeout_s if timeout_s is not None else default_timeout(base_url)
        self._client = client or httpx.Client(timeout=self._timeout_s)
        self._headers = headers
        self._model = model
        self._json_schema = structured != "json_object"
        self._fallback = structured == "auto"
        self._clock = clock
        self._sleep = sleep
        self._limiter = RateLimiter(rpm, clock=clock, sleep=sleep)
        self._truncation_ratio = truncation_ratio

    @property
    def model(self) -> str:
        return self._model

    @property
    def timeout_s(self) -> float:
        """Seconds to wait for one response (configured, or by host: default_timeout)."""
        return self._timeout_s

    @property
    def uses_json_schema(self) -> bool:
        """False once the endpoint has rejected json_schema (or when configured off)."""
        return self._json_schema

    def generate_structured(
        self,
        system: str,
        user: str,
        schema: dict[str, Any],
        model_type: type[BaseModel] | None = None,
    ) -> StructuredResponse:
        """One structured call. `model_type` validates a JSON-mode answer (one retry)."""
        if self._json_schema:
            try:
                return self._call(self._messages(system, user), self._schema_format(schema))
            except _UnsupportedFormatError:
                if not self._fallback:
                    raise
                self._json_schema = False
        return self._json_mode(system, user, schema, model_type)

    def _json_mode(
        self, system: str, user: str, schema: dict[str, Any], model_type: type[BaseModel] | None
    ) -> StructuredResponse:
        system = (
            f"{system}\n\nReply with only a JSON object that matches this JSON schema:\n"
            f"{json.dumps(schema)}"
        )
        messages = self._messages(system, user)
        first = self._call(messages, {"type": "json_object"})
        problem = self._invalid(first, schema, model_type)
        if problem is None or not first.complete:
            return first
        messages += [
            {"role": "assistant", "content": first.text},
            {
                "role": "user",
                "content": f"That reply was not valid: {problem}. Reply again with only the"
                " corrected JSON object.",
            },
        ]
        second = self._call(messages, {"type": "json_object"})
        return StructuredResponse(
            text=second.text,
            complete=second.complete,
            finish_reason=second.finish_reason,
            block_reason=second.block_reason,
            usage=_add(first.usage, second.usage),
        )

    @staticmethod
    def _invalid(
        response: StructuredResponse, schema: dict[str, Any], model_type: type[BaseModel] | None
    ) -> str | None:
        try:
            if model_type is not None:
                model_type.model_validate_json(response.text)
            else:
                check_required(response.text, schema)
        except ValidationError as exc:
            return "; ".join(
                f"{'.'.join(map(str, e['loc'])) or '(root)'}: {e['msg']}" for e in exc.errors()
            )
        except ValueError as exc:  # includes json.JSONDecodeError
            return str(exc)
        return None

    @staticmethod
    def _messages(system: str, user: str) -> list[Message]:
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    @staticmethod
    def _schema_format(schema: dict[str, Any]) -> dict[str, Any]:
        return {"type": "json_schema", "json_schema": {"name": SCHEMA_NAME, "schema": schema}}

    def _call(self, messages: list[Message], response_format: dict[str, Any]) -> StructuredResponse:
        body = {
            "model": self._model,
            "messages": messages,
            "temperature": 0,
            "response_format": response_format,
        }

        def request() -> tuple[dict[str, Any], float]:
            start = self._clock()
            try:
                response = self._client.post(self._url, json=body, headers=self._headers)
            except httpx.TimeoutException as exc:
                raise TransientError(f"timed out calling {self._url}", status="timeout") from exc
            except httpx.TransportError as exc:
                raise LLMError(f"could not connect to {self._url}: {exc}") from exc
            latency = self._clock() - start
            status = response.status_code
            if status == 200:
                try:
                    data = response.json()
                except ValueError as exc:
                    raise LLMError(f"{self._url} returned non-JSON: {exc}") from exc
                if not isinstance(data, dict):
                    raise LLMError(f"{self._url} returned {type(data).__name__}, not an object")
                return data, latency
            message = f"OpenAI-compatible API error {status}: {_body_snippet(response)}"
            if status == 429:
                raise RateLimitedError(message, _retry_after(response), str(status))
            if status in _SERVER_CODES:
                raise ServerUnavailableError(message, _retry_after(response), str(status))
            if (
                status in (400, 422)
                and response_format.get("type") == "json_schema"
                and any(hint in response.text for hint in _UNSUPPORTED_HINTS)
            ):
                raise _UnsupportedFormatError(message)
            raise LLMError(message)

        (data, latency), attempts = call_with_backoff(request, self._limiter, self._sleep)
        response = to_structured(data, latency, attempts)
        self._check_truncation(messages, response.usage)
        return response

    def _check_truncation(self, messages: list[Message], usage: Usage) -> None:
        """PromptTruncatedError if the server counted far fewer prompt tokens than were sent.

        Some servers (Ollama with a small context window) silently drop the start of a
        long prompt and still answer. A server that reports no prompt tokens is not checked.
        """
        if self._truncation_ratio is None or usage.input_tokens <= 0:
            return
        expected = sum(estimate_tokens(m["content"]) for m in messages)
        if usage.input_tokens < self._truncation_ratio * expected:
            raise PromptTruncatedError(usage.input_tokens, expected, usage)


def to_structured(data: dict[str, Any], latency_s: float, attempts: int) -> StructuredResponse:
    choices = data.get("choices") or []
    choice = choices[0] if choices and isinstance(choices[0], dict) else {}
    message = choice.get("message") or {}
    finish = choice.get("finish_reason")
    refusal = message.get("refusal")
    block = "refusal" if refusal else None
    usage = data.get("usage") or {}
    return StructuredResponse(
        text=message.get("content") or "",
        complete=finish == "stop" and block is None,
        finish_reason=finish,
        block_reason=block,
        usage=Usage(
            input_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
            latency_s=latency_s,
            attempts=attempts,
        ),
    )
