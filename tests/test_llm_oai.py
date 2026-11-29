"""OpenAI-compatible provider against a fake HTTP server on 127.0.0.1. No network."""

import json
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import BaseModel, SecretStr

from cidoc.annotator.schema import ANNOTATION_SCHEMA, LenientAnnotation
from cidoc.config import MissingOAIBaseUrlError, Settings
from cidoc.llm.base import LLMError, RateLimitedError, ServerUnavailableError
from cidoc.llm.factory import create_provider
from cidoc.llm.openai_compat import (
    OpenAICompatibleProvider,
    PromptTruncatedError,
    StructuredMode,
    check_base_url,
    default_timeout,
)
from cidoc.llm.pricing import Price
from cidoc.llm.ratelimit import MAX_ATTEMPTS

FAKE_KEY = "test-oai-key-value"  # fake, tests only
SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"category": {"type": "string"}, "confidence": {"type": "integer"}},
    "required": ["category", "confidence"],
}


class Answer(BaseModel):
    category: str
    confidence: int


@pytest.fixture(autouse=True)
def no_real_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Never read the developer's .env or real keys from the environment."""
    monkeypatch.chdir(tmp_path)
    for name in ("CIDOC_OAI_BASE_URL", "CIDOC_OAI_API_KEY", "CIDOC_OAI_STRUCTURED"):
        monkeypatch.delenv(name, raising=False)


@dataclass
class Reply:
    status: int = 200
    body: Any = None
    headers: dict[str, str] = field(default_factory=dict)


@dataclass
class Received:
    path: str
    headers: dict[str, str]
    body: dict[str, Any]


class FakeServer:
    """Answers each POST with the next scripted Reply and records the request."""

    def __init__(self) -> None:
        self.replies: list[Reply] = []
        self.received: list[Received] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("content-length", 0))
                outer.received.append(
                    Received(
                        self.path,
                        {k.lower(): v for k, v in self.headers.items()},
                        json.loads(self.rfile.read(length)),
                    )
                )
                reply = outer.replies.pop(0)
                payload = (
                    reply.body if isinstance(reply.body, str) else json.dumps(reply.body)
                ).encode()
                self.send_response(reply.status)
                self.send_header("content-type", "application/json")
                for name, value in reply.headers.items():
                    self.send_header(name, value)
                self.send_header("content-length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args: object) -> None:
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        self.thread = threading.Thread(
            target=self.httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        self.thread.start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def server() -> Iterator[FakeServer]:
    fake = FakeServer()
    yield fake
    fake.close()


class FakeTime:
    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def completion(
    content: str = '{"category": "other", "confidence": 2}',
    finish: str = "stop",
    prompt_tokens: int = 120,
    completion_tokens: int = 15,
    refusal: str | None = None,
) -> Reply:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if refusal is not None:
        message["refusal"] = refusal
    return Reply(
        body={
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
        }
    )


def provider(
    server: FakeServer,
    time: FakeTime | None = None,
    api_key: str | None = None,
    structured: StructuredMode = "auto",
) -> OpenAICompatibleProvider:
    time = time or FakeTime()
    return OpenAICompatibleProvider(
        model="llama3.1:8b",
        base_url=server.base_url + "/",
        rpm=1000,
        api_key=SecretStr(api_key) if api_key else None,
        structured=structured,
        clock=time.clock,
        sleep=time.sleep,
    )


def test_json_schema_request_and_response(server: FakeServer) -> None:
    server.replies = [completion()]

    result = provider(server, api_key=FAKE_KEY).generate_structured("sys", "user", SCHEMA)

    sent = server.received[0]
    assert sent.path == "/v1/chat/completions"
    assert sent.headers["authorization"] == f"Bearer {FAKE_KEY}"
    assert sent.body == {
        "model": "llama3.1:8b",
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "user"},
        ],
        "temperature": 0,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "response", "schema": SCHEMA},
        },
    }
    assert result.json() == {"category": "other", "confidence": 2}
    assert (result.complete, result.finish_reason, result.block_reason) == (True, "stop", None)
    assert (result.usage.input_tokens, result.usage.output_tokens) == (120, 15)
    assert result.usage.attempts == 1


def test_no_key_sends_no_authorization_header(server: FakeServer) -> None:
    server.replies = [completion()]

    provider(server).generate_structured("sys", "user", SCHEMA)

    assert "authorization" not in server.received[0].headers


def test_unsupported_json_schema_falls_back_to_json_mode_and_remembers(
    server: FakeServer,
) -> None:
    server.replies = [
        Reply(400, {"error": {"message": "response_format type json_schema is not supported"}}),
        completion(),
        completion(),
    ]
    oai = provider(server)

    first = oai.generate_structured("sys", "user", SCHEMA)
    oai.generate_structured("sys", "user", SCHEMA)

    assert first.json()["category"] == "other"
    assert not oai.uses_json_schema
    formats = [r.body["response_format"]["type"] for r in server.received]
    assert formats == ["json_schema", "json_object", "json_object"]
    system = server.received[1].body["messages"][0]["content"]
    assert system.startswith("sys\n\nReply with only a JSON object")
    assert json.dumps(SCHEMA) in system


def test_json_mode_invalid_answer_is_retried_once_with_the_error(server: FakeServer) -> None:
    server.replies = [
        completion(
            '{"category": "other", "confidence": "high"}', prompt_tokens=100, completion_tokens=10
        ),
        completion(
            '{"category": "other", "confidence": 3}', prompt_tokens=130, completion_tokens=12
        ),
    ]

    result = provider(server, structured="json_object").generate_structured(
        "sys", "user", SCHEMA, model_type=Answer
    )

    assert result.json() == {"category": "other", "confidence": 3}
    assert (result.usage.input_tokens, result.usage.output_tokens) == (230, 22)
    assert result.usage.attempts == 2
    retry = server.received[1].body["messages"]
    assert retry[2] == {
        "role": "assistant",
        "content": '{"category": "other", "confidence": "high"}',
    }
    assert retry[3]["content"].startswith("That reply was not valid: confidence:")


def test_json_mode_retries_only_once(server: FakeServer) -> None:
    server.replies = [completion("not json"), completion('{"category": "other"}')]

    result = provider(server, structured="json_object").generate_structured("sys", "user", SCHEMA)

    assert len(server.received) == 2
    assert result.text == '{"category": "other"}'  # still invalid: the caller decides
    assert "Expecting value" in server.received[1].body["messages"][-1]["content"]


def test_json_mode_valid_answer_is_not_retried(server: FakeServer) -> None:
    server.replies = [completion()]

    provider(server, structured="json_object").generate_structured("s", "u", SCHEMA, Answer)

    assert len(server.received) == 1


def test_configured_json_schema_does_not_fall_back(server: FakeServer) -> None:
    server.replies = [Reply(400, {"error": "unknown field response_format"})]

    with pytest.raises(LLMError, match="400"):
        provider(server, structured="json_schema").generate_structured("s", "u", SCHEMA)


def test_429_waits_for_retry_after_then_succeeds(server: FakeServer) -> None:
    server.replies = [Reply(429, {"error": "slow down"}, {"Retry-After": "7"}), completion()]
    time = FakeTime()

    result = provider(server, time).generate_structured("s", "u", SCHEMA)

    assert result.usage.attempts == 2
    assert time.sleeps and time.sleeps[0] >= 7


def test_5xx_is_retried_then_raised(server: FakeServer) -> None:
    server.replies = [Reply(503, {"error": "overloaded"}) for _ in range(MAX_ATTEMPTS)]

    with pytest.raises(ServerUnavailableError, match="503"):
        provider(server).generate_structured("s", "u", SCHEMA)

    assert len(server.received) == MAX_ATTEMPTS


def test_rate_limit_error_type(server: FakeServer) -> None:
    server.replies = [Reply(429, {"error": "quota"}) for _ in range(MAX_ATTEMPTS)]

    with pytest.raises(RateLimitedError):
        provider(server).generate_structured("s", "u", SCHEMA)


def test_4xx_fails_at_once_without_leaking_the_key(server: FakeServer) -> None:
    server.replies = [Reply(401, {"error": "invalid api key"})]

    with pytest.raises(LLMError) as info:
        provider(server, api_key=FAKE_KEY).generate_structured("s", "u", SCHEMA)

    assert "401" in str(info.value)
    assert FAKE_KEY not in str(info.value)
    assert len(server.received) == 1


def test_connection_refused_is_a_clear_error(server: FakeServer) -> None:
    oai = provider(server)
    server.close()

    with pytest.raises(LLMError, match="could not connect"):
        oai.generate_structured("s", "u", SCHEMA)


def test_truncated_and_refused_answers_are_incomplete(server: FakeServer) -> None:
    server.replies = [completion(finish="length"), completion(content="", refusal="no")]
    oai = provider(server)

    truncated = oai.generate_structured("s", "u", SCHEMA)
    refused = oai.generate_structured("s", "u", SCHEMA)

    assert (truncated.complete, truncated.finish_reason) == (False, "length")
    assert (refused.complete, refused.block_reason) == (False, "refusal")


def test_missing_usage_counts_zero(server: FakeServer) -> None:
    server.replies = [
        Reply(body={"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}]})
    ]

    result = provider(server).generate_structured("s", "u", SCHEMA)

    assert (result.usage.input_tokens, result.usage.output_tokens) == (0, 0)


@pytest.mark.parametrize(
    ("url", "has_key", "ok"),
    [
        ("http://localhost:11434/v1", True, True),
        ("http://127.0.0.1:8000/v1/", True, True),
        ("http://[::1]:8000/v1", True, True),
        ("https://api.example.com/v1", True, True),
        ("http://api.example.com/v1", False, True),
        ("http://api.example.com/v1", True, False),
        ("ftp://example.com", False, False),
        ("localhost:11434", False, False),
    ],
)
def test_check_base_url(url: str, has_key: bool, ok: bool) -> None:
    if ok:
        assert not check_base_url(url, has_key).endswith("/")
    else:
        with pytest.raises(ValueError, match="CIDOC_OAI"):
            check_base_url(url, has_key)


def test_factory_builds_oai_from_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CIDOC_OAI_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("CIDOC_OAI_API_KEY", FAKE_KEY)
    settings = Settings(github_token=SecretStr("test-github-token-value"))

    oai = create_provider(settings, "qwen2.5:7b", provider="oai")

    assert isinstance(settings.cidoc_oai_api_key, SecretStr)
    assert FAKE_KEY not in repr(settings)
    assert oai.model == "qwen2.5:7b"


def test_factory_oai_needs_base_url_and_model() -> None:
    settings = Settings(github_token=SecretStr("test-github-token-value"))
    with pytest.raises(MissingOAIBaseUrlError):
        create_provider(settings, "m", provider="oai")

    configured = Settings(
        github_token=SecretStr("test-github-token-value"),
        cidoc_oai_base_url="http://localhost:11434/v1",
    )
    with pytest.raises(ValueError, match="explicit model"):
        create_provider(configured, None, provider="oai")


def test_local_model_price_can_be_zero() -> None:
    settings = Settings(
        github_token=SecretStr("test-github-token-value"),
        cidoc_prices={"llama3.1:8b": Price(input=0, output=0)},
    )

    price = settings.price_for("llama3.1:8b")

    assert price is not None
    assert price.cost(1_000_000, 1_000_000) == 0


# --- silently truncated prompts ------------------------------------------------------

LONG_USER = "x" * 4000  # ~1000 tokens by our estimate (4 chars per token)


def test_small_prompt_tokens_means_truncated(server: FakeServer) -> None:
    server.replies = [completion(prompt_tokens=50, completion_tokens=7)]

    with pytest.raises(PromptTruncatedError) as info:
        provider(server).generate_structured("sys", LONG_USER, SCHEMA)

    assert str(info.value).startswith("prompt truncated by server context window")
    assert (info.value.counted, info.value.expected) == (50, 1001)
    assert (info.value.usage.input_tokens, info.value.usage.output_tokens) == (50, 7)
    assert len(server.received) == 1  # not retried: a retry would be cut the same way


def test_prompt_tokens_near_the_estimate_is_fine(server: FakeServer) -> None:
    server.replies = [completion(prompt_tokens=801), completion(prompt_tokens=1500)]
    oai = provider(server)

    oai.generate_structured("sys", LONG_USER, SCHEMA)  # just over 80%
    oai.generate_structured("sys", LONG_USER, SCHEMA)  # real tokenizers often count more


def test_no_reported_prompt_tokens_is_not_checked(server: FakeServer) -> None:
    server.replies = [
        Reply(body={"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}]})
    ]

    provider(server).generate_structured("sys", LONG_USER, SCHEMA)


def test_truncation_check_can_be_turned_off(server: FakeServer) -> None:
    server.replies = [completion(prompt_tokens=10)]
    time = FakeTime()
    oai = OpenAICompatibleProvider(
        model="m",
        base_url=server.base_url,
        rpm=1000,
        clock=time.clock,
        sleep=time.sleep,
        truncation_ratio=None,
    )

    oai.generate_structured("sys", LONG_USER, SCHEMA)


def test_truncation_is_checked_on_the_json_mode_retry_too(server: FakeServer) -> None:
    server.replies = [
        completion("not json", prompt_tokens=2000),
        completion(prompt_tokens=20),  # the retry was cut
    ]

    with pytest.raises(PromptTruncatedError):
        provider(server, structured="json_object").generate_structured("s", LONG_USER, SCHEMA)


def test_json_mode_lenient_model_accepts_long_evidence_without_a_retry(
    server: FakeServer,
) -> None:
    long_evidence = {
        "category": "other",
        "root_cause": "x: y",
        "evidence_lines": list(range(1, 13)),
        "confidence": 2,
        "rule": "Q14 other",
    }
    server.replies = [completion(json.dumps(long_evidence), prompt_tokens=1000)]

    provider(server, structured="json_object").generate_structured(
        "s", "u", ANNOTATION_SCHEMA, model_type=LenientAnnotation
    )

    assert len(server.received) == 1


# --- request timeout -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("base_url", "timeout"),
    [
        ("http://localhost:11434/v1", 300.0),
        ("http://127.0.0.1:11434/v1", 300.0),
        ("http://[::1]:8000/v1", 300.0),
        ("https://api.example.com/v1", 120.0),
        ("http://192.168.1.20:11434/v1", 120.0),  # another machine on the LAN
    ],
)
def test_default_timeout_is_longer_for_local_endpoints(base_url: str, timeout: float) -> None:
    assert default_timeout(base_url) == timeout
    assert OpenAICompatibleProvider("m", base_url, rpm=60).timeout_s == timeout


def test_timeout_from_settings_overrides_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CIDOC_OAI_BASE_URL", "http://localhost:11434/v1")
    settings = Settings(github_token=SecretStr("test-github-token-value"))
    default = create_provider(settings, "qwen2.5:7b", provider="oai")
    assert isinstance(default, OpenAICompatibleProvider)
    assert default.timeout_s == 300.0

    monkeypatch.setenv("CIDOC_OAI_TIMEOUT", "900")
    settings = Settings(github_token=SecretStr("test-github-token-value"))
    configured = create_provider(settings, "qwen2.5:7b", provider="oai")
    assert isinstance(configured, OpenAICompatibleProvider)
    assert settings.cidoc_oai_timeout == 900.0
    assert configured.timeout_s == 900.0


def test_a_request_slower_than_the_timeout_is_a_transient_error() -> None:
    def slow(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    client = httpx.Client(transport=httpx.MockTransport(slow))
    provider = OpenAICompatibleProvider(
        "m", "http://localhost:1/v1", rpm=6000, timeout_s=0.01, client=client, sleep=lambda s: None
    )

    with pytest.raises(LLMError, match="timed out"):
        provider.generate_structured("s", "u", {"type": "object"})
