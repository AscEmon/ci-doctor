"""Build the configured provider. The only place that knows which providers exist."""

from typing import Literal

from cidoc.config import Settings, require_gemini_key, require_oai_base_url
from cidoc.llm.base import LLMProvider, ToolCallingProvider
from cidoc.llm.claude_cli import ClaudeCliProvider, cli_model, is_claude_cli_model
from cidoc.llm.gemini import GeminiProvider
from cidoc.llm.openai_compat import OpenAICompatibleProvider

ProviderName = Literal["gemini", "oai"]
PROVIDERS: tuple[ProviderName, ...] = ("gemini", "oai")


def _gemini(settings: Settings, model: str | None) -> GeminiProvider:
    return GeminiProvider(
        model=model or settings.cidoc_model,
        rpm=settings.cidoc_rpm,
        api_key=require_gemini_key(settings),
        timeout_s=settings.cidoc_request_timeout,
    )


def _oai(settings: Settings, model: str | None) -> OpenAICompatibleProvider:
    if not model:
        raise ValueError("the oai provider needs an explicit model name (e.g. --model llama3.1)")
    return OpenAICompatibleProvider(
        model=model,
        base_url=require_oai_base_url(settings),
        rpm=settings.cidoc_oai_rpm,
        api_key=settings.cidoc_oai_api_key,
        structured=settings.cidoc_oai_structured,
        timeout_s=settings.cidoc_oai_timeout,
    )


def create_provider(
    settings: Settings, model: str | None = None, provider: ProviderName = "gemini"
) -> LLMProvider:
    """The provider for `model` (Gemini default: CIDOC_MODEL). Fails clearly when the
    provider is not configured (no Gemini key, no CIDOC_OAI_BASE_URL). A model named
    claude-cli:<model> is the local Claude Code CLI, whatever `provider` says."""
    if model and is_claude_cli_model(model):
        return ClaudeCliProvider(
            cli_model(model),
            rpm=settings.cidoc_rpm,
            binary=settings.cidoc_claude_bin,
            timeout_s=settings.cidoc_request_timeout,
        )
    if provider == "oai":
        return _oai(settings, model)
    return _gemini(settings, model)


def create_tool_provider(settings: Settings, model: str | None = None) -> ToolCallingProvider:
    """The function-calling provider for the agent; same model, key and RPM limit."""
    if model and is_claude_cli_model(model):
        raise ValueError("the agent needs a Gemini model; claude-cli has no tool calling here")
    return _gemini(settings, model)
