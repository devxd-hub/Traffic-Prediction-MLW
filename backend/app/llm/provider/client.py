"""LLM Provider Abstraction & Google GenAI (Gemini) Implementation (B22)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from .config import LLMProviderConfig


class LLMProviderError(RuntimeError):
    """Base error for LLM provider communication failures."""


class LLMAuthenticationError(LLMProviderError):
    """Raised on missing, invalid, or rejected API credentials."""


class LLMRateLimitError(LLMProviderError):
    """Raised when provider quota / rate limit (HTTP 429) is exhausted after retries."""


class LLMTimeoutError(LLMProviderError):
    """Raised when request exceeds configured timeout."""


class LLMProviderUnavailableError(LLMProviderError):
    """Raised when upstream service is unreachable, overloaded (503), or misconfigured."""


@dataclass(frozen=True)
class ToolDeclaration:
    """Provider-agnostic AI tool schema definition."""

    name: str
    description: str
    parameters_json_schema: Dict[str, Any]


@dataclass(frozen=True)
class ToolCallRequest:
    """Structured tool invocation requested by the LLM."""

    call_id: str
    tool_name: str
    arguments: Dict[str, Any]


@dataclass(frozen=True)
class ChatMessage:
    """Conversation turn supporting system/user/assistant text and tool results."""

    role: str  # "user" | "assistant" | "tool"
    content: str = ""
    tool_calls: List[ToolCallRequest] = field(default_factory=list)
    tool_name: Optional[str] = None
    tool_response: Optional[Dict[str, Any]] = None
    raw_model_content: Optional[Any] = None


@dataclass(frozen=True)
class LLMResponse:
    """Normalized provider response decoupled from Gemini SDK specifics."""

    text: str
    tool_calls: List[ToolCallRequest]
    model_name: str
    provider: str
    finish_reason: Optional[str] = None
    usage: Dict[str, int] = field(default_factory=dict)
    attempts: int = 1
    raw_model_content: Optional[Any] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "tool_calls": [asdict(tc) for tc in self.tool_calls],
            "model_name": self.model_name,
            "provider": self.provider,
            "finish_reason": self.finish_reason,
            "usage": dict(self.usage),
            "attempts": self.attempts,
        }


class LLMProvider(ABC):
    """Abstract provider contract independent of orchestration and business tools."""

    @property
    @abstractmethod
    def config(self) -> LLMProviderConfig:
        ...

    @abstractmethod
    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        system_instruction: Optional[str] = None,
        tools: Optional[Sequence[ToolDeclaration]] = None,
        response_mime_type: Optional[str] = None,
    ) -> LLMResponse:
        ...


def _classify_api_error(exc: Exception) -> LLMProviderError:
    msg = str(exc)
    low = msg.lower()
    if isinstance(exc, TimeoutError) or "timeout" in low or "timed out" in low or "deadline" in low:
        return LLMTimeoutError(f"LLM request timed out: {msg}")
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        if code in (401, 403) or "api key" in low or "permission" in low or "unauthorized" in low:
            return LLMAuthenticationError(f"LLM authentication failure (status={code}): {msg}")
        if code == 429 or "rate limit" in low or "quota" in low or "resource exhausted" in low:
            return LLMRateLimitError(f"LLM rate limit / quota exceeded (status={code}): {msg}")
        return LLMProviderUnavailableError(f"Gemini API error (status={code}): {msg}")
    if "api key" in low or "credentials" in low or "unauthenticated" in low:
        return LLMAuthenticationError(f"LLM authentication failure: {msg}")
    return LLMProviderUnavailableError(f"LLM provider unavailable: {msg}")


class GeminiLLMProvider(LLMProvider):
    """Google GenAI (Gemini) provider wrapper with timeout, retries & clean error handling."""

    def __init__(
        self,
        config: Optional[LLMProviderConfig] = None,
        *,
        client: Optional[Any] = None,
    ) -> None:
        self._config = config or LLMProviderConfig.from_env(require_api_key=False)
        self._client = client

    @property
    def config(self) -> LLMProviderConfig:
        return self._config

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self._config.api_key:
            raise LLMAuthenticationError(
                "Gemini API key missing. Set GEMINI_API_KEY or GOOGLE_API_KEY in environment (see .env.example)."
            )
        timeout_ms = max(1000, int(self._config.timeout_seconds * 1000))
        self._client = genai.Client(
            api_key=self._config.api_key,
            http_options=types.HttpOptions(timeout=timeout_ms),
        )
        return self._client

    @staticmethod
    def _to_genai_contents(messages: Sequence[ChatMessage]) -> List[types.Content]:
        contents: List[types.Content] = []
        pending_tool_parts: List[types.Part] = []

        def _flush_tools() -> None:
            if pending_tool_parts:
                contents.append(types.Content(role="user", parts=list(pending_tool_parts)))
                pending_tool_parts.clear()

        for msg in messages:
            if msg.role == "tool":
                if not msg.tool_name:
                    raise ValueError("Tool ChatMessage requires tool_name.")
                pending_tool_parts.append(
                    types.Part.from_function_response(
                        name=msg.tool_name,
                        response=dict(msg.tool_response or {}),
                    )
                )
                continue

            _flush_tools()
            if msg.role == "user":
                contents.append(types.Content(role="user", parts=[types.Part.from_text(text=msg.content)]))
            elif msg.role == "assistant":
                if msg.raw_model_content is not None:
                    contents.append(msg.raw_model_content)
                else:
                    parts: List[types.Part] = []
                    if msg.content:
                        parts.append(types.Part.from_text(text=msg.content))
                    for tc in msg.tool_calls:
                        parts.append(types.Part.from_function_call(name=tc.tool_name, args=tc.arguments))
                    if parts:
                        contents.append(types.Content(role="model", parts=parts))
            else:
                raise ValueError(f"Unsupported ChatMessage role '{msg.role}'.")

        _flush_tools()
        return contents

    @staticmethod
    def _to_genai_tools(tools: Optional[Sequence[ToolDeclaration]]) -> Optional[List[types.Tool]]:
        if not tools:
            return None
        decls = [
            types.FunctionDeclaration(
                name=t.name,
                description=t.description,
                parameters_json_schema=t.parameters_json_schema,
            )
            for t in tools
        ]
        return [types.Tool(function_declarations=decls)]

    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        system_instruction: Optional[str] = None,
        tools: Optional[Sequence[ToolDeclaration]] = None,
        response_mime_type: Optional[str] = None,
    ) -> LLMResponse:
        client = self._get_client()
        contents = self._to_genai_contents(messages)
        genai_tools = self._to_genai_tools(tools)

        cfg = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=self._config.temperature,
            max_output_tokens=self._config.max_output_tokens,
            tools=genai_tools,
            response_mime_type=response_mime_type,
        )

        last_err: Optional[LLMProviderError] = None
        max_attempts = 1 + self._config.max_retries

        for attempt in range(1, max_attempts + 1):
            try:
                raw = client.models.generate_content(
                    model=self._config.model_name,
                    contents=contents,
                    config=cfg,
                )
                return self._parse_genai_response(raw, attempts=attempt)
            except Exception as exc:
                classified = _classify_api_error(exc)
                last_err = classified
                if isinstance(classified, LLMAuthenticationError):
                    raise classified from exc
                if attempt < max_attempts:
                    time.sleep(min(2.0 ** (attempt - 1), 4.0))
                    continue
                raise classified from exc

        assert last_err is not None
        raise last_err

    def _parse_genai_response(self, raw: Any, attempts: int) -> LLMResponse:
        text_parts: List[str] = []
        tool_calls: List[ToolCallRequest] = []
        finish_reason: Optional[str] = None

        raw_content = None
        candidates = getattr(raw, "candidates", None) or []
        if candidates:
            c0 = candidates[0]
            fr = getattr(c0, "finish_reason", None)
            finish_reason = str(fr) if fr is not None else None
            content = getattr(c0, "content", None)
            raw_content = content
            for idx, part in enumerate(getattr(content, "parts", None) or []):
                p_text = getattr(part, "text", None)
                if p_text:
                    text_parts.append(str(p_text))
                fc = getattr(part, "function_call", None)
                if fc is not None and getattr(fc, "name", None):
                    tool_calls.append(
                        ToolCallRequest(
                            call_id=f"call_{idx}",
                            tool_name=str(fc.name),
                            arguments=dict(getattr(fc, "args", None) or {}),
                        )
                    )

        if not text_parts and not tool_calls and getattr(raw, "text", None):
            text_parts.append(str(raw.text))

        usage_meta = getattr(raw, "usage_metadata", None)
        usage: Dict[str, int] = {}
        if usage_meta is not None:
            for k, attr in (
                ("prompt_tokens", "prompt_token_count"),
                ("candidate_tokens", "candidates_token_count"),
                ("total_tokens", "total_token_count"),
            ):
                val = getattr(usage_meta, attr, None)
                if val is not None:
                    usage[k] = int(val)

        return LLMResponse(
            text="\n".join(text_parts).strip(),
            tool_calls=tool_calls,
            model_name=self._config.model_name,
            provider=self._config.provider,
            finish_reason=finish_reason,
            usage=usage,
            attempts=attempts,
            raw_model_content=raw_content,
        )
