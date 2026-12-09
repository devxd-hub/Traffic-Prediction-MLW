"""ROADGUARD LLM Provider Selection, Client Abstraction, Prompts & Response Validation (B21–B24)."""

from .client import (
    ChatMessage,
    GeminiLLMProvider,
    LLMAuthenticationError,
    LLMProvider,
    LLMProviderError,
    LLMProviderUnavailableError,
    LLMRateLimitError,
    LLMResponse,
    LLMTimeoutError,
    ToolCallRequest,
    ToolDeclaration,
)
from .config import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_LLM_PROVIDER,
    LLMProviderConfig,
    PROVIDER_SELECTION_ANALYSIS,
)
from .prompts import (
    ROADGUARD_SYSTEM_PROMPT,
    TASK_PROMPT_TEMPLATES,
    build_prompt_messages,
    get_task_prompt,
)
from .validator import (
    ResponseValidationIssue,
    ResponseValidationResult,
    StructuredAssistantResponse,
    validate_llm_response,
    validate_tool_result_structure,
)

__all__ = [
    "ChatMessage",
    "DEFAULT_GEMINI_MODEL",
    "DEFAULT_LLM_PROVIDER",
    "GeminiLLMProvider",
    "LLMAuthenticationError",
    "LLMProvider",
    "LLMProviderConfig",
    "LLMProviderError",
    "LLMProviderUnavailableError",
    "LLMRateLimitError",
    "LLMResponse",
    "LLMTimeoutError",
    "PROVIDER_SELECTION_ANALYSIS",
    "ROADGUARD_SYSTEM_PROMPT",
    "ResponseValidationIssue",
    "ResponseValidationResult",
    "StructuredAssistantResponse",
    "TASK_PROMPT_TEMPLATES",
    "ToolCallRequest",
    "ToolDeclaration",
    "build_prompt_messages",
    "get_task_prompt",
    "validate_llm_response",
    "validate_tool_result_structure",
]
