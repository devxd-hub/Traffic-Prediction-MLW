"""LLM provider selection rationale and runtime configuration (B21–B22)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import os
from pathlib import Path
from typing import Any, Dict, Optional

DEFAULT_LLM_PROVIDER = "gemini"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
_PROJECT_ROOT = Path(__file__).resolve().parents[4]

PROVIDER_SELECTION_ANALYSIS: Dict[str, Any] = {
    "selected_provider": DEFAULT_LLM_PROVIDER,
    "selected_model": DEFAULT_GEMINI_MODEL,
    "sdk": "google-genai 1.67.0",
    "selection_rationale": {
        "tool_calling_support": "Native JSON Schema function declarations & multi-turn tool responses (types.Tool).",
        "context_length": "1M tokens input window — handles full multi-page MV Act / WHO RAG context + SHAP JSON effortlessly.",
        "availability_and_env": "google-genai 1.67.0 already installed and GOOGLE_API_KEY / GEMINI_API_KEY supported cleanly via env vars.",
        "local_hardware_fit": "Zero local GPU VRAM needed; complements CPU-only ML & ONNX FastEmbed/Qdrant stack cleanly.",
    },
    "rejected_alternatives": [
        {
            "provider": "local_ollama_llama3",
            "reason": "No Ollama server installed/running and GPU unavailable on host; running 7B-8B LLM on CPU degrades latency severely alongside ONNX/XGBoost.",
        },
        {
            "provider": "openai_gpt4o",
            "reason": "openai SDK not installed and no OPENAI_API_KEY configured.",
        },
    ],
}


@dataclass(frozen=True)
class LLMProviderConfig:
    """Validated provider settings resolved from environment variables (never hardcoded secrets)."""

    provider: str = DEFAULT_LLM_PROVIDER
    model_name: str = DEFAULT_GEMINI_MODEL
    api_key: Optional[str] = field(default=None, repr=False)
    timeout_seconds: float = 30.0
    max_retries: int = 2
    temperature: float = 0.2
    max_output_tokens: int = 1536

    def __post_init__(self) -> None:
        if self.provider not in ("gemini",):
            raise ValueError(f"Unsupported LLM provider '{self.provider}'. Supported: ('gemini',).")
        if not self.model_name.strip():
            raise ValueError("model_name must be non-empty.")
        if self.timeout_seconds <= 0.0:
            raise ValueError("timeout_seconds must be > 0.")
        if self.max_retries < 0 or self.max_retries > 5:
            raise ValueError("max_retries must be in [0, 5].")
        if not (0.0 <= self.temperature <= 2.0):
            raise ValueError("temperature must be in [0.0, 2.0].")
        if self.max_output_tokens < 64:
            raise ValueError("max_output_tokens must be >= 64.")

    @classmethod
    def from_env(cls, *, require_api_key: bool = False) -> "LLMProviderConfig":
        try:
            from dotenv import load_dotenv

            load_dotenv(_PROJECT_ROOT / ".env", override=False)
        except Exception:
            pass
        provider = os.environ.get("ROADGUARD_LLM_PROVIDER", DEFAULT_LLM_PROVIDER).strip().lower()
        model_name = os.environ.get("ROADGUARD_LLM_MODEL", DEFAULT_GEMINI_MODEL).strip()
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if require_api_key and (not api_key or not api_key.strip()):
            raise EnvironmentError(
                "Missing LLM API credentials: set GEMINI_API_KEY or GOOGLE_API_KEY in environment (see .env.example)."
            )
        return cls(
            provider=provider,
            model_name=model_name,
            api_key=api_key.strip() if api_key else None,
            timeout_seconds=float(os.environ.get("ROADGUARD_LLM_TIMEOUT_SEC", "30.0")),
            max_retries=int(os.environ.get("ROADGUARD_LLM_MAX_RETRIES", "2")),
            temperature=float(os.environ.get("ROADGUARD_LLM_TEMPERATURE", "0.2")),
            max_output_tokens=int(os.environ.get("ROADGUARD_LLM_MAX_OUTPUT_TOKENS", "1536")),
        )

    def public_dict(self) -> Dict[str, Any]:
        """Serialize safe metadata omitting any secret key material."""
        d = asdict(self)
        d.pop("api_key", None)
        d["api_key_configured"] = bool(self.api_key)
        return d
