"""
OpenAI-compatible LLM client supporting Ollama, Sheshnag, and OpenAI.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from openai import OpenAI

from src.config import LLMBackend, LLMConfig
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class LLMResponse:
    """Structured response from an LLM call."""

    text: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class LLMClient:
    """
    Unified client for OpenAI-compatible chat completions (Ollama / Sheshnag / OpenAI).
    """

    def __init__(self, config: LLMConfig | None = None) -> None:
        self.config = config or LLMConfig()
        api_key = self.config.api_key or (
            "ollama" if self.config.backend == LLMBackend.OLLAMA else "missing-key"
        )
        self._client = OpenAI(
            base_url=self.config.base_url,
            api_key=api_key,
            timeout=120.0,
        )

    def generate(
        self,
        messages: list[dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> LLMResponse:
        """Send a chat completion request and return an :class:`LLMResponse`."""
        temp = self.config.temperature if temperature is None else temperature
        max_tok = self.config.max_tokens if max_tokens is None else max_tokens

        response = self._client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            temperature=temp,
            max_tokens=max_tok,
            seed=self.config.seed,
        )
        choice = response.choices[0]
        usage = response.usage

        return LLMResponse(
            text=(choice.message.content or "").strip(),
            model=response.model or self.config.model,
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            total_tokens=getattr(usage, "total_tokens", 0) or 0,
        )

    def is_available(self) -> bool:
        """Check if the configured LLM endpoint is reachable."""
        try:
            self._client.models.list()
            return True
        except Exception as exc:
            logger.warning("LLM endpoint %s unavailable: %s", self.config.base_url, exc)
            return False
