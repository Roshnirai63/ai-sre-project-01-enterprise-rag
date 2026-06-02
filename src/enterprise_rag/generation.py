"""Claude generation client."""

from __future__ import annotations

import logging

from enterprise_rag.config import Settings, get_settings

logger = logging.getLogger(__name__)


class ClaudeGenerator:
    """Generate answers with Anthropic Claude."""

    def __init__(self, settings: Settings | None = None, client: object | None = None):
        self._settings = settings or get_settings()
        self._client = client  # injectable for tests

    @property
    def client(self):
        if self._client is None:
            import anthropic

            if not self._settings.anthropic_api_key:
                raise RuntimeError("ANTHROPIC_API_KEY is not set")
            self._client = anthropic.Anthropic(api_key=self._settings.anthropic_api_key)
        return self._client

    @property
    def model(self) -> str:
        return self._settings.generation_model

    def generate(self, system: str, user_message: str) -> str:
        """Return the assistant's text response."""
        response = self.client.messages.create(
            model=self._settings.generation_model,
            max_tokens=self._settings.max_output_tokens,
            system=system,
            messages=[{"role": "user", "content": user_message}],
        )
        # Concatenate text blocks from the response content.
        parts = [block.text for block in response.content if getattr(block, "type", "") == "text"]
        return "".join(parts).strip()
