"""A trivial in-process adapter with no network and no auth, used to prove
the ProviderAdapter contract is sufficient before any real provider
(Codex, Claude, the existing HTTP providers) is wired to it.
"""
from __future__ import annotations

from typing import Any, AsyncIterator

from .contracts import (
    HealthResult,
    ProviderAuthMode,
    ProviderCapabilities,
    ProviderMessage,
    StreamEvent,
    StreamEventType,
)


class EchoAdapter:
    """Streams the last user message back, word by word."""

    capabilities = ProviderCapabilities(
        auth_mode=ProviderAuthMode.LOCAL,
        supports_streaming=True,
        supports_tools=False,
    )

    async def health_check(self) -> HealthResult:
        return HealthResult(ok=True, detail="echo adapter is always healthy")

    async def send(
        self, messages: list[ProviderMessage], **opts: Any
    ) -> AsyncIterator[StreamEvent]:
        last_user = next((m for m in reversed(messages) if m.role == "user"), None)
        text = last_user.content if last_user else ""
        words = text.split()
        for i, word in enumerate(words):
            suffix = " " if i < len(words) - 1 else ""
            yield StreamEvent(type=StreamEventType.TOKEN, text=word + suffix)
        yield StreamEvent(type=StreamEventType.DONE)

    async def close(self) -> None:
        return None
