"""ProviderRouter — a registry that lets callers address adapters by name
instead of importing/instantiating a specific one directly (M2, router
integration groundwork).

Deliberately standalone: nothing in the live chat path (app.py, chat_routes.py,
llm_core.py) constructs or calls this yet. Wiring it in — and retiring
chatgpt_subscription.py once this is the live path — is a separate,
higher-blast-radius step that touches real request routing and should land
as its own reviewed change, not as a silent autonomous-loop increment.
"""
from __future__ import annotations

from typing import Any, AsyncIterator

from .contracts import HealthResult, ProviderAdapter, ProviderMessage, StreamEvent


class UnknownProviderError(KeyError):
    """Raised when routing to a connection name that was never registered."""


class ProviderRouter:
    def __init__(self) -> None:
        self._adapters: dict[str, ProviderAdapter] = {}

    def register(self, name: str, adapter: ProviderAdapter) -> None:
        self._adapters[name] = adapter

    def unregister(self, name: str) -> None:
        self._adapters.pop(name, None)

    def get(self, name: str) -> ProviderAdapter:
        try:
            return self._adapters[name]
        except KeyError:
            raise UnknownProviderError(name) from None

    def names(self) -> list[str]:
        return list(self._adapters)

    async def health_check_all(self) -> dict[str, HealthResult]:
        return {name: await adapter.health_check() for name, adapter in self._adapters.items()}

    def route(
        self, name: str, messages: list[ProviderMessage], **opts: Any
    ) -> AsyncIterator[StreamEvent]:
        # Resolve eagerly (not lazily inside the generator) so an unknown
        # connection name raises immediately, before the caller starts
        # iterating — not on the first `async for` step.
        adapter = self.get(name)
        return adapter.send(messages, **opts)

    async def close_all(self) -> None:
        for adapter in self._adapters.values():
            await adapter.close()
