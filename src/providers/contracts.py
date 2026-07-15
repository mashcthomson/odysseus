"""Provider adapter contract — the interface every model/account backend
implements so the router and UI can treat local models, API-key providers,
and CLI-subprocess-backed agents (Codex, Claude) uniformly.

This is milestone M2-B1 of the Odysseus redesign: define the contract and
prove it's sufficient with a trivial in-process adapter (see echo_adapter.py)
before wiring any real provider to it. Nothing here is wired into the live
chat path yet — that's a later milestone (router integration), done only
after each real adapter (Codex, Claude, the existing HTTP providers) has
been built against this same contract.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Any, AsyncIterator, Literal, Optional, Protocol


class ProviderAuthMode(str, enum.Enum):
    API_KEY = "api_key"
    CLI_SUBPROCESS = "cli_subprocess"
    LOCAL = "local"


@dataclass(frozen=True)
class ProviderCapabilities:
    auth_mode: ProviderAuthMode
    supports_streaming: bool = True
    supports_tools: bool = False
    supports_cancel: bool = True


@dataclass(frozen=True)
class ProviderMessage:
    role: Literal["system", "user", "assistant", "tool"]
    content: str


class StreamEventType(str, enum.Enum):
    TOKEN = "token"
    TOOL_CALL = "tool_call"
    ERROR = "error"
    DONE = "done"


@dataclass(frozen=True)
class StreamEvent:
    type: StreamEventType
    text: str = ""
    data: Optional[dict[str, Any]] = None


@dataclass(frozen=True)
class HealthResult:
    ok: bool
    detail: str = ""


class ProviderError(RuntimeError):
    """Base class for the shared adapter error taxonomy.

    Adapters normalize whatever they see (HTTP status, subprocess exit code,
    CLI stderr text) into one of these so the UI can render a consistent
    "this provider isn't working, here's why" state regardless of which
    adapter failed.
    """


class AuthError(ProviderError):
    """Credentials missing, expired, or rejected."""


class RateLimitError(ProviderError):
    """Provider is rate-limiting or throttling requests."""


class ProcessCrashError(ProviderError):
    """A subprocess-backed adapter's child process died unexpectedly."""


class UnsupportedCapabilityError(ProviderError):
    """The request needs a capability this adapter doesn't have (e.g. tools)."""


class ProviderAdapter(Protocol):
    """Everything a model/account backend must implement to plug into the
    router. Local models, API-key providers, and CLI-subprocess-backed
    agents (Codex, Claude) all implement this same shape so the UI and
    router don't need to know which kind of backend is currently active.
    """

    capabilities: ProviderCapabilities

    async def health_check(self) -> HealthResult: ...

    def send(
        self, messages: list[ProviderMessage], **opts: Any
    ) -> AsyncIterator[StreamEvent]: ...

    async def close(self) -> None: ...
