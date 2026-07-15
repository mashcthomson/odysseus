"""Claude subprocess adapter (M2-B4).

Wraps `claude -p --output-format stream-json`. Deliberately runs with
--tools "" (verified live: reports "tools": []) — this adapter is a chat
backend for the router, not an agent loop, so the model gets no tool
access at all. --safe-mode and --no-chrome keep customizations/extensions
out of the way. Never --bare: it disables the OAuth/keychain path this
adapter relies on for auth (per round-3 consult).

Auth is entirely delegated to the installed `claude` CLI's own credential
storage (subscription login). This adapter never touches tokens directly.

Note: each live call has a real cost (observed ~$0.07-0.15 for a one-word
reply in manual testing, mostly cache-creation on first use) — the opt-in
live test in test_claude_adapter.py is not something to run casually or in
a loop.
"""
from __future__ import annotations

import asyncio
import json
import shutil
from typing import Any, AsyncIterator

from .contracts import (
    AuthError,
    HealthResult,
    ProcessCrashError,
    ProviderAuthMode,
    ProviderCapabilities,
    ProviderMessage,
    StreamEvent,
    StreamEventType,
)

_SUBPROCESS_TIMEOUT_SECONDS = 120


def _messages_to_prompt(messages: list[ProviderMessage]) -> str:
    # Same flattening approach as CodexAdapter — good enough for the
    # contract-proving milestone; real multi-turn session resume is a
    # router-integration concern, not this adapter's.
    lines = [f"[{m.role}] {m.content}" for m in messages]
    return "\n\n".join(lines)


class ClaudeAdapter:
    capabilities = ProviderCapabilities(
        auth_mode=ProviderAuthMode.CLI_SUBPROCESS,
        supports_streaming=False,  # full message blocks per event, not token deltas
        supports_tools=False,  # --tools "" by design
        supports_cancel=True,
    )

    def __init__(self, model: str | None = None):
        self.model = model  # None = let the CLI use its own configured default

    async def health_check(self) -> HealthResult:
        if not shutil.which("claude"):
            return HealthResult(ok=False, detail="claude binary not found on PATH")
        return HealthResult(ok=True, detail="claude binary present")

    async def send(
        self, messages: list[ProviderMessage], **opts: Any
    ) -> AsyncIterator[StreamEvent]:
        if not shutil.which("claude"):
            raise AuthError("claude binary not found on PATH")

        prompt = _messages_to_prompt(messages)
        argv = [
            "claude",
            "-p",
            "--output-format",
            "stream-json",
            "--verbose",
            "--tools",
            "",
            "--safe-mode",
            "--no-chrome",
        ]
        model = opts.get("model", self.model)
        if model:
            argv += ["--model", model]
        argv.append(prompt)

        try:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                stdin=asyncio.subprocess.DEVNULL,
            )
        except FileNotFoundError as err:
            raise AuthError(f"failed to launch claude: {err}") from err

        saw_done = False
        try:
            async with asyncio.timeout(_SUBPROCESS_TIMEOUT_SECONDS):
                assert proc.stdout is not None
                async for raw_line in proc.stdout:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    event_type = event.get("type")
                    if event_type == "assistant":
                        content = (event.get("message") or {}).get("content") or []
                        for block in content:
                            if block.get("type") == "text" and block.get("text"):
                                yield StreamEvent(
                                    type=StreamEventType.TOKEN, text=block["text"]
                                )
                    elif event_type == "result":
                        if event.get("is_error"):
                            yield StreamEvent(
                                type=StreamEventType.ERROR,
                                text=str(event.get("result") or event.get("subtype") or ""),
                            )
                        else:
                            yield StreamEvent(
                                type=StreamEventType.DONE,
                                data={
                                    "cost_usd": event.get("total_cost_usd"),
                                    "usage": event.get("usage"),
                                },
                            )
                        saw_done = True

                returncode = await proc.wait()
        except asyncio.TimeoutError as err:
            proc.kill()
            await proc.wait()
            raise ProcessCrashError(
                f"claude -p timed out after {_SUBPROCESS_TIMEOUT_SECONDS}s"
            ) from err

        if returncode != 0:
            stderr = await proc.stderr.read() if proc.stderr else b""
            raise ProcessCrashError(
                f"claude -p exited {returncode}: {stderr.decode('utf-8', errors='replace')[:500]}"
            )

        if not saw_done:
            yield StreamEvent(type=StreamEventType.DONE)

    async def close(self) -> None:
        return None
