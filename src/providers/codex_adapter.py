"""Codex subprocess adapter (M2-B3, first cut).

Wraps `codex exec --json` — the simpler, non-interactive surface — rather
than `codex app-server`. Per round-3 consult: start here, add app-server
only if a persistent multi-turn session turns out to matter; exec is a
one-shot call per send(), which is enough to prove the adapter contract
against a real external CLI.

Auth is entirely delegated to the installed `codex` CLI's own credential
storage. This adapter never touches tokens directly.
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
    # codex exec takes one flat prompt, not a structured message list.
    # Good enough for the first cut; router integration (later milestone)
    # may want real multi-turn thread resume via `codex exec resume`.
    lines = [f"[{m.role}] {m.content}" for m in messages]
    return "\n\n".join(lines)


class CodexAdapter:
    capabilities = ProviderCapabilities(
        auth_mode=ProviderAuthMode.CLI_SUBPROCESS,
        supports_streaming=False,  # --json reports completed items, not token deltas
        supports_tools=False,
        supports_cancel=True,
    )

    def __init__(self, model: str = "gpt-5.6-sol", reasoning_effort: str = "medium"):
        self.model = model
        self.reasoning_effort = reasoning_effort

    async def health_check(self) -> HealthResult:
        if not shutil.which("codex"):
            return HealthResult(ok=False, detail="codex binary not found on PATH")
        return HealthResult(ok=True, detail="codex binary present")

    async def send(
        self, messages: list[ProviderMessage], **opts: Any
    ) -> AsyncIterator[StreamEvent]:
        if not shutil.which("codex"):
            raise AuthError("codex binary not found on PATH")

        prompt = _messages_to_prompt(messages)
        model = opts.get("model", self.model)
        argv = [
            "codex",
            "exec",
            "--json",
            "-m",
            model,
            "-c",
            f"model_reasoning_effort={opts.get('reasoning_effort', self.reasoning_effort)}",
            prompt,
        ]

        try:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                stdin=asyncio.subprocess.DEVNULL,
            )
        except FileNotFoundError as err:
            raise AuthError(f"failed to launch codex: {err}") from err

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
                        continue  # ignore non-JSON noise (e.g. "Reading stdin..." banners)

                    event_type = event.get("type")
                    if event_type == "item.completed":
                        item = event.get("item") or {}
                        if item.get("type") == "agent_message":
                            yield StreamEvent(
                                type=StreamEventType.TOKEN, text=item.get("text", "")
                            )
                    elif event_type == "turn.completed":
                        yield StreamEvent(type=StreamEventType.DONE, data=event.get("usage"))
                        saw_done = True
                    elif event_type == "error":
                        yield StreamEvent(
                            type=StreamEventType.ERROR, text=str(event.get("message", ""))
                        )

                # Keep draining/waiting even after turn.completed — the process
                # still needs to be reaped, and stdout may have trailing lines.
                returncode = await proc.wait()
        except asyncio.TimeoutError as err:
            proc.kill()
            await proc.wait()
            raise ProcessCrashError(
                f"codex exec timed out after {_SUBPROCESS_TIMEOUT_SECONDS}s"
            ) from err

        if returncode != 0:
            stderr = await proc.stderr.read() if proc.stderr else b""
            raise ProcessCrashError(
                f"codex exec exited {returncode}: {stderr.decode('utf-8', errors='replace')[:500]}"
            )

        if not saw_done:
            yield StreamEvent(type=StreamEventType.DONE)

    async def close(self) -> None:
        return None
