"""Small HTTP client and command helpers for local Tilla serve."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any

import httpx


DEFAULT_TILLA_SERVE_URL = "http://127.0.0.1:8377"
TERMINAL_STATUSES = frozenset({"done", "failed"})


class TillaClientError(RuntimeError):
    """Base error for Tilla client failures."""


class TillaConfigurationError(TillaClientError):
    """Raised when the Tilla client lacks required configuration."""


class TillaRunTimeout(TillaClientError):
    """Raised when a Tilla run does not finish before the chat timeout."""


@dataclass(frozen=True)
class TillaClient:
    """Bearer-authenticated client for the local Tilla service."""

    base_url: str
    token: str
    timeout: float = 10.0

    @classmethod
    def from_env(cls) -> "TillaClient":
        token = os.environ.get("TILLA_SERVE_TOKEN", "").strip()
        if not token:
            raise TillaConfigurationError(
                "Set TILLA_SERVE_TOKEN to the token from ~/.tilla/serve_token."
            )
        base_url = os.environ.get("TILLA_SERVE_URL", DEFAULT_TILLA_SERVE_URL).strip()
        return cls(base_url=base_url.rstrip("/"), token=token)

    def post_run(self, prompt: str) -> str:
        response = self._send(httpx.post, f"{self.base_url}/runs", json={"prompt": prompt})
        run_id = response.json().get("run_id")
        if not isinstance(run_id, str) or not run_id:
            raise TillaClientError("Tilla serve returned no run_id.")
        return run_id

    def list_runs(self) -> list[dict[str, Any]]:
        response = self._send(httpx.get, f"{self.base_url}/runs")
        payload = response.json()
        if not isinstance(payload, list):
            raise TillaClientError("Tilla serve returned an invalid runs payload.")
        return [run for run in payload if isinstance(run, dict)]

    def get_run(self, run_id: str) -> dict[str, Any]:
        response = self._send(httpx.get, f"{self.base_url}/runs/{run_id}")
        payload = response.json()
        if not isinstance(payload, dict):
            raise TillaClientError("Tilla serve returned an invalid run payload.")
        return payload

    def wait_for_run(
        self,
        run_id: str,
        *,
        timeout: float = 60.0,
        poll_interval: float = 1.0,
    ) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        last: dict[str, Any] | None = None
        while time.monotonic() < deadline:
            last = self.get_run(run_id)
            status = str(last.get("status") or "")
            if status in TERMINAL_STATUSES:
                return last
            time.sleep(poll_interval)
        raise TillaRunTimeout(format_run_reply(last or {"id": run_id, "status": "running"}))

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.token}"}

    def _send(self, request_fn: Any, url: str, **kwargs: Any) -> httpx.Response:
        """Issue a request, converting every httpx failure to TillaClientError.

        Connection-level errors (serve down, timeout) are httpx.RequestError,
        raised before any response exists — callers such as the tilla_routes
        503 handler rely on seeing TillaClientError for those too.
        """
        try:
            response = request_fn(url, headers=self._headers(), timeout=self.timeout, **kwargs)
        except httpx.RequestError as exc:
            raise TillaClientError(
                f"Tilla serve unreachable at {self.base_url}: {exc}"
            ) from exc
        self._raise_for_response(response)
        return response

    @staticmethod
    def _raise_for_response(response: httpx.Response) -> None:
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:300]
            raise TillaClientError(
                f"Tilla serve returned HTTP {exc.response.status_code}: {detail}"
            ) from exc


def parse_tilla_command(message: str) -> str | None:
    """Return the task text for `/tilla <task>`, or None for non-Tilla messages."""
    text = (message or "").strip()
    if text == "/tilla":
        return ""
    if text.startswith("/tilla "):
        return text[len("/tilla ") :].strip()
    return None


def run_tilla_command(
    task: str,
    *,
    client: TillaClient | None = None,
    timeout: float = 60.0,
    poll_interval: float = 1.0,
) -> str:
    """Dispatch a Tilla task and return a chat-ready status summary."""
    if not task:
        return "Usage: /tilla <task>"
    active_client = client or TillaClient.from_env()
    run_id = active_client.post_run(task)
    try:
        detail = active_client.wait_for_run(
            run_id,
            timeout=timeout,
            poll_interval=poll_interval,
        )
    except TillaRunTimeout as exc:
        return f"{exc}\n\nStill running. Check the Tilla dashboard for updates."
    return format_run_reply(detail)


def format_run_reply(run: dict[str, Any]) -> str:
    run_id = run.get("id") or run.get("run_id") or "unknown"
    status = run.get("status") or "unknown"
    summary = (run.get("summary") or "").strip()
    changed_files = run.get("changed_files") or []
    verify_rc = run.get("verify_rc")
    rc = run.get("rc")
    error = (run.get("error") or "").strip()

    lines = [f"Tilla run {run_id}: {status}"]
    if rc is not None:
        lines.append(f"rc: {rc}")
    if verify_rc is not None:
        lines.append(f"verify_rc: {verify_rc}")
    if summary:
        lines.append(f"summary: {summary}")
    if error:
        lines.append(f"error: {error}")
    if changed_files:
        lines.append("changed files:")
        lines.extend(f"- {path}" for path in changed_files)
    else:
        lines.append("changed files: none")
    return "\n".join(lines)
