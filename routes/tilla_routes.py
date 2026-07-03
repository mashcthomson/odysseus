"""Read-only Tilla dashboard routes."""

from __future__ import annotations

import asyncio
import os
from html import escape
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse

from integrations.tilla_agent import client as tilla_client
from src.auth_helpers import effective_user


def _text(value: Any, default: str = "") -> str:
    if value is None:
        return default
    return str(value)


def _render_changed_files(run: dict[str, Any]) -> str:
    files = run.get("changed_files") or []
    if not files:
        return '<span class="muted">none</span>'
    items = "".join(f"<li>{escape(_text(path))}</li>" for path in files)
    return f"<ul>{items}</ul>"


def _render_runs_page(runs: list[dict[str, Any]]) -> str:
    rows = []
    for run in runs:
        run_id = _text(run.get("id") or run.get("run_id"), "unknown")
        prompt = _text(run.get("prompt"), "")
        status = _text(run.get("status"), "unknown")
        verify_rc = _text(run.get("verify_rc"), "not run")
        rows.append(
            "<tr>"
            f"<td><a href=\"/tilla/runs/{escape(run_id, quote=True)}\">{escape(run_id)}</a></td>"
            f"<td>{escape(status)}</td>"
            f"<td>{escape(prompt)}</td>"
            f"<td>{_render_changed_files(run)}</td>"
            f"<td>verify rc: {escape(verify_rc)}</td>"
            "</tr>"
        )
    body = "\n".join(rows) or (
        '<tr><td colspan="5" class="muted">No Tilla runs yet.</td></tr>'
    )
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Tilla Runs</title>
  <style>
    body {{ font-family: system-ui, sans-serif; margin: 24px; color: #202124; }}
    table {{ border-collapse: collapse; width: 100%; }}
    th, td {{ border-bottom: 1px solid #ddd; padding: 8px; text-align: left; vertical-align: top; }}
    th {{ font-size: 0.82rem; text-transform: uppercase; color: #5f6368; }}
    ul {{ margin: 0; padding-left: 18px; }}
    .muted {{ color: #6b7280; }}
  </style>
</head>
<body>
  <h1>Tilla Runs</h1>
  <table>
    <thead>
      <tr><th>Run</th><th>Status</th><th>Prompt</th><th>Changed files</th><th>Verify</th></tr>
    </thead>
    <tbody>{body}</tbody>
  </table>
</body>
</html>"""


def _render_log_page(run: dict[str, Any], run_id: str) -> str:
    status = _text(run.get("status"), "unknown")
    lines = run.get("log_tail") or run.get("logs") or []
    if isinstance(lines, str):
        lines = lines.splitlines()
    log_text = "\n".join(_text(line) for line in lines) or "No log lines returned."
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Tilla Run {escape(run_id)}</title>
  <style>
    body {{ font-family: system-ui, sans-serif; margin: 24px; color: #202124; }}
    pre {{ background: #f6f8fa; border: 1px solid #d0d7de; padding: 12px; overflow: auto; }}
    .muted {{ color: #6b7280; }}
  </style>
</head>
<body>
  <p><a href="/tilla">Tilla Runs</a></p>
  <h1>Tilla Run {escape(run_id)}</h1>
  <p class="muted">status: {escape(status)}</p>
  <pre>{escape(log_text)}</pre>
</body>
</html>"""


def setup_tilla_routes() -> APIRouter:
    router = APIRouter(tags=["tilla"])

    @router.get("/tilla", response_class=HTMLResponse)
    async def tilla_runs_dashboard(request: Request) -> HTMLResponse:
        owner = effective_user(request)
        if owner in (None, "", "anonymous") and os.getenv("AUTH_ENABLED", "true").lower() != "false":
            raise HTTPException(status_code=401, detail="Not authenticated")
        try:
            client = tilla_client.TillaClient.from_env()
            runs = await asyncio.to_thread(client.list_runs)
        except tilla_client.TillaClientError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return HTMLResponse(_render_runs_page(runs))

    @router.get("/tilla/runs/{run_id}", response_class=HTMLResponse)
    async def tilla_run_log_tail(request: Request, run_id: str) -> HTMLResponse:
        owner = effective_user(request)
        if owner in (None, "", "anonymous") and os.getenv("AUTH_ENABLED", "true").lower() != "false":
            raise HTTPException(status_code=401, detail="Not authenticated")
        try:
            client = tilla_client.TillaClient.from_env()
            run = await asyncio.to_thread(client.get_run, run_id)
        except tilla_client.TillaClientError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return HTMLResponse(_render_log_page(run, run_id))

    return router
