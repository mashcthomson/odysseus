from __future__ import annotations

import sys
import types

import pytest

from integrations.tilla_agent import client as tilla_client
from src.chat_handler import ChatHandler


def test_parse_tilla_command_requires_slash_prefix():
    assert tilla_client.parse_tilla_command("/tilla fix the tests") == "fix the tests"
    assert tilla_client.parse_tilla_command("  /tilla   fix spacing  ") == "fix spacing"
    assert tilla_client.parse_tilla_command("/tilla") == ""
    assert tilla_client.parse_tilla_command("/tillamook nope") is None
    assert tilla_client.parse_tilla_command("please /tilla nope") is None


def test_client_posts_and_polls_with_bearer_auth(monkeypatch):
    calls = []

    def fake_post(url, *, headers, json, timeout):
        calls.append(("POST", url, headers, json, timeout))
        return tilla_client.httpx.Response(
            200,
            json={"run_id": "serve-1"},
            request=tilla_client.httpx.Request("POST", url),
        )

    def fake_get(url, *, headers, timeout):
        calls.append(("GET", url, headers, None, timeout))
        return tilla_client.httpx.Response(
            200,
            json={
                "id": "serve-1",
                "status": "done",
                "rc": 0,
                "verify_rc": 0,
                "summary": "ok",
                "changed_files": ["answer.txt"],
            },
            request=tilla_client.httpx.Request("GET", url),
        )

    monkeypatch.setattr(tilla_client.httpx, "post", fake_post)
    monkeypatch.setattr(tilla_client.httpx, "get", fake_get)

    client = tilla_client.TillaClient(
        base_url="http://127.0.0.1:8377",
        token="secret",
        timeout=3.0,
    )
    reply = tilla_client.run_tilla_command(
        "write answer",
        client=client,
        timeout=1.0,
        poll_interval=0.0,
    )

    assert calls == [
        (
            "POST",
            "http://127.0.0.1:8377/runs",
            {"Authorization": "Bearer secret"},
            {"prompt": "write answer"},
            3.0,
        ),
        (
            "GET",
            "http://127.0.0.1:8377/runs/serve-1",
            {"Authorization": "Bearer secret"},
            None,
            3.0,
        ),
    ]
    assert "Tilla run serve-1: done" in reply
    assert "changed files:\n- answer.txt" in reply


def test_client_wraps_connection_errors_as_client_error(monkeypatch):
    """Serve-down must surface as TillaClientError, not raw httpx errors.

    tilla_routes maps TillaClientError to a 503; a bare httpx.ConnectError
    would escape as an unhandled 500 for the most common bridge state.
    """

    def refuse(url, **kwargs):
        raise tilla_client.httpx.ConnectError("connection refused")

    monkeypatch.setattr(tilla_client.httpx, "get", refuse)
    monkeypatch.setattr(tilla_client.httpx, "post", refuse)

    client = tilla_client.TillaClient(
        base_url="http://127.0.0.1:59999",
        token="x",
        timeout=0.2,
    )

    with pytest.raises(tilla_client.TillaClientError, match="unreachable"):
        client.list_runs()
    with pytest.raises(tilla_client.TillaClientError, match="unreachable"):
        client.post_run("write answer")
    with pytest.raises(tilla_client.TillaClientError, match="unreachable"):
        client.get_run("serve-1")


@pytest.mark.asyncio
async def test_chat_handler_tilla_command_records_reply(monkeypatch):
    saved = {"count": 0}

    class Session:
        id = "session-1"

        def __init__(self):
            self.messages = []

        def add_message(self, message):
            self.messages.append((message.role, message.content))

    class SessionManager:
        def save_sessions(self):
            saved["count"] += 1

    monkeypatch.setattr(
        tilla_client,
        "run_tilla_command",
        lambda task: f"ran {task}",
    )
    monkeypatch.setattr(
        "src.chat_handler.run_tilla_command",
        lambda task: f"ran {task}",
    )
    database = types.ModuleType("src.database")
    database.update_session_last_accessed = lambda session_id: saved.update(last=session_id)
    monkeypatch.setitem(sys.modules, "src.database", database)

    handler = ChatHandler(
        session_manager=SessionManager(),
        memory_manager=None,
        chat_processor=None,
        research_handler=None,
        preset_manager=None,
        upload_handler=None,
    )
    session = Session()

    response = await handler.handle_tilla_command(session, "/tilla write a file")

    assert response == "ran write a file"
    assert session.messages == [
        ("user", "/tilla write a file"),
        ("assistant", "ran write a file"),
    ]
    assert saved == {"count": 1, "last": "session-1"}
