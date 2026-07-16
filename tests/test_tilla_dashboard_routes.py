from __future__ import annotations

from fastapi import Request
from fastapi import FastAPI
from fastapi.testclient import TestClient

from integrations.tilla_agent import client as tilla_client
from routes.tilla_routes import setup_tilla_routes


def _authed_app() -> FastAPI:
    app = FastAPI()

    @app.middleware("http")
    async def _set_user(request: Request, call_next):
        request.state.current_user = "alice"
        return await call_next(request)

    app.include_router(setup_tilla_routes())
    return app


def test_tilla_runs_dashboard_lists_recent_runs(monkeypatch):
    class FakeTillaClient:
        def list_runs(self):
            return [
                {
                    "id": "run-1",
                    "status": "done",
                    "prompt": "fix failing tests",
                    "changed_files": ["app.py", "tests/test_app.py"],
                    "verify_rc": 0,
                },
                {
                    "id": "run-2",
                    "status": "running",
                    "prompt": "write docs",
                    "changed_files": [],
                    "verify_rc": None,
                },
            ]

    monkeypatch.setattr(tilla_client.TillaClient, "from_env", lambda: FakeTillaClient())

    response = TestClient(_authed_app()).get("/tilla")

    assert response.status_code == 200
    assert "Tilla Runs" in response.text
    assert "fix failing tests" in response.text
    assert "done" in response.text
    assert "app.py" in response.text
    assert "tests/test_app.py" in response.text
    assert "verify rc: 0" in response.text
    assert 'href="/tilla/runs/run-1"' in response.text
    assert "write docs" in response.text


def test_tilla_run_log_tail_uses_run_detail(monkeypatch):
    class FakeTillaClient:
        def get_run(self, run_id):
            assert run_id == "run-1"
            return {
                "id": "run-1",
                "status": "done",
                "log_tail": ["line one", "line <two>"],
            }

    monkeypatch.setattr(tilla_client.TillaClient, "from_env", lambda: FakeTillaClient())

    response = TestClient(_authed_app()).get("/tilla/runs/run-1")

    assert response.status_code == 200
    assert "Tilla Run run-1" in response.text
    assert "line one" in response.text
    assert "line &lt;two&gt;" in response.text


def test_tilla_dashboard_returns_503_when_serve_is_down(monkeypatch):
    """Connection failures from the bridge client must hit the 503 handler."""

    def refuse(url, **kwargs):
        raise tilla_client.httpx.ConnectError("connection refused")

    monkeypatch.setattr(tilla_client.httpx, "get", refuse)
    monkeypatch.setattr(
        tilla_client.TillaClient,
        "from_env",
        lambda: tilla_client.TillaClient(
            base_url="http://127.0.0.1:59999", token="x", timeout=0.2
        ),
    )

    client = TestClient(_authed_app(), raise_server_exceptions=False)

    assert client.get("/tilla").status_code == 503
    assert client.get("/tilla/runs/run-1").status_code == 503


def test_tilla_dashboard_rejects_unauthenticated_when_auth_enabled(monkeypatch):
    monkeypatch.setenv("AUTH_ENABLED", "true")

    class FakeTillaClient:
        def list_runs(self):
            return []

    monkeypatch.setattr(tilla_client.TillaClient, "from_env", lambda: FakeTillaClient())

    app = FastAPI()
    app.include_router(setup_tilla_routes())
    response = TestClient(app).get("/tilla")

    assert response.status_code == 401
    assert response.json()["detail"] == "Not authenticated"
