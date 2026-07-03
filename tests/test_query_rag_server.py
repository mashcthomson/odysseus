import asyncio
import json

import pytest

pytest.importorskip("mcp")

import mcp_servers.query_rag_server as qrs


class _Rag:
    def __init__(self, results):
        self.results = results
        self.calls = []

    def search(self, query, k=5, owner=None):
        self.calls.append({"query": query, "k": k, "owner": owner})
        return self.results


class _LegacyRag:
    def __init__(self, results):
        self.results = results
        self.calls = []

    def search(self, query, k=5):
        self.calls.append({"query": query, "k": k})
        return self.results


class _Docs:
    def __init__(self, index):
        self.index = index


def _install(monkeypatch, rag=None, docs=None):
    monkeypatch.setattr(qrs, "_ensure_init", lambda: None)
    monkeypatch.setattr(qrs, "_rag_manager", rag)
    monkeypatch.setattr(qrs, "_personal_docs_manager", docs)


def test_list_tools_exposes_only_query_rag():
    tools = asyncio.run(qrs.list_tools())

    assert [tool.name for tool in tools] == ["query_rag"]


def test_query_rag_formats_owner_scoped_vector_results(monkeypatch):
    rag = _Rag(
        [
            {
                "document": "Hermes is the loop.",
                "metadata": {"source": "/docs/product.md"},
                "similarity": 0.91,
            }
        ]
    )
    _install(monkeypatch, rag=rag)

    results = qrs.query_rag(" hermes ", max_results="2", owner="alice")

    assert rag.calls == [{"query": "hermes", "k": 2, "owner": "alice"}]
    assert results == [
        {
            "source": "/docs/product.md",
            "excerpt": "Hermes is the loop.",
            "similarity": 0.91,
        }
    ]


def test_query_rag_uses_keyword_fallback_with_owner_filter(monkeypatch):
    _install(
        monkeypatch,
        rag=_Rag([]),
        docs=_Docs(
            [
                {
                    "name": "alice.md",
                    "owner": "alice",
                    "chunks": ["Tilla routes local tasks through Hermes."],
                },
                {
                    "name": "bob.md",
                    "owner": "bob",
                    "chunks": ["Tilla private Bob note."],
                },
            ]
        ),
    )

    results = qrs.query_rag("Tilla Hermes", owner="alice")

    assert results == [
        {
            "source": "alice.md",
            "excerpt": "Tilla routes local tasks through Hermes.",
            "similarity": 0.0,
        }
    ]


def test_owner_scope_does_not_call_legacy_unscoped_vector_search(monkeypatch):
    rag = _LegacyRag(
        [
            {
                "document": "Should not leak.",
                "metadata": {"source": "/legacy.md"},
                "similarity": 0.5,
            }
        ]
    )
    _install(monkeypatch, rag=rag, docs=_Docs([]))

    assert qrs.query_rag("secret", owner="alice") == []
    assert rag.calls == []


def test_owner_scoped_runtime_error_returns_empty(monkeypatch):
    class _ExplodingRag:
        def search(self, query, k=5, owner=None):  # noqa: ARG002
            raise RuntimeError("boom")

    _install(monkeypatch, rag=_ExplodingRag(), docs=_Docs([]))

    assert qrs.query_rag("secret", owner="alice") == []


def test_call_tool_returns_json_result(monkeypatch):
    _install(
        monkeypatch,
        rag=_Rag(
            [
                {
                    "document": "Result text",
                    "metadata": {"source": "source.md"},
                    "similarity": "0.7",
                }
            ]
        ),
    )

    out = asyncio.run(qrs.call_tool("query_rag", {"query": "result"}))

    assert json.loads(out[0].text) == [
        {"source": "source.md", "excerpt": "Result text", "similarity": 0.7}
    ]
