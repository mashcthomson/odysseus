"""
Read-only MCP server exposing a single query_rag tool.

On first use, lazy RAG initialization may create a local persist directory.
"""

import asyncio
import json
import re
import sys
from pathlib import Path
from typing import Any

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

server = Server("query_rag")

_rag_manager = None
_personal_docs_manager = None
_initialized = False


def _ensure_init() -> None:
    """Lazy-init RAG managers on first use."""
    global _rag_manager, _personal_docs_manager, _initialized
    if _initialized:
        return
    _initialized = True

    try:
        from src.rag_singleton import get_rag_manager

        _rag_manager = get_rag_manager()
    except Exception:
        _rag_manager = None

    try:
        from src.constants import PERSONAL_DIR
        from src.personal_docs import PersonalDocsManager

        _personal_docs_manager = PersonalDocsManager(PERSONAL_DIR, _rag_manager)
    except Exception:
        _personal_docs_manager = None


def _coerce_limit(value: Any) -> int:
    try:
        limit = int(value)
    except (TypeError, ValueError):
        limit = 5
    return max(1, min(limit, 25))


def _clean_query(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _clean_owner(value: Any) -> str | None:
    if value is None:
        return None
    owner = value.strip() if isinstance(value, str) else ""
    return owner or None


def _result_source(result: dict[str, Any]) -> str:
    metadata = result.get("metadata") if isinstance(result.get("metadata"), dict) else {}
    source = metadata.get("source") or result.get("source") or metadata.get("path") or ""
    return str(source)


def _result_excerpt(result: dict[str, Any]) -> str:
    document = result.get("document") or result.get("text") or result.get("excerpt") or ""
    return str(document)


def _result_similarity(result: dict[str, Any]) -> float:
    value = result.get("similarity", result.get("score", 0.0))
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _format_vector_results(results: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    formatted = [
        {
            "source": _result_source(result),
            "excerpt": _result_excerpt(result),
            "similarity": _result_similarity(result),
        }
        for result in results
        if isinstance(result, dict) and _result_excerpt(result)
    ]
    return formatted[:limit]


def _owner_matches(entry: dict[str, Any], owner: str | None) -> bool:
    if owner is None:
        return True
    entry_owner = entry.get("owner")
    if entry_owner is None and isinstance(entry.get("metadata"), dict):
        entry_owner = entry["metadata"].get("owner")
    return str(entry_owner) == owner


def _keyword_search(query: str, limit: int, owner: str | None) -> list[dict[str, Any]]:
    if not _personal_docs_manager:
        return []
    index = getattr(_personal_docs_manager, "index", None) or []
    visible_index = [entry for entry in index if isinstance(entry, dict) and _owner_matches(entry, owner)]
    if not visible_index:
        return []

    from src.personal_docs import retrieve_personal_keyword

    rows = retrieve_personal_keyword(visible_index, query, limit)
    return [_format_keyword_row(row) for row in rows if isinstance(row, str)]


def _format_keyword_row(row: str) -> dict[str, Any]:
    match = re.match(r"^\[(?P<source>.+?) :: .+?\]\n(?P<excerpt>.*)$", row, flags=re.DOTALL)
    if not match:
        return {"source": "", "excerpt": row, "similarity": 0.0}
    return {
        "source": match.group("source"),
        "excerpt": match.group("excerpt"),
        "similarity": 0.0,
    }


def query_rag(query: str, max_results: int = 5, owner: str | None = None) -> list[dict[str, Any]]:
    """Return read-only RAG results as source/excerpt/similarity dictionaries."""
    _ensure_init()
    clean_query = _clean_query(query)
    limit = _coerce_limit(max_results)
    clean_owner = _clean_owner(owner)
    if not clean_query:
        return []

    if _rag_manager:
        try:
            vector_results = _rag_manager.search(clean_query, k=limit, owner=clean_owner)
        except TypeError:
            if clean_owner:
                vector_results = []
            else:
                try:
                    vector_results = _rag_manager.search(clean_query, limit)
                except Exception:
                    vector_results = []
        except Exception:
            vector_results = []
        if vector_results:
            return _format_vector_results(vector_results, limit)

    try:
        return _keyword_search(clean_query, limit, clean_owner)
    except Exception:
        return []


@server.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="query_rag",
            description="Search indexed personal documents. Read-only.",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "max_results": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 25,
                        "default": 5,
                        "description": "Maximum number of results to return",
                    },
                    "owner": {"type": "string", "description": "Optional owner scope"},
                },
                "required": ["query"],
            },
        )
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    if name != "query_rag":
        return [TextContent(type="text", text=f"Unknown tool: {name}")]
    args = arguments if isinstance(arguments, dict) else {}
    results = query_rag(
        args.get("query", ""),
        max_results=args.get("max_results", 5),
        owner=args.get("owner"),
    )
    return [TextContent(type="text", text=json.dumps(results, ensure_ascii=True))]


async def run() -> None:
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(run())
