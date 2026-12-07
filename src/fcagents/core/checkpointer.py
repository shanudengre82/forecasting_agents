"""LangGraph checkpointer factory: MemorySaver by default, opt-in SqliteSaver via FCAGENTS_CHECKPOINT_DB."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import MemorySaver

_MEMORY_SAVER: MemorySaver | None = None
_SQLITE_CACHE: dict[str, tuple[sqlite3.Connection, Any]] = {}


def checkpoint_db_path() -> str | None:
    """Return configured SQLite checkpoint DB path from ``FCAGENTS_CHECKPOINT_DB``, or None for in-memory."""
    raw = os.environ.get("FCAGENTS_CHECKPOINT_DB", "").strip()
    return raw or None


def get_checkpointer(db_path: str | None = None):
    """Return a LangGraph checkpointer (``MemorySaver`` by default, or ``SqliteSaver`` when configured)."""
    target = (db_path or "").strip() or checkpoint_db_path()
    if not target:
        global _MEMORY_SAVER
        if _MEMORY_SAVER is None:
            _MEMORY_SAVER = MemorySaver()
        return _MEMORY_SAVER

    resolved = str(Path(target).expanduser().resolve())
    if resolved not in _SQLITE_CACHE:
        from langgraph.checkpoint.sqlite import SqliteSaver

        Path(resolved).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(resolved, check_same_thread=False)
        saver = SqliteSaver(conn)
        saver.setup()
        _SQLITE_CACHE[resolved] = (conn, saver)
    return _SQLITE_CACHE[resolved][1]


def reset_checkpointer() -> None:
    """Reset cached checkpointers and close SQLite connections (used in tests)."""
    global _MEMORY_SAVER
    _MEMORY_SAVER = None
    for conn, _saver in _SQLITE_CACHE.values():
        try:
            conn.close()
        except Exception:
            pass
    _SQLITE_CACHE.clear()
