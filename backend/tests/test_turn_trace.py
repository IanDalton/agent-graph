"""Tests for TurnTrace persistence (per-turn stream trace storage).

Fast unit tests use a recording fake client and need no database. The round-trip and cascade
tests talk to a running ArcadeDB and are skipped automatically when the server is unreachable
(start it with ``docker compose up -d arcadedb``).
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest

from backend.db import repository as repo
from backend.db.arcade_db import ArcadeClient, database_name_for_user


class FakeDb:
    """Duck-typed ArcadeClient: records commands, returns canned query rows (same for every query)."""

    def __init__(self, *, rows: list[dict[str, Any]] | None = None, affected: int = 1) -> None:
        self.commands: list[tuple[str, dict[str, Any]]] = []
        self.queries: list[tuple[str, dict[str, Any]]] = []
        self._rows = rows or []
        self._affected = affected

    async def command(self, sql: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        self.commands.append((sql, params or {}))
        if sql.strip().upper().startswith(("UPDATE", "DELETE")):
            return [{"count": self._affected}]
        return []

    async def query(self, sql: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        self.queries.append((sql, params or {}))
        return self._rows


# --------------------------------------------------------------------------- #
# Unit tests (no database)
# --------------------------------------------------------------------------- #


def test_append_turn_trace_creates_vertex_and_edge() -> None:
    db = FakeDb()
    asyncio.run(repo.append_turn_trace(db, "c1", "t1", json.dumps({"version": 1, "truncated": False, "frames": []})))
    creates = [s for s, _ in db.commands if s.startswith("CREATE VERTEX TurnTrace")]
    edges = [s for s, _ in db.commands if s.startswith("CREATE EDGE HAS_TURN_TRACE")]
    assert len(creates) == 1
    assert len(edges) == 1
    # SET clause carries all five properties.
    sql, params = db.commands[0]
    assert "trace_id" in sql and "conversation_id" in sql and "turn_id" in sql
    assert "frames" in sql and "created_at" in sql
    assert params["cid"] == "c1"
    assert params["turnid"] == "t1"


def test_get_turn_traces_skips_corrupt_and_malformed_rows() -> None:
    rows = [
        {"turn_id": "good", "frames": json.dumps({"version": 1, "truncated": False, "frames": [{"type": "text"}]})},
        {"turn_id": "corrupt", "frames": "not-json{{"},
        {"turn_id": "not-a-dict", "frames": json.dumps([1, 2, 3])},
        {"turn_id": "no-frames-key", "frames": json.dumps({"version": 1})},
        {"turn_id": None, "frames": json.dumps({"version": 1, "frames": []})},
        {"turn_id": "", "frames": json.dumps({"version": 1, "frames": []})},
    ]
    db = FakeDb(rows=rows)
    result = asyncio.run(repo.get_turn_traces(db, "c1"))
    assert result == {"good": [{"type": "text"}]}


def test_get_turn_traces_empty_when_no_rows() -> None:
    db = FakeDb(rows=[])
    result = asyncio.run(repo.get_turn_traces(db, "c1"))
    assert result == {}


def test_append_message_with_turn_id_sets_column() -> None:
    db = FakeDb()
    asyncio.run(repo.append_message(db, "u", "c1", "assistant", "hi", turn_id="t1"))
    sql, params = db.commands[0]
    assert "turn_id = :tid" in sql
    assert params["tid"] == "t1"


def test_append_message_without_turn_id_omits_column() -> None:
    db = FakeDb()
    asyncio.run(repo.append_message(db, "u", "c1", "assistant", "hi"))
    sql, _ = db.commands[0]
    assert "turn_id" not in sql


def test_get_recent_messages_selects_turn_id_column() -> None:
    db = FakeDb(rows=[{"role": "assistant", "content": "hi", "created_at": "t", "turn_id": "t1"}])
    result = asyncio.run(repo.get_recent_messages(db, "c1"))
    assert result[0]["turn_id"] == "t1"
    sql, _ = db.queries[0]
    assert "turn_id" in sql


def test_delete_conversation_cascades_turn_trace() -> None:
    db = FakeDb(affected=1)
    asyncio.run(repo.delete_conversation(db, "u", "c1"))
    deleted = [s for s, _ in db.commands if s.startswith("DELETE VERTEX")]
    assert any("FROM TurnTrace" in s for s in deleted)


# --------------------------------------------------------------------------- #
# Integration tests (require a running ArcadeDB)
# --------------------------------------------------------------------------- #
def _db_reachable() -> bool:
    try:
        return httpx.get("http://localhost:2480/api/v1/ready", timeout=1).status_code in (200, 204)
    except Exception:
        return False


@pytest.mark.skipif(not _db_reachable(), reason="ArcadeDB not running on localhost:2480")
def test_turn_trace_roundtrip_integration() -> None:
    """append_turn_trace then get_turn_traces returns the frames list keyed by turn_id."""
    db_name = database_name_for_user("itest-turntrace-user", base="AgentMemoryTest")

    async def main():
        async with ArcadeClient(database=db_name) as db:
            try:
                await db.ensure_database()
                await db.ensure_schema()
                cid = "itest-turntrace-conv"
                await repo.create_conversation(db, "itest-turntrace-user", cid)

                envelope = json.dumps(
                    {"version": 1, "truncated": False, "frames": [{"type": "text", "content": "hi"}]}
                )
                await repo.append_turn_trace(db, cid, "turn-1", envelope)
                traces = await repo.get_turn_traces(db, cid)
                assert traces == {"turn-1": [{"type": "text", "content": "hi"}]}
            finally:
                await db._server_command(f"drop database {db_name}")

    asyncio.run(main())


@pytest.mark.skipif(not _db_reachable(), reason="ArcadeDB not running on localhost:2480")
def test_turn_trace_corrupt_blob_skipped_integration() -> None:
    """A TurnTrace row with invalid JSON frames is skipped by get_turn_traces, not raised."""
    db_name = database_name_for_user("itest-turntrace-corrupt-user", base="AgentMemoryTest")

    async def main():
        async with ArcadeClient(database=db_name) as db:
            try:
                await db.ensure_database()
                await db.ensure_schema()
                cid = "itest-turntrace-corrupt-conv"
                await repo.create_conversation(db, "itest-turntrace-corrupt-user", cid)

                # Insert a corrupt row directly (bypassing append_turn_trace's well-formed JSON).
                await db.command(
                    "CREATE VERTEX TurnTrace SET trace_id = :tid, conversation_id = :cid, "
                    "turn_id = :turnid, frames = :frames, created_at = :ts",
                    {
                        "tid": "bad-trace",
                        "cid": cid,
                        "turnid": "bad-turn",
                        "frames": "not valid json{{{",
                        "ts": "2026-01-01T00:00:00+00:00",
                    },
                )
                traces = await repo.get_turn_traces(db, cid)
                assert traces == {}
            finally:
                await db._server_command(f"drop database {db_name}")

    asyncio.run(main())


@pytest.mark.skipif(not _db_reachable(), reason="ArcadeDB not running on localhost:2480")
def test_delete_conversation_removes_turn_traces_integration() -> None:
    """delete_conversation removes TurnTrace rows for that conversation."""
    db_name = database_name_for_user("itest-turntrace-del-user", base="AgentMemoryTest")

    async def main():
        async with ArcadeClient(database=db_name) as db:
            try:
                await db.ensure_database()
                await db.ensure_schema()
                cid = "itest-turntrace-del-conv"
                await repo.create_conversation(db, "itest-turntrace-del-user", cid)
                envelope = json.dumps({"version": 1, "truncated": False, "frames": []})
                await repo.append_turn_trace(db, cid, "turn-1", envelope)

                await repo.delete_conversation(db, "itest-turntrace-del-user", cid)

                rows = await db.query(
                    "SELECT count(*) AS n FROM TurnTrace WHERE conversation_id = :cid", {"cid": cid}
                )
                assert rows[0]["n"] == 0
            finally:
                await db._server_command(f"drop database {db_name}")

    asyncio.run(main())


@pytest.mark.skipif(not _db_reachable(), reason="ArcadeDB not running on localhost:2480")
def test_append_message_with_turn_id_integration() -> None:
    """append_message with turn_id -> get_recent_messages returns it."""
    db_name = database_name_for_user("itest-turntrace-msg-user", base="AgentMemoryTest")

    async def main():
        async with ArcadeClient(database=db_name) as db:
            try:
                await db.ensure_database()
                await db.ensure_schema()
                cid = "itest-turntrace-msg-conv"
                await repo.create_conversation(db, "itest-turntrace-msg-user", cid)
                await repo.append_message(
                    db, "itest-turntrace-msg-user", cid, "assistant", "hello", turn_id="turn-abc"
                )
                msgs = await repo.get_recent_messages(db, cid)
                assert any(m.get("turn_id") == "turn-abc" for m in msgs)
            finally:
                await db._server_command(f"drop database {db_name}")

    asyncio.run(main())
