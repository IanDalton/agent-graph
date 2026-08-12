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

from backend import main
from backend.db import repository as repo
from backend.db.arcade_db import ArcadeClient, database_name_for_user
from backend.streaming import coalesce_frames, prepare_trace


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
# coalesce_frames
# --------------------------------------------------------------------------- #


def test_coalesce_merges_contiguous_orchestrator_thinking_deltas() -> None:
    frames = [
        {"type": "thinking", "delta": "Hel"},
        {"type": "thinking", "delta": "lo, "},
        {"type": "thinking", "delta": "world"},
    ]
    result = coalesce_frames(frames)
    assert result == [{"type": "thinking", "delta": "Hello, world"}]


def test_coalesce_thinking_then_text_never_merge() -> None:
    frames = [
        {"type": "thinking", "delta": "hmm"},
        {"type": "text", "delta": "answer"},
    ]
    result = coalesce_frames(frames)
    assert result == frames


def test_coalesce_same_type_different_instance_never_merges() -> None:
    frames = [
        {"type": "text", "delta": "a", "agent_id": "a1", "instance_id": "i1"},
        {"type": "text", "delta": "b", "agent_id": "a1", "instance_id": "i2"},
    ]
    result = coalesce_frames(frames)
    assert result == frames


def test_coalesce_tool_call_between_text_frames_prevents_merge() -> None:
    frames = [
        {"type": "text", "delta": "before"},
        {"type": "tool_call", "tool_name": "search_memory", "tool_call_id": "1", "args": {}},
        {"type": "text", "delta": "after"},
    ]
    result = coalesce_frames(frames)
    assert result == frames


def test_coalesce_preserves_order_with_mixed_frames() -> None:
    frames = [
        {"type": "text", "delta": "a"},
        {"type": "text", "delta": "b"},
        {"type": "tool_call", "tool_name": "x", "tool_call_id": "1", "args": {}},
        {"type": "tool_result", "tool_name": "x", "tool_call_id": "1", "content": "ok"},
        {"type": "thinking", "delta": "c"},
        {"type": "thinking", "delta": "d"},
        {"type": "final", "text": "done"},
    ]
    result = coalesce_frames(frames)
    assert result == [
        {"type": "text", "delta": "ab"},
        {"type": "tool_call", "tool_name": "x", "tool_call_id": "1", "args": {}},
        {"type": "tool_result", "tool_name": "x", "tool_call_id": "1", "content": "ok"},
        {"type": "thinking", "delta": "cd"},
        {"type": "final", "text": "done"},
    ]


def test_coalesce_merges_missing_delta_as_empty_string() -> None:
    frames = [
        {"type": "thinking"},
        {"type": "thinking", "delta": "x"},
    ]
    result = coalesce_frames(frames)
    assert result == [{"type": "thinking", "delta": "x"}]


def test_coalesce_does_not_mutate_input() -> None:
    frames = [
        {"type": "thinking", "delta": "a"},
        {"type": "thinking", "delta": "b"},
    ]
    original = [dict(f) for f in frames]
    coalesce_frames(frames)
    assert frames == original


def test_coalesce_merged_output_frame_is_new_dict_not_input_alias() -> None:
    frames = [
        {"type": "thinking", "delta": "a"},
        {"type": "thinking", "delta": "b"},
    ]
    result = coalesce_frames(frames)
    result[0]["delta"] = "mutated"
    assert frames[0]["delta"] == "a"


# --------------------------------------------------------------------------- #
# prepare_trace
# --------------------------------------------------------------------------- #


def test_prepare_trace_small_input_round_trips() -> None:
    frames = [
        {"type": "thinking", "delta": "thinking..."},
        {"type": "text", "delta": "hello"},
        {"type": "tool_call", "tool_name": "search_memory", "tool_call_id": "1", "args": {"q": "x"}},
        {"type": "tool_result", "tool_name": "search_memory", "tool_call_id": "1", "content": {"hits": []}},
        {"type": "final", "text": "hello"},
    ]
    json_str, envelope_truncated = prepare_trace(frames)
    envelope = json.loads(json_str)
    assert envelope["version"] == 1
    assert envelope["truncated"] is False
    assert envelope_truncated is False
    assert envelope["frames"] == frames


def test_prepare_trace_truncates_oversized_tool_result_content() -> None:
    big_content = "x" * 100
    frames = [{"type": "tool_result", "tool_name": "t", "tool_call_id": "1", "content": big_content}]
    json_str, envelope_truncated = prepare_trace(frames, tool_result_max_chars=10)
    envelope = json.loads(json_str)
    assert envelope["truncated"] is True
    assert envelope_truncated is True
    frame = envelope["frames"][0]
    assert frame["truncated"] is True
    assert frame["content"] == ("x" * 10) + "…[truncated]"


def test_prepare_trace_truncates_oversized_non_str_tool_result_content() -> None:
    frames = [{"type": "tool_result", "tool_name": "t", "tool_call_id": "1", "content": {"a": "y" * 100}}]
    json_str, envelope_truncated = prepare_trace(frames, tool_result_max_chars=10)
    envelope = json.loads(json_str)
    assert envelope_truncated is True
    frame = envelope["frames"][0]
    assert frame["truncated"] is True
    assert isinstance(frame["content"], str)
    assert frame["content"].endswith("…[truncated]")


def test_prepare_trace_truncates_oversized_delta() -> None:
    frames = [{"type": "text", "delta": "y" * 50}]
    json_str, envelope_truncated = prepare_trace(frames, delta_max_chars=5)
    envelope = json.loads(json_str)
    assert envelope_truncated is True
    frame = envelope["frames"][0]
    assert frame["truncated"] is True
    assert frame["delta"] == ("y" * 5) + "…[truncated]"


def test_prepare_trace_over_max_bytes_blanks_thinking_deltas_keeps_others() -> None:
    frames = [
        {"type": "thinking", "delta": "t" * 1000},
        {"type": "text", "delta": "keep me"},
        {"type": "tool_result", "tool_name": "t", "tool_call_id": "1", "content": "keep too"},
    ]
    json_str, envelope_truncated = prepare_trace(frames, max_bytes=50)
    envelope = json.loads(json_str)
    assert envelope["truncated"] is True
    assert envelope_truncated is True
    thinking_frame = next(f for f in envelope["frames"] if f["type"] == "thinking")
    assert thinking_frame["delta"] == ""
    assert thinking_frame["truncated"] is True
    text_frame = next(f for f in envelope["frames"] if f["type"] == "text")
    assert text_frame["delta"] == "keep me"
    tool_frame = next(f for f in envelope["frames"] if f["type"] == "tool_result")
    assert tool_frame["content"] == "keep too"


def test_prepare_trace_does_not_mutate_input_frames() -> None:
    frames = [
        {"type": "thinking", "delta": "a"},
        {"type": "tool_result", "tool_name": "t", "tool_call_id": "1", "content": "b" * 100},
    ]
    original = [dict(f) for f in frames]
    prepare_trace(frames, tool_result_max_chars=5)
    assert frames == original


def test_prepare_trace_env_overrides_respected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TURN_TRACE_DELTA_MAX_CHARS", "3")
    frames = [{"type": "text", "delta": "abcdef"}]
    json_str, envelope_truncated = prepare_trace(frames)
    envelope = json.loads(json_str)
    assert envelope_truncated is True
    assert envelope["frames"][0]["delta"] == "abc…[truncated]"


def test_prepare_trace_invalid_env_override_falls_back_to_keyword_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TURN_TRACE_DELTA_MAX_CHARS", "not-a-number")
    frames = [{"type": "text", "delta": "abcdef"}]
    json_str, envelope_truncated = prepare_trace(frames, delta_max_chars=1000)
    envelope = json.loads(json_str)
    assert envelope_truncated is False
    assert envelope["frames"][0]["delta"] == "abcdef"


# --------------------------------------------------------------------------- #
# stream_run wiring: turn_id minting, frame capture, best-effort persistence
# --------------------------------------------------------------------------- #


class StreamFakeDb:
    """Duck-typed ArcadeClient for a full ``stream_run`` pass: no real DB/network involved.

    Every query returns no rows (so the mode/history/skills/project lookups all fall back to their
    documented defaults) and every command is recorded but otherwise a no-op.
    """

    def __init__(self, **_kwargs: Any) -> None:
        self.commands: list[tuple[str, dict[str, Any]]] = []
        self.queries: list[tuple[str, dict[str, Any]]] = []

    async def __aenter__(self) -> "StreamFakeDb":
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None

    async def ensure_database(self) -> None:
        return None

    async def ensure_schema(self) -> None:
        return None

    async def command(self, sql: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        self.commands.append((sql, params or {}))
        if sql.strip().upper().startswith(("UPDATE", "DELETE")):
            return [{"count": 1}]
        return []

    async def query(self, sql: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        self.queries.append((sql, params or {}))
        return []


def _patch_stream_run(monkeypatch: pytest.MonkeyPatch, *, custom_output_text: str = "hello world"):
    """Wire ``main.stream_run`` to a fake DB + a scripted (tool-free) model.

    Returns the list of :class:`StreamFakeDb` instances ``main.ArcadeClient(...)`` produced (one
    per ``stream_run`` call) so tests can inspect what got written.
    """
    from pydantic_ai.models.test import TestModel

    created: list[StreamFakeDb] = []

    def _factory(**kwargs: Any) -> StreamFakeDb:
        db = StreamFakeDb(**kwargs)
        created.append(db)
        return db

    monkeypatch.setattr(main, "ArcadeClient", _factory)
    monkeypatch.setattr(
        main,
        "resolve_model",
        lambda *_a, **_kw: TestModel(call_tools=[], custom_output_text=custom_output_text),
    )
    return created


def _spy(monkeypatch: pytest.MonkeyPatch, obj: Any, name: str) -> list[tuple[tuple, dict]]:
    """Wrap ``obj.name`` (an async function) to record every call while still calling through."""
    calls: list[tuple[tuple, dict]] = []
    original = getattr(obj, name)

    async def _wrapper(*args: Any, **kwargs: Any) -> Any:
        calls.append((args, kwargs))
        return await original(*args, **kwargs)

    monkeypatch.setattr(obj, name, _wrapper)
    return calls


def test_stream_run_persists_trace_for_completed_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_stream_run(monkeypatch)
    trace_calls = _spy(monkeypatch, repo, "append_turn_trace")
    message_calls = _spy(monkeypatch, repo, "append_message")

    async def drive() -> list[dict[str, Any]]:
        return [item async for item in main.stream_run("hi", user_id="u", conversation_id="c1")]

    frames = asyncio.run(drive())

    assert any(f["type"] == "final" for f in frames)
    assert len(trace_calls) == 1
    args, _ = trace_calls[0]
    _db, conversation_id, turn_id, frames_json = args
    assert conversation_id == "c1"
    envelope = json.loads(frames_json)
    assert any(f.get("type") == "final" for f in envelope["frames"])

    # The assistant Message row persisted by the after-run hook carries the SAME turn_id that
    # append_turn_trace was called with, so get_messages can join the two.
    assistant_calls = [
        (a, kw) for a, kw in message_calls if len(a) > 3 and a[3] == "assistant"
    ]
    assert assistant_calls
    assert assistant_calls[0][1].get("turn_id") == turn_id


def test_stream_run_aborted_turn_does_not_persist_trace(monkeypatch: pytest.MonkeyPatch) -> None:
    """Closing the generator early (client abort) must not persist a partial trace."""
    _patch_stream_run(monkeypatch)
    trace_calls = _spy(monkeypatch, repo, "append_turn_trace")

    async def drive() -> None:
        agen = main.stream_run("hi", user_id="u", conversation_id="c1")
        try:
            first = await agen.__anext__()
            assert first["type"] in ("thinking", "text")
        finally:
            await agen.aclose()

    asyncio.run(drive())
    assert trace_calls == []


def test_stream_run_tolerates_trace_persistence_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """A raising append_turn_trace must not break or drop frames from the live stream."""
    _patch_stream_run(monkeypatch)

    async def _boom(*_a: Any, **_kw: Any) -> None:
        raise RuntimeError("db down")

    monkeypatch.setattr(repo, "append_turn_trace", _boom)

    async def drive() -> list[dict[str, Any]]:
        return [item async for item in main.stream_run("hi", user_id="u", conversation_id="c1")]

    frames = asyncio.run(drive())
    assert frames  # the stream still yielded its frames...
    assert frames[-1] == {"type": "final", "text": "hello world"}  # ...ending normally with `final`.


# --------------------------------------------------------------------------- #
# get_messages: attaching stored traces to assistant rows (pure helper)
# --------------------------------------------------------------------------- #


def test_attach_traces_attaches_to_matching_assistant_row() -> None:
    from backend.api import _attach_traces

    rows = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello", "turn_id": "t1"},
    ]
    traces = {"t1": [{"type": "final", "text": "hello"}]}
    result = _attach_traces(rows, traces)
    assert result[1]["trace"] == [{"type": "final", "text": "hello"}]
    assert "trace" not in result[0]
    assert traces == {}  # consumed


def test_attach_traces_only_attaches_to_last_assistant_row_of_a_turn() -> None:
    from backend.api import _attach_traces

    rows = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "partial", "turn_id": "t1"},
        {"role": "assistant", "content": "final answer", "turn_id": "t1"},
    ]
    traces = {"t1": [{"type": "final", "text": "final answer"}]}
    result = _attach_traces(rows, traces)
    assert "trace" not in result[1]
    assert result[2]["trace"] == [{"type": "final", "text": "final answer"}]


def test_attach_traces_leaves_rows_without_a_matching_turn_untouched() -> None:
    from backend.api import _attach_traces

    rows = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello", "turn_id": None},
        {"role": "assistant", "content": "hi again", "turn_id": "unknown-turn"},
    ]
    result = _attach_traces(rows, {})
    assert all("trace" not in row for row in result)


def test_attach_traces_handles_multiple_turns_independently() -> None:
    from backend.api import _attach_traces

    rows = [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1", "turn_id": "t1"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "a2", "turn_id": "t2"},
    ]
    traces = {"t1": [{"type": "final", "text": "a1"}], "t2": [{"type": "final", "text": "a2"}]}
    result = _attach_traces(rows, traces)
    assert result[1]["trace"] == [{"type": "final", "text": "a1"}]
    assert result[3]["trace"] == [{"type": "final", "text": "a2"}]
    assert traces == {}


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
