"""Shared streaming helpers: map Pydantic AI events to the stable stream-frame vocabulary.

The orchestrator loop (``main.stream_run``'s ``_emit_parent``) and the delegated-run loop
(``subagent.run_subagent``) map the same Pydantic AI event cascade to the same frame dicts;
this module holds that mapping once, parameterized for each site's differences (tool_call_id
namespacing, call-args tracking, document-frame emission vs. collection). It also owns the
small helpers both sides of the document pipeline share (:func:`tool_call_payload`,
:func:`iter_result_documents`).

A **leaf by design**: it may import only other leaves (reasoning_split / serialization), never
the capability modules — ``skill_use_frame`` is passed in by callers so this module can be
imported by :mod:`backend.skills.skill_capability` without a cycle.
"""

from __future__ import annotations

import json
import os
from typing import Any, Callable, Iterator

from pydantic_ai.messages import (
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ThinkingPartDelta,
)

from backend.reasoning_split import ReasoningSplitter
from backend.serialization import _jsonable


def tool_call_payload(args: Any) -> dict[str, Any]:
    """Unwrap a tool call's argument dict, whichever shape Pydantic AI produced.

    Handles both the flat ``{"name": ...}`` and the nested ``{"args": {"name": ...}}`` forms
    (tools taking a single Pydantic model get their fields nested under the ``args`` parameter).
    A non-dict value degrades to ``{}`` — callers treat missing keys as "not present".
    """
    data = args if isinstance(args, dict) else {}
    inner = data.get("args")
    return inner if isinstance(inner, dict) else data


def map_stream_event(
    event: Any,
    *,
    splitter: ReasoningSplitter,
    emit: Callable[[dict[str, Any]], None],
    route: Callable[[str, str], None],
    skill_frame: Callable[[str | None, Any], dict[str, Any] | None] | None = None,
    tool_call_id: Callable[[Any], Any] = lambda i: i,
    on_tool_call: Callable[[Any], None] | None = None,
    on_tool_result: Callable[[Any], None] | None = None,
) -> None:
    """Map one Pydantic AI stream event to the stable frame vocabulary.

    - ``FunctionToolCallEvent``/``FunctionToolResultEvent`` become ``tool_call``/``tool_result``
      frames via ``emit``; ids pass through ``tool_call_id`` so a sub-agent can namespace them
      per instance while the orchestrator keeps them bare.
    - Text/thinking parts (unwrapped from ``PartStartEvent``/``PartDeltaEvent``) are repaired by
      ``splitter`` (leaked ``<think>`` tags) and routed to ``route(channel, delta)``.
    - ``skill_frame`` is :func:`skill_capability.skill_use_frame`, passed in to keep this module
      a leaf; it emits the "Using skill X" frame right after a load_skill/save_skill tool_call.
    - ``on_tool_call(part)`` / ``on_tool_result(part)`` are per-site extensions: the orchestrator
      tracks call args and emits document frames; the sub-agent loop needs neither (its documents
      ride back on the report instead).
    """
    if isinstance(event, FunctionToolCallEvent):
        if on_tool_call is not None:
            on_tool_call(event.part)
        args = _jsonable(event.part.args)
        emit({
            "type": "tool_call",
            "tool_name": event.part.tool_name,
            "tool_call_id": tool_call_id(event.part.tool_call_id),
            "args": args,
        })
        if skill_frame is not None:
            frame = skill_frame(event.part.tool_name, args)
            if frame is not None:
                emit(frame)
        return
    if isinstance(event, FunctionToolResultEvent):
        part = event.part
        emit({
            "type": "tool_result",
            "tool_name": getattr(part, "tool_name", None),
            "tool_call_id": tool_call_id(getattr(part, "tool_call_id", None)),
            "content": _jsonable(getattr(part, "content", None)),
        })
        if on_tool_result is not None:
            on_tool_result(part)
        return

    node = event
    if isinstance(event, PartStartEvent):
        node = event.part
    elif isinstance(event, PartDeltaEvent):
        node = event.delta

    if isinstance(node, ThinkingPartDelta):
        if node.content_delta:
            for channel, text in splitter.feed_thinking(node.content_delta):
                route(channel, text)
    elif isinstance(node, TextPart):
        for channel, text in splitter.feed_text(node.content):
            route(channel, text)
    elif isinstance(node, TextPartDelta):
        for channel, text in splitter.feed_text(node.content_delta):
            route(channel, text)


def flush_splitter(splitter: ReasoningSplitter, route: Callable[[str, str], None]) -> None:
    """Release any partial-tag tail the splitter held back at the very end of a stream."""
    for channel, text in splitter.flush():
        route(channel, text)


def created_document_frame(info: Any) -> dict[str, Any] | None:
    """A ``created`` document frame from a DocumentInfo-shaped value (model or dict), or None."""
    get = info.get if isinstance(info, dict) else lambda k: getattr(info, k, None)
    document_id = get("document_id")
    if not document_id:
        return None
    return {
        "type": "document",
        "action": "created",
        "document_id": str(document_id),
        "title": str(get("title") or ""),
        "mime_type": str(get("mime_type") or "text/markdown"),
    }


def _documents_of(value: Any) -> list[Any]:
    """The ``documents`` list of a result (model or dict), or ``[]``."""
    docs = value.get("documents") if isinstance(value, dict) else getattr(value, "documents", None)
    return list(docs or [])


_TRUNCATION_MARKER = "…[truncated]"


def coalesce_frames(frames: list[dict]) -> list[dict]:
    """Merge contiguous ``thinking``/``text`` frames from the same producing instance.

    Single pass, order preserved. The input list and its dicts are never mutated: the result is
    a new list, and any merged frame is a new dict (unmerged frames pass through untouched).

    A frame merges into the previous *output* frame iff both share the same ``type`` and that
    type is ``"thinking"`` or ``"text"``, and their ``(agent_id, instance_id)`` pairs match — the
    same rule the frontend uses to coalesce streamed deltas into one UI step, so storage-side
    coalescing stays lossless with respect to the reduced UI state. Merging concatenates
    ``delta`` strings (a missing ``delta`` counts as ``""``) and keeps the first frame's other
    keys. A ``thinking``/``text`` pair never merges with each other, same-type frames from
    different instances never merge, and any intervening non-mergeable frame (e.g. a tool_call)
    breaks contiguity.
    """
    result: list[dict] = []
    for frame in frames:
        if result:
            prev = result[-1]
            ftype = frame.get("type")
            if (
                ftype in ("thinking", "text")
                and ftype == prev.get("type")
                and (frame.get("agent_id"), frame.get("instance_id"))
                == (prev.get("agent_id"), prev.get("instance_id"))
            ):
                merged = dict(prev)
                merged["delta"] = (prev.get("delta") or "") + (frame.get("delta") or "")
                result[-1] = merged
                continue
        result.append(frame)
    return result


def _env_int(name: str, default: int) -> int:
    """Read an int env override, falling back to ``default`` when unset or unparsable."""
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def prepare_trace(
    frames: list[dict],
    *,
    tool_result_max_chars: int = 20_000,
    delta_max_chars: int = 100_000,
    max_bytes: int = 2_000_000,
) -> tuple[str, bool]:
    """Reduce a turn's raw stream frames to the compact JSON envelope stored on ``TurnTrace``.

    Pipeline: :func:`coalesce_frames`, then a per-frame trim (oversized ``tool_result.content``
    or ``thinking``/``text.delta`` gets truncated with a trailing marker and the frame is stamped
    ``truncated: True``), then the envelope ``{"version": 1, "truncated": ..., "frames": [...]}``
    is serialized. If the serialized envelope still exceeds ``max_bytes``, every ``thinking``
    frame's ``delta`` is blanked (stamped ``truncated: True``) and the envelope is re-serialized
    — best-effort: if it is *still* over the cap, it is returned anyway. Neither the input list
    nor its frame dicts are mutated; every frame that reaches the envelope is a copy.

    The three limits default to the keyword values but are overridable per call via
    ``TURN_TRACE_TOOL_RESULT_MAX_CHARS`` / ``TURN_TRACE_DELTA_MAX_CHARS`` / ``TURN_TRACE_MAX_BYTES``,
    read from the environment at call time (not import time); an invalid/unset override falls
    back to the keyword default.

    Returns ``(json_str, envelope_truncated)``.
    """
    tool_result_max_chars = _env_int("TURN_TRACE_TOOL_RESULT_MAX_CHARS", tool_result_max_chars)
    delta_max_chars = _env_int("TURN_TRACE_DELTA_MAX_CHARS", delta_max_chars)
    max_bytes = _env_int("TURN_TRACE_MAX_BYTES", max_bytes)

    truncated = False
    trimmed: list[dict] = []
    for frame in coalesce_frames(frames):
        frame = dict(frame)
        ftype = frame.get("type")
        if ftype == "tool_result":
            content = frame.get("content")
            text = content if isinstance(content, str) else json.dumps(content, default=str)
            if len(text) > tool_result_max_chars:
                frame["content"] = text[:tool_result_max_chars] + _TRUNCATION_MARKER
                frame["truncated"] = True
                truncated = True
        elif ftype in ("thinking", "text"):
            delta = frame.get("delta")
            if isinstance(delta, str) and len(delta) > delta_max_chars:
                frame["delta"] = delta[:delta_max_chars] + _TRUNCATION_MARKER
                frame["truncated"] = True
                truncated = True
        trimmed.append(frame)

    envelope: dict[str, Any] = {"version": 1, "truncated": truncated, "frames": trimmed}
    serialized = json.dumps(envelope, default=str)
    if len(serialized.encode("utf-8")) > max_bytes:
        for frame in trimmed:
            if frame.get("type") == "thinking":
                frame["delta"] = ""
                frame["truncated"] = True
        envelope["truncated"] = True
        serialized = json.dumps(envelope, default=str)

    return serialized, bool(envelope["truncated"])


def iter_result_documents(
    tool_name: str | None, result: Any, *, tools: frozenset[str]
) -> Iterator[Any]:
    """Yield the document payloads (DocumentInfo models or dicts) a finished tool call persisted.

    ``tools`` filters which tool results are inspected — the orchestrator stream surfaces every
    document-bearing tool, while the sub-agent collector records only create_document/run_python
    (documents made further down the chart already ride back on that dispatch's report).
    ``create_document`` returns the document itself; ``run_python``/``send_message``/
    ``deep_research`` results carry a ``documents`` list of everything persisted during the call;
    ``send_messages`` nests one such report per delivered message.
    """
    if tool_name not in tools:
        return
    if tool_name == "create_document":
        if result is not None:
            yield result
    elif tool_name == "send_messages":
        reports = (
            result.get("reports") if isinstance(result, dict)
            else getattr(result, "reports", None)
        )
        for report in reports or []:
            yield from _documents_of(report)
    else:
        yield from _documents_of(result)
