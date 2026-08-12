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
