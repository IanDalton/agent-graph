"""Tests for the orchestration-enrichment plan's storage/validation layer (Task 1) and dispatch
runtime (Task 2).

``AgentSpec`` gains three additive, tolerant-default fields — ``examples`` (few-shot prompt
section), ``output_visibility`` (``"user_facing"``/``"internal"``), and ``model`` (per-agent
override label). Task 1 wires them through normalization, the swarm schemas/tools, the REST API's
NewAgent/EditAgent models, and the roster copilot's propose_create_agent/propose_update_agent.
Task 2 (below) wires them into the dispatch runtime: ``_subagent_system_prompt`` appends a
``# Examples`` section, ``run_subagent`` resolves the spec's ``model`` with a graceful fallback to
the conversation model, and the streamed ``agent_start`` frame carries ``visibility``.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace as _replace
from typing import Any

import pytest
from pydantic import ValidationError
from pydantic_ai import ModelRetry
from pydantic_ai.models.test import TestModel

from backend.api import EditAgent
from backend.db import repository as repo
from backend.db.dependencies import GraphDependencies
from backend.schemas.swarm_schemas import VISIBILITIES, CreateAgentArgs, UpdateAgentArgs
from backend.skills import copilot_capability as cc
from backend.skills import subagent as subagent_mod
from backend.skills.subagent import (
    SubagentOutcome,
    _subagent_system_prompt,
    dispatch_message,
    run_subagent,
)


# --------------------------------------------------------------------------- #
# Normalization: tolerant defaults for legacy rows
# --------------------------------------------------------------------------- #
def test_normalize_agent_spec_defaults_new_fields_when_missing() -> None:
    row = {
        "agent_id": "a1",
        "name": "market-researcher",
        "tools": None,
        "recipients": None,
        "skills": None,
    }
    normalized = repo._normalize_agent_spec(row)
    assert normalized["examples"] == ""
    assert normalized["output_visibility"] == "user_facing"
    assert normalized["model"] == ""


def test_normalize_agent_spec_preserves_explicit_values() -> None:
    row = {
        "agent_id": "a1",
        "name": "market-researcher",
        "tools": [],
        "recipients": [],
        "skills": [],
        "examples": "Q: ...\nA: ...",
        "output_visibility": "internal",
        "model": "local/qwen3-8b",
    }
    normalized = repo._normalize_agent_spec(row)
    assert normalized["examples"] == "Q: ...\nA: ..."
    assert normalized["output_visibility"] == "internal"
    assert normalized["model"] == "local/qwen3-8b"


# --------------------------------------------------------------------------- #
# CreateAgentArgs / UpdateAgentArgs schema validation
# --------------------------------------------------------------------------- #
def test_visibilities_constant() -> None:
    assert VISIBILITIES == frozenset({"user_facing", "internal"})


def test_create_agent_args_accepts_new_fields_with_defaults() -> None:
    args = CreateAgentArgs(name="ok-agent", role="r", instructions="i")
    assert args.examples == ""
    assert args.output_visibility == "user_facing"
    assert args.model == ""


def test_create_agent_args_accepts_explicit_new_fields() -> None:
    args = CreateAgentArgs(
        name="ok-agent",
        role="r",
        instructions="i",
        examples="Q: hi\nA: hello",
        output_visibility="internal",
        model="local/qwen3-8b",
    )
    assert args.examples == "Q: hi\nA: hello"
    assert args.output_visibility == "internal"
    assert args.model == "local/qwen3-8b"


def test_create_agent_args_rejects_bad_visibility() -> None:
    with pytest.raises(ValidationError):
        CreateAgentArgs(name="ok-agent", role="r", instructions="i", output_visibility="hidden")


def test_update_agent_args_accepts_new_fields() -> None:
    args = UpdateAgentArgs(
        agent="a1", examples="ex", output_visibility="internal", model="local/x"
    )
    assert args.examples == "ex"
    assert args.output_visibility == "internal"
    assert args.model == "local/x"
    # Omitted fields default to None (unchanged).
    assert UpdateAgentArgs(agent="a1").output_visibility is None


def test_update_agent_args_rejects_bad_visibility() -> None:
    with pytest.raises(ValidationError):
        UpdateAgentArgs(agent="a1", output_visibility="hidden")


# --------------------------------------------------------------------------- #
# EditAgent (API model) round-trip
# --------------------------------------------------------------------------- #
def test_edit_agent_round_trip_with_model() -> None:
    body = EditAgent(model="x")
    assert body.model == "x"
    assert body.examples is None
    assert body.output_visibility is None


def test_edit_agent_rejects_bad_visibility() -> None:
    with pytest.raises(ValidationError):
        EditAgent(output_visibility="hidden")


# --------------------------------------------------------------------------- #
# Copilot: validate_create / validate_update
# --------------------------------------------------------------------------- #
ROSTER = [
    {
        "agent_id": "a1",
        "name": "web-researcher",
        "role": "r",
        "instructions": "i",
        "tools": ["web"],
        "skills": [],
        "recipients": [],
    },
]
TOOL_GROUPS = {"web": "d", "documents": "d", "sandbox": "d", "memory": "d"}
SKILLS: list[dict] = []


def _deps() -> cc.CopilotDeps:
    return cc.CopilotDeps(agents=ROSTER, tool_groups=TOOL_GROUPS, skills=SKILLS, proposed_names=set())


def test_validate_create_passes_through_new_fields() -> None:
    payload = cc.validate_create(
        _deps(),
        name="data-analyst",
        role="analyze",
        instructions="...",
        tools=[],
        skills=[],
        recipients=[],
        change_description="add analyst",
        examples="Q: ...\nA: ...",
        output_visibility="internal",
        model="local/x",
    )
    assert payload["examples"] == "Q: ...\nA: ..."
    assert payload["output_visibility"] == "internal"
    assert payload["model"] == "local/x"


def test_validate_create_model_retries_on_bad_visibility() -> None:
    with pytest.raises(ModelRetry):
        cc.validate_create(
            _deps(),
            name="data-analyst",
            role="analyze",
            instructions="...",
            tools=[],
            skills=[],
            recipients=[],
            change_description="d",
            output_visibility="hidden",
        )


def test_validate_update_accepts_visibility_change() -> None:
    payload = cc.validate_update(
        _deps(),
        name="web-researcher",
        changes={"output_visibility": "internal"},
        change_description="d",
    )
    assert payload["changes"] == {"output_visibility": "internal"}


def test_validate_update_rejects_unknown_visibility_value() -> None:
    with pytest.raises(ModelRetry):
        cc.validate_update(
            _deps(),
            name="web-researcher",
            changes={"output_visibility": "hidden"},
            change_description="d",
        )


# --------------------------------------------------------------------------- #
# Task 2: runtime — prompt assembly, model fallback, visibility stamp
# --------------------------------------------------------------------------- #
class _RuntimeFakeDb:
    """Duck-typed ArcadeClient stand-in: returns canned rows for get_agent_spec lookups."""

    def __init__(self, rows: list[dict[str, Any]] | None = None) -> None:
        self._rows = rows or []

    async def command(self, sql: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        return []

    async def query(self, sql: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        return self._rows


def _rt_deps(db: _RuntimeFakeDb) -> GraphDependencies:
    return GraphDependencies(db=db, user_id="u", conversation_id="c")


RUNTIME_ROW = {
    "agent_id": "a1",
    "name": "market-researcher",
    "role": "Researches markets",
    "instructions": "You research markets thoroughly.",
    "tools": [],
    "recipients": [],
    "skills": [],
}


def _drain(queue: "asyncio.Queue[dict[str, Any]]") -> list[dict[str, Any]]:
    frames = []
    while not queue.empty():
        frames.append(queue.get_nowait())
    return frames


# ---- _subagent_system_prompt: examples section -------------------------------------------- #
def test_subagent_system_prompt_appends_examples_section_when_present() -> None:
    row = {**RUNTIME_ROW, "examples": "Q: What is X?\nA: X is Y."}
    prompt = _subagent_system_prompt(row, can_delegate=False)
    assert "\n\n# Examples\n" in prompt
    assert "Q: What is X?" in prompt


def test_subagent_system_prompt_omits_examples_section_when_absent() -> None:
    row = {**RUNTIME_ROW, "examples": ""}
    prompt = _subagent_system_prompt(row, can_delegate=False)
    assert "\n\n# Examples\n" not in prompt


def test_subagent_system_prompt_sub_orchestrator_note_precedes_examples() -> None:
    # For a spec with BOTH examples and chart edges, the delegation directive must sit BEFORE the
    # Examples section (examples end the prompt) — otherwise it reads as example content rather
    # than an instruction, and the model may not treat it as binding.
    row = {**RUNTIME_ROW, "examples": "Q: ...\nA: ...", "recipients": ["teammate"]}
    prompt = _subagent_system_prompt(row, can_delegate=True)
    note_idx = prompt.index("SUB-ORCHESTRATOR")
    examples_idx = prompt.index("\n\n# Examples\n")
    assert note_idx < examples_idx


# ---- run_subagent: model resolution + fallback --------------------------------------------- #
def test_run_subagent_falls_back_to_conversation_model_when_spec_model_unresolvable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fallback_model = TestModel(call_tools=[], custom_output_text="done on fallback")

    def fake_resolve(label: str | None) -> TestModel:
        if label == "bogus-provider:x":
            raise ValueError("Unknown provider: bogus-provider")
        return fallback_model

    monkeypatch.setattr(subagent_mod, "resolve_model", fake_resolve)
    outcome = asyncio.run(
        run_subagent(
            _rt_deps(_RuntimeFakeDb()),
            instructions="You are a test agent.",
            tool_groups=[],
            prompt="go",
            spec_model="bogus-provider:x",
        )
    )
    assert outcome.error is None
    assert "done on fallback" in outcome.output
    # The report notes the fallback so the operator can see the override didn't apply.
    assert "bogus-provider:x" in outcome.output


def test_run_subagent_falls_back_when_spec_model_resolves_but_agent_construction_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A syntactically valid hosted "provider:model" label sails through resolve_model unchanged
    # (that's its real passthrough behavior for anything containing ":") but only blows up once
    # pydantic_ai's Agent() tries to build a model for the unknown provider — this exercises THAT
    # construction-time failure, not a resolve_model raise. fake_resolve here mirrors the real
    # resolve_model's passthrough for a non-empty label so the raise is genuine (from the real
    # Agent() constructor), while the empty/conversation-model call still avoids the network.
    fallback_model = TestModel(call_tools=[], custom_output_text="done on fallback")

    def fake_resolve(label: str | None) -> Any:
        return label if label else fallback_model

    monkeypatch.setattr(subagent_mod, "resolve_model", fake_resolve)
    outcome = asyncio.run(
        run_subagent(
            _rt_deps(_RuntimeFakeDb()),
            instructions="You are a test agent.",
            tool_groups=[],
            prompt="go",
            spec_model="bogus-provider:some-model",
        )
    )
    assert outcome.error is None
    assert "done on fallback" in outcome.output
    assert "bogus-provider:some-model" in outcome.output


def test_run_subagent_uses_resolved_spec_model_without_note_when_it_resolves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec_model = TestModel(call_tools=[], custom_output_text="done on spec model")

    def fake_resolve(label: str | None) -> TestModel:
        assert label == "local/qwen3-8b"
        return spec_model

    monkeypatch.setattr(subagent_mod, "resolve_model", fake_resolve)
    outcome = asyncio.run(
        run_subagent(
            _rt_deps(_RuntimeFakeDb()),
            instructions="x",
            tool_groups=[],
            prompt="go",
            spec_model="local/qwen3-8b",
        )
    )
    assert outcome.output == "done on spec model"


def test_run_subagent_explicit_model_override_wins_over_spec_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The `model=` test seam bypasses resolution entirely, even when spec_model is set.
    def fake_resolve(label: str | None) -> Any:
        raise AssertionError("resolve_model must not be called when model= is given")

    monkeypatch.setattr(subagent_mod, "resolve_model", fake_resolve)
    outcome = asyncio.run(
        run_subagent(
            _rt_deps(_RuntimeFakeDb()),
            instructions="x",
            tool_groups=[],
            prompt="go",
            spec_model="whatever",
            model=TestModel(call_tools=[], custom_output_text="direct"),
        )
    )
    assert outcome.output == "direct"


# ---- run_subagent: agent_start visibility stamp --------------------------------------------- #
def test_run_subagent_agent_start_frame_carries_internal_visibility() -> None:
    sink: "asyncio.Queue[dict[str, Any]]" = asyncio.Queue()
    deps = _replace(_rt_deps(_RuntimeFakeDb()), event_sink=sink)
    outcome = asyncio.run(
        run_subagent(
            deps,
            instructions="x",
            tool_groups=[],
            prompt="go",
            model=TestModel(call_tools=[], custom_output_text="done"),
            visibility="internal",
            agent_id="a1",
            agent_name="r",
            instance_id="i1",
        )
    )
    assert outcome.error is None
    start = next(f for f in _drain(sink) if f["type"] == "agent_start")
    assert start["visibility"] == "internal"


def test_run_subagent_agent_start_frame_defaults_to_user_facing_visibility() -> None:
    sink: "asyncio.Queue[dict[str, Any]]" = asyncio.Queue()
    deps = _replace(_rt_deps(_RuntimeFakeDb()), event_sink=sink)
    asyncio.run(
        run_subagent(
            deps,
            instructions="x",
            tool_groups=[],
            prompt="go",
            model=TestModel(call_tools=[], custom_output_text="done"),
        )
    )
    start = next(f for f in _drain(sink) if f["type"] == "agent_start")
    assert start["visibility"] == "user_facing"


# ---- dispatch_message: forwards spec_model/visibility to run_subagent ----------------------- #
def test_dispatch_message_forwards_spec_model_and_visibility(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    async def fake_run_subagent(deps: Any, **kw: Any) -> SubagentOutcome:
        captured.update(kw)
        return SubagentOutcome(output="ok")

    monkeypatch.setattr(subagent_mod, "run_subagent", fake_run_subagent)
    row = {**RUNTIME_ROW, "model": "local/qwen3-8b", "output_visibility": "internal"}
    db = _RuntimeFakeDb(rows=[row])
    report = asyncio.run(dispatch_message(_rt_deps(db), "market-researcher", "do it"))
    assert captured["spec_model"] == "local/qwen3-8b"
    assert captured["visibility"] == "internal"
    assert report.error is None


def test_dispatch_message_defaults_visibility_when_row_has_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    async def fake_run_subagent(deps: Any, **kw: Any) -> SubagentOutcome:
        captured.update(kw)
        return SubagentOutcome(output="ok")

    monkeypatch.setattr(subagent_mod, "run_subagent", fake_run_subagent)
    row = {**RUNTIME_ROW, "model": "", "output_visibility": ""}
    db = _RuntimeFakeDb(rows=[row])
    asyncio.run(dispatch_message(_rt_deps(db), "market-researcher", "do it"))
    assert captured["spec_model"] == ""
    assert captured["visibility"] == "user_facing"
