"""Tests for Task 1 of the orchestration-enrichment plan: storage + validation layer.

``AgentSpec`` gains three additive, tolerant-default fields — ``examples`` (few-shot prompt
section), ``output_visibility`` (``"user_facing"``/``"internal"``), and ``model`` (per-agent
override label) — wired through normalization, the swarm schemas/tools, the REST API's
NewAgent/EditAgent models, and the roster copilot's propose_create_agent/propose_update_agent.

Runtime (prompt assembly, model fallback, ``agent_start`` visibility stamp) is Task 2 and is
NOT covered here.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError
from pydantic_ai import ModelRetry

from backend.api import EditAgent
from backend.db import repository as repo
from backend.schemas.swarm_schemas import VISIBILITIES, CreateAgentArgs, UpdateAgentArgs
from backend.skills import copilot_capability as cc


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
