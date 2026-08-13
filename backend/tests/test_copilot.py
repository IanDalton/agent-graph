"""Unit tests for the copilot proposal capability and its stateless SSE endpoint.

The validate_* tests call the pure functions directly against a stub roster — no model, no DB.
The endpoint tests hit ``POST /api/copilot/stream`` through a real ``TestClient``, with the
roster/skills DB reads monkeypatched and a scripted ``FunctionModel`` standing in for the LLM.
"""

from __future__ import annotations

import json

import pytest
from pydantic_ai.messages import ModelRequest
from pydantic_ai.models.function import DeltaToolCall, FunctionModel
from starlette.testclient import TestClient

from backend.api import app
from backend.db import repository as repo
from backend.skills import copilot_capability as cc

ROSTER = [
    {"agent_id": "a1", "name": "web-researcher", "role": "r", "instructions": "i",
     "tools": ["web"], "skills": [], "recipients": []},
    {"agent_id": "a2", "name": "team-lead", "role": "r", "instructions": "i",
     "tools": [], "skills": [], "recipients": ["web-researcher"]},
]
TOOL_GROUPS = {"web": "d", "documents": "d", "sandbox": "d", "memory": "d"}
SKILLS = [{"name": "pdf-skill", "description": "d"}]


def deps():
    return cc.CopilotDeps(agents=ROSTER, tool_groups=TOOL_GROUPS, skills=SKILLS, proposed_names=set())


def test_create_valid():
    p = cc.validate_create(deps(), name="data-analyst", role="analyze", instructions="...",
                           tools=["web"], skills=["pdf-skill"], recipients=["web-researcher"],
                           change_description="add analyst")
    assert p["kind"] == "create" and p["name"] == "data-analyst"


def test_create_bad_name():
    with pytest.raises(Exception, match="kebab"):
        cc.validate_create(deps(), name="Data Analyst", role="r", instructions="i",
                           tools=[], skills=[], recipients=[], change_description="d")


def test_create_name_taken():
    with pytest.raises(Exception, match="already"):
        cc.validate_create(deps(), name="team-lead", role="r", instructions="i",
                           tools=[], skills=[], recipients=[], change_description="d")


def test_create_unknown_tool_skill_recipient():
    for kw in ({"tools": ["nope"]}, {"skills": ["nope"]}, {"recipients": ["nope"]}):
        base = dict(name="x-agent", role="r", instructions="i", tools=[], skills=[],
                    recipients=[], change_description="d")
        base.update(kw)
        with pytest.raises(Exception):
            cc.validate_create(deps(), **base)


def test_create_recipient_from_this_run():
    d = deps(); d.proposed_names.add("data-analyst")
    p = cc.validate_create(d, name="coordinator", role="r", instructions="i", tools=[],
                           skills=[], recipients=["data-analyst"], change_description="d")
    assert p["recipients"] == ["data-analyst"]


def test_update_missing_target_and_empty_changes():
    with pytest.raises(Exception, match="[Nn]o agent"):
        cc.validate_update(deps(), name="ghost", changes={"role": "r"}, change_description="d")
    with pytest.raises(Exception, match="[Nn]o changes|at least one"):
        cc.validate_update(deps(), name="team-lead", changes={}, change_description="d")


def test_update_valid_partial():
    p = cc.validate_update(deps(), name="team-lead", changes={"role": "lead better"},
                           change_description="d")
    assert p["kind"] == "update" and p["agent_id"] == "a2" and p["changes"] == {"role": "lead better"}


def test_delete_reports_referenced_by():
    p = cc.validate_delete(deps(), name="web-researcher", change_description="d")
    assert p["kind"] == "delete" and p["referenced_by"] == ["team-lead"]


# --------------------------------------------------------------------------------------------
# Endpoint: POST /api/copilot/stream
# --------------------------------------------------------------------------------------------


def _propose_script() -> FunctionModel:
    """Scripted streaming FunctionModel: call propose_create_agent once, then answer with text.

    ``run_stream_events`` needs a ``stream_function`` (a plain ``function`` only supports
    non-streamed requests). Stateful across model calls (like test_memory_curator.py's
    ``_curator_script``): it counts how many ToolReturnParts have come back to decide whether
    it's still mid-tool-call or done.
    """

    async def stream(messages: list, _info):
        returns = sum(
            1
            for m in messages
            if isinstance(m, ModelRequest)
            for p in m.parts
            if p.__class__.__name__ == "ToolReturnPart"
        )
        if returns == 0:
            yield {
                0: DeltaToolCall(
                    name="propose_create_agent",
                    json_args=json.dumps(
                        {
                            "name": "data-analyst",
                            "role": "analyze data",
                            "instructions": "You analyze data on request.",
                            "tools": ["web"],
                            "skills": [],
                            "recipients": [],
                            "change_description": "add a data analyst",
                        }
                    ),
                    tool_call_id="call1",
                )
            }
        else:
            yield "Proposed a new data-analyst agent."

    return FunctionModel(stream_function=stream)


def _sse_frames(resp) -> list[dict]:
    return [
        json.loads(line[len("data: ") :])
        for line in resp.text.splitlines()
        if line.startswith("data: ")
    ]


def test_copilot_stream_emits_proposal_frames(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_list_agent_specs(_db, _user_id, limit: int = 50):
        return ROSTER

    async def fake_list_skills(_db, _user_id, limit: int = 100):
        return SKILLS

    monkeypatch.setattr(repo, "list_agent_specs", fake_list_agent_specs)
    monkeypatch.setattr(repo, "list_skills", fake_list_skills)

    def _fail_loudly(*_args, **_kwargs):
        raise AssertionError("the stateless copilot endpoint must never persist anything")

    monkeypatch.setattr(repo, "append_message", _fail_loudly)
    monkeypatch.setattr(repo, "append_run_messages", _fail_loudly)
    monkeypatch.setattr(repo, "append_turn_trace", _fail_loudly)

    monkeypatch.setattr("backend.api.resolve_model", lambda _label: _propose_script())

    client = TestClient(app)
    resp = client.post(
        "/api/copilot/stream",
        json={
            "user_id": "u1",
            "messages": [{"role": "user", "content": "add a data analyst"}],
        },
    )
    assert resp.status_code == 200
    frames = _sse_frames(resp)

    tool_calls = [f for f in frames if f.get("type") == "tool_call"]
    proposal_calls = [f for f in tool_calls if f.get("tool_name") == "propose_create_agent"]
    assert len(proposal_calls) == 1
    call_id = proposal_calls[0]["tool_call_id"]

    tool_results = [
        f
        for f in frames
        if f.get("type") == "tool_result" and f.get("tool_call_id") == call_id
    ]
    assert len(tool_results) == 1
    assert tool_results[0]["content"]["kind"] == "create"

    assert any(f.get("type") == "final" for f in frames)
    assert not any(f.get("type") == "error" for f in frames)


def _looping_script() -> FunctionModel:
    """Scripted streaming FunctionModel that proposes the same agent on every single call and
    never answers with plain text — i.e. it never terminates on its own. Used to prove the
    endpoint's ``UsageLimits(request_limit=COPILOT_REQUEST_LIMIT)`` backstop is what actually cuts
    a runaway model off (not just "well-behaved models happen to stop")."""

    async def stream(messages: list, _info):
        yield {
            0: DeltaToolCall(
                name="propose_create_agent",
                json_args=json.dumps(
                    {
                        "name": "data-analyst",
                        "role": "analyze data",
                        "instructions": "You analyze data on request.",
                        "tools": ["web"],
                        "skills": [],
                        "recipients": [],
                        "change_description": "add a data analyst",
                    }
                ),
                tool_call_id=f"call{len(messages)}",
            )
        }

    return FunctionModel(stream_function=stream)


def test_copilot_stream_enforces_request_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """A model that never stops calling tools must be cut off by COPILOT_REQUEST_LIMIT (surfaced
    as an ``error`` SSE frame via the endpoint's existing broad except), not run forever — same
    runaway-loop-backstop contract as subagent/deep-research/memory-curator's UsageLimits caps."""

    async def fake_list_agent_specs(_db, _user_id, limit: int = 50):
        return ROSTER

    async def fake_list_skills(_db, _user_id, limit: int = 100):
        return SKILLS

    monkeypatch.setattr(repo, "list_agent_specs", fake_list_agent_specs)
    monkeypatch.setattr(repo, "list_skills", fake_list_skills)
    monkeypatch.setattr("backend.api.resolve_model", lambda _label: _looping_script())
    monkeypatch.setattr("backend.api.COPILOT_REQUEST_LIMIT", 2)

    client = TestClient(app)
    resp = client.post(
        "/api/copilot/stream",
        json={
            "user_id": "u1",
            "messages": [{"role": "user", "content": "add a data analyst"}],
        },
    )
    assert resp.status_code == 200
    frames = _sse_frames(resp)

    error_frames = [f for f in frames if f.get("type") == "error"]
    assert len(error_frames) == 1
    assert "UsageLimitExceeded" in error_frames[0]["message"]
    assert not any(f.get("type") == "final" for f in frames)
