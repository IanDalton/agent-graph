"""Unit tests for the copilot proposal capability (validate-only roster tools).

All tests call the pure ``validate_*`` functions directly against a stub roster — no model, no DB.
"""

from __future__ import annotations

import pytest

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
