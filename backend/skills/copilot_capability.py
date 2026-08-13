"""Copilot capability: propose roster changes as validated tool calls, never apply them.

Exposed via :func:`build_copilot_agent`, used by the copilot's own standalone endpoint (a
stateless request/response turn distinct from the main graph agent — see the roster-copilot plan).
The copilot is handed the caller's current roster/tool-groups/skill-library as plain data (no DB
access of its own) and designs changes to it with three tools:

- ``propose_create_agent`` — define a new specialist (kebab-case name, role, instructions, tool
  grants, skill grants, recipients).
- ``propose_update_agent`` — revise an existing specialist; only the fields set in ``changes`` are
  proposed.
- ``propose_delete_agent`` — retire a specialist; the payload reports which other agents still
  list it as a recipient (``referenced_by``), so the UI can warn before applying.

Every tool VALIDATES against the roster/catalog and returns a plain dict describing the proposed
change — it never writes anything. That returned dict IS the proposal payload: it rides home on the
tool_result stream frame verbatim, and a later task renders it as an "apply" card in the UI (the
apply endpoint does the actual `repo.create_agent_spec`/etc. once the user confirms). A bad name,
an unknown tool/skill group, an unknown recipient, a duplicate/missing target, or an empty
``changes`` all raise :class:`~pydantic_ai.ModelRetry` naming the offending value and the valid
options, exactly like the swarm capability's roster tools (see `swarm_capability.py`).

Run-scoped proposal tracking (``CopilotDeps.proposed_names``) lives on the per-run deps object, not
a module global — the copilot may run many concurrent requests, and a module-level set would leak
proposals across them.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

from pydantic import BaseModel
from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.capabilities import Capability, Thinking

from backend.schemas.swarm_schemas import VISIBILITIES

# kebab-case, 2-40 chars: 'market-researcher', 'pdf-author'. Mirrors swarm_schemas._AGENT_NAME_RE.
NAME_RE = re.compile(r"^[a-z][a-z0-9-]{1,39}$")

# Same thinking-effort vocabulary as backend.main (kept local to avoid importing main, which will
# import this module).
_THINKING_EFFORTS = ["minimal", "low", "medium", "high", "xhigh"]
_DEFAULT_EFFORT = "minimal"

# Ceiling on the copilot turn's model round-trips — a runaway-loop backstop (same contract as
# subagent.py's SUBAGENT_REQUEST_LIMIT), not a quality knob. The copilot is a single stateless
# request/response turn (propose, don't apply), so it needs far fewer round-trips than a delegated
# worker; the caller (backend.api's /api/copilot/stream handler) passes this into
# ``UsageLimits(request_limit=...)`` so a looping local model can't burn GPU indefinitely.
COPILOT_REQUEST_LIMIT = int(os.getenv("COPILOT_REQUEST_LIMIT", "15"))

__all__ = [
    "NAME_RE",
    "COPILOT_REQUEST_LIMIT",
    "CopilotDeps",
    "AgentChanges",
    "COPILOT_SYSTEM_PROMPT",
    "validate_create",
    "validate_update",
    "validate_delete",
    "build_copilot_agent",
]


@dataclass
class CopilotDeps:
    """Per-run dependencies for the copilot agent. No DB — just the roster snapshot as data.

    ``proposed_names`` tracks agent names proposed earlier THIS run (via ``propose_create_agent``)
    so a later proposal in the same run can reference them as recipients before they exist in the
    real roster, and so the copilot can't propose the same new name twice in one run.
    """

    agents: list[dict]
    tool_groups: dict[str, str]
    skills: list[dict]
    proposed_names: set[str] = field(default_factory=set)


class AgentChanges(BaseModel):
    """Fields to revise on an existing agent; unset fields are left unchanged."""

    role: str | None = None
    instructions: str | None = None
    tools: list[str] | None = None
    skills: list[str] | None = None
    recipients: list[str] | None = None
    examples: str | None = None
    output_visibility: str | None = None
    model: str | None = None


# ---------------------------------------------------------------------------------------------
# Pure validators — no RunContext needed, so they're directly unit-testable (see test_copilot.py).
# Each raises ModelRetry naming the offending value and the valid options; on success they return
# the exact proposal-payload dict the frontend's apply card reads.
# ---------------------------------------------------------------------------------------------


def _resolve_agent(deps: CopilotDeps, name_or_id: str) -> dict | None:
    for row in deps.agents:
        if row.get("agent_id") == name_or_id or row.get("name") == name_or_id:
            return row
    return None


def _check_tools(deps: CopilotDeps, tools: list[str]) -> None:
    unknown = [t for t in tools if t not in deps.tool_groups]
    if unknown:
        raise ModelRetry(
            f"Unknown tool group(s) {unknown}; choose from {sorted(deps.tool_groups)}."
        )


def _check_skills(deps: CopilotDeps, skills: list[str]) -> None:
    known = {s["name"] for s in deps.skills}
    unknown = [s for s in skills if s not in known]
    if unknown:
        raise ModelRetry(
            f"Unknown skill(s) {unknown}; choose from {sorted(known)} (the user's skill library)."
        )


def _check_visibility(value: str) -> None:
    if value not in VISIBILITIES:
        raise ModelRetry(
            f"output_visibility must be one of {sorted(VISIBILITIES)}, got {value!r}."
        )


def _check_recipients(deps: CopilotDeps, recipients: list[str]) -> None:
    known = {a["name"] for a in deps.agents} | set(deps.proposed_names)
    unknown = [r for r in recipients if r not in known]
    if unknown:
        raise ModelRetry(
            f"Unknown recipient(s) {unknown}; each must be an existing agent name or one "
            f"proposed earlier this run. Known agents: {sorted(known)}."
        )


def validate_create(
    deps: CopilotDeps,
    *,
    name: str,
    role: str,
    instructions: str,
    tools: list[str],
    skills: list[str],
    recipients: list[str],
    change_description: str,
    examples: str = "",
    output_visibility: str = "user_facing",
    model: str = "",
) -> dict:
    """Validate a proposed new agent and return its `create` proposal payload."""
    if not NAME_RE.match(name):
        raise ModelRetry(
            f"{name!r} is not a valid kebab-case name (pattern {NAME_RE.pattern!r}); "
            "e.g. 'market-researcher'."
        )
    existing_names = {a["name"] for a in deps.agents}
    if name in existing_names or name in deps.proposed_names:
        raise ModelRetry(
            f"An agent named {name!r} already exists or was already proposed this run. "
            "Choose a different name, or propose_update_agent instead."
        )
    _check_tools(deps, tools)
    _check_skills(deps, skills)
    _check_recipients(deps, recipients)
    _check_visibility(output_visibility)
    deps.proposed_names.add(name)
    return {
        "kind": "create",
        "name": name,
        "role": role,
        "instructions": instructions,
        "tools": list(tools),
        "skills": list(skills),
        "recipients": list(recipients),
        "examples": examples,
        "output_visibility": output_visibility,
        "model": model,
        "change_description": change_description,
    }


def validate_update(
    deps: CopilotDeps,
    *,
    name: str,
    changes: dict,
    change_description: str,
) -> dict:
    """Validate a proposed revision to an existing agent and return its `update` proposal payload."""
    target = _resolve_agent(deps, name)
    if target is None:
        raise ModelRetry(f"No agent named or with id {name!r}. Check the roster and try again.")
    if not changes:
        raise ModelRetry(
            "No changes given: set at least one of role/instructions/tools/skills/recipients/"
            "examples/output_visibility/model."
        )
    allowed = {
        "role",
        "instructions",
        "tools",
        "skills",
        "recipients",
        "examples",
        "output_visibility",
        "model",
    }
    unknown_keys = [k for k in changes if k not in allowed]
    if unknown_keys:
        raise ModelRetry(f"Unknown change field(s) {unknown_keys}; choose from {sorted(allowed)}.")
    if "tools" in changes:
        _check_tools(deps, changes["tools"])
    if "skills" in changes:
        _check_skills(deps, changes["skills"])
    if "recipients" in changes:
        _check_recipients(deps, changes["recipients"])
    if "output_visibility" in changes:
        _check_visibility(changes["output_visibility"])
    return {
        "kind": "update",
        "agent_id": target["agent_id"],
        "name": target["name"],
        "changes": dict(changes),
        "change_description": change_description,
    }


def validate_delete(deps: CopilotDeps, *, name: str, change_description: str) -> dict:
    """Validate a proposed agent removal and return its `delete` proposal payload.

    ``referenced_by`` lists the OTHER agents whose ``recipients`` still name this one, so the UI can
    warn the user before they apply a delete that would break another agent's communication chart.
    """
    target = _resolve_agent(deps, name)
    if target is None:
        raise ModelRetry(f"No agent named or with id {name!r}. Check the roster and try again.")
    referenced_by = [
        row["name"]
        for row in deps.agents
        if row.get("agent_id") != target["agent_id"]
        and target["name"] in (row.get("recipients") or [])
    ]
    return {
        "kind": "delete",
        "agent_id": target["agent_id"],
        "name": target["name"],
        "referenced_by": referenced_by,
        "change_description": change_description,
    }


# ---------------------------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------------------------

COPILOT_SYSTEM_PROMPT = (
    "You are the ROSTER COPILOT: you design the user's agent roster. You PROPOSE changes via the "
    "propose_create_agent / propose_update_agent / propose_delete_agent tools and NEVER apply them "
    "yourself — every call only validates and returns a proposal payload; the user reviews and "
    "applies (or rejects) each one in the UI. Prefer revising an existing agent with "
    "propose_update_agent over creating a near-duplicate; only propose_create_agent for a genuine "
    "gap in the roster. Design GUIDANCE: keep agents single-purpose, grant the minimal tools/skills "
    "each job actually needs, write self-contained instructions (a specialist can't see this "
    "conversation, so its job-description prompt must stand alone), and only wire `recipients` when "
    "an agent should delegate onward. End your reply with a short summary of what you proposed."
)


def _system_prompt(agents: list[dict], tool_groups: dict[str, str], skills: list[dict]) -> str:
    roster_json = json.dumps(
        [
            {
                "agent_id": a.get("agent_id"),
                "name": a.get("name"),
                "role": a.get("role"),
                "instructions": a.get("instructions"),
                "tools": a.get("tools") or [],
                "skills": a.get("skills") or [],
                "recipients": a.get("recipients") or [],
                "examples": a.get("examples") or "",
                "output_visibility": a.get("output_visibility") or "user_facing",
                "model": a.get("model") or "",
            }
            for a in agents
        ],
        indent=2,
    )
    tool_groups_lines = "\n".join(f"  - {k}: {v}" for k, v in sorted(tool_groups.items()))
    if skills:
        skills_lines = "\n".join(f"  - {s['name']}: {s.get('description', '')}" for s in skills)
    else:
        skills_lines = "  (none installed)"
    return (
        f"{COPILOT_SYSTEM_PROMPT}\n\n"
        f"CURRENT ROSTER (as JSON):\n{roster_json}\n\n"
        f"TOOL GROUPS an agent may be granted (put in `tools`):\n{tool_groups_lines}\n\n"
        f"SKILLS in the user's library an agent may be granted (put in `skills`):\n{skills_lines}"
    )


# ---------------------------------------------------------------------------------------------
# Capability: thin tool wrappers over the pure validators above.
# ---------------------------------------------------------------------------------------------

copilot_capability: Capability[CopilotDeps] = Capability(id="Copilot")


@copilot_capability.tool
async def propose_create_agent(
    ctx: RunContext[CopilotDeps],
    name: str,
    role: str,
    instructions: str,
    tools: list[str],
    skills: list[str],
    recipients: list[str],
    change_description: str,
    examples: str = "",
    output_visibility: str = "user_facing",
    model: str = "",
) -> dict:
    """Propose a new specialist agent for the roster. Does NOT create it — returns a proposal.

    `name` must be unique kebab-case (not already in the roster or proposed earlier this run).
    `tools` must each be a known tool group, `skills` a name from the user's skill library, and
    `recipients` an existing agent name or one proposed earlier this run. `examples` is optional
    few-shot text appended to the agent's prompt. `output_visibility` is 'user_facing' (default) or
    'internal' (collapses this agent's report in reading mode). `model` is an optional per-agent
    model override label ('' inherits the conversation model). `change_description` is a short
    human-readable summary of why (shown on the apply card).
    """
    return validate_create(
        ctx.deps,
        name=name,
        role=role,
        instructions=instructions,
        tools=tools,
        skills=skills,
        recipients=recipients,
        change_description=change_description,
        examples=examples,
        output_visibility=output_visibility,
        model=model,
    )


@copilot_capability.tool
async def propose_update_agent(
    ctx: RunContext[CopilotDeps],
    name: str,
    changes: AgentChanges,
    change_description: str,
) -> dict:
    """Propose a revision to an existing agent (by name or id). Does NOT apply it.

    Only set the fields on `changes` you actually want to change — unset fields are left alone.
    Requires at least one field set.
    """
    return validate_update(
        ctx.deps,
        name=name,
        changes=changes.model_dump(exclude_none=True),
        change_description=change_description,
    )


@copilot_capability.tool
async def propose_delete_agent(
    ctx: RunContext[CopilotDeps], name: str, change_description: str
) -> dict:
    """Propose retiring an agent from the roster (by name or id). Does NOT delete it.

    The returned proposal's `referenced_by` lists any other agents whose `recipients` still name
    this one, so the user can be warned before applying.
    """
    return validate_delete(ctx.deps, name=name, change_description=change_description)


def build_copilot_agent(
    model,
    *,
    agents: list[dict],
    tool_groups: dict[str, str],
    skills: list[dict],
    effort: str | None = None,
) -> Agent[CopilotDeps, str]:
    """Build a standalone copilot agent bound to a snapshot of the caller's roster/catalog.

    `model` is passed straight through to `Agent(...)` (a resolved Pydantic AI model or a model
    name string) — resolution is the caller's job, same as the rest of this app's model selection.
    `agents`/`tool_groups`/`skills` are plain data (shaped like `list_agent_specs`/`TOOL_GROUPS`/
    the skill library) baked into the system prompt for this run; the copilot has no DB access of
    its own and works purely off this snapshot plus the `propose_*` tools.
    """
    effort = effort if effort in _THINKING_EFFORTS else _DEFAULT_EFFORT
    return Agent(
        model,
        deps_type=CopilotDeps,
        instructions=_system_prompt(agents, tool_groups, skills),
        capabilities=[Thinking(effort=effort), copilot_capability],
    )
