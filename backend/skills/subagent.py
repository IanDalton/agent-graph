"""Shared sub-agent runner for delegated work (swarm dispatches and deep research).

A sub-agent is a fresh, single-purpose Pydantic AI agent built per dispatch: its own system
prompt, a granted subset of the tool bundles (see :data:`TOOL_GROUP_BUILDERS`), and the parent
run's dependencies (same per-user database, conversation, web client, embedder, sandbox) — so
everything a sub-agent persists (facts, documents, sandbox artifacts) lands in the same place the
main agent's work does. Sub-agents do NOT get the persistence hooks: the parent run's
``after_run`` already records the orchestrating turn (the sub-agent's report rides back on the
tool result), so adding hooks here would double-write messages.

Tolerance contract (same as run_query/web_search/run_python): :func:`run_subagent` never raises
for expected failures — a model error, tool blow-up, or exhausted usage limit comes back as an
``error`` on the outcome, so one broken delegate can never abort the orchestrator's run.
"""

from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass, field, replace
from typing import Any, Callable
from uuid import uuid4

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import Capability, Hooks
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.models import Model
from pydantic_ai.usage import UsageLimits

from backend.db import repository as repo
from backend.db.dependencies import GraphDependencies
from backend.model_selection import resolve_model
from backend.skills.skill_capability import build_skills, skill_use_frame
from backend.skills.system_prompt import skill_listing_lines
from backend.reasoning_split import ReasoningSplitter
from backend.schemas.document_schemas import DocumentInfo
from backend.schemas.swarm_schemas import (
    AgentRunReport,
    SendMessageArgs,
    SendMessagesArgs,
    SwarmRunResult,
)
from backend.streaming import flush_splitter, iter_result_documents, map_stream_event

logger = logging.getLogger("agent_graph.subagent")

# Ceiling on a sub-agent's model round-trips (a runaway-loop backstop, not a quality knob).
DEFAULT_REQUEST_LIMIT = int(os.getenv("SUBAGENT_REQUEST_LIMIT", "25"))

# How many hops deep the agency communication chart may recurse. The entry-point orchestrator is
# at depth 0; each send_message(s) delegation is one hop. A specialist is granted its own
# send_message(s) tools only while its depth stays under this ceiling, so multi-hop flows
# (orchestrator -> sub-orchestrator -> worker) can't recurse without bound. Caps depth, not breadth.
# Default 4 allows two orchestration layers (orchestrator -> sub-orch -> sub-sub-orch -> worker).
SWARM_MAX_DEPTH = int(os.getenv("SWARM_MAX_DEPTH", "4"))

# How many delegated agents may run at the same moment inside ONE send_messages batch. Each is a
# full agent loop, so this caps provider/DB pressure per fan-out (not total: nested batches each get
# their own semaphore — depth + request limits bound the overall tree). Excess messages queue here.
SWARM_MAX_PARALLEL = int(os.getenv("SWARM_MAX_PARALLEL", "4"))

# Allowed UI/per-conversation override ranges (inclusive) for the two knobs above. The env values
# are the defaults; a conversation may override within these bounds from the Configuration card.
SWARM_MAX_PARALLEL_RANGE = (1, 8)
SWARM_MAX_DEPTH_RANGE = (1, 6)


def _tool_group_builders() -> dict[str, Callable[[], list[Capability]]]:
    """The capability bundle granted by each tool-group name (see swarm_schemas.TOOL_GROUPS).

    Imported lazily so this module stays a leaf: the capability modules import schemas/repo, and
    the swarm capability imports this module. ``memory`` grants only the tool capability — NOT
    ``persistence_hooks`` — because sub-agent turns must not be persisted as conversation turns.
    """
    from backend.skills.document_capability import documents_capability
    from backend.skills.graph_capability import memory_capability
    from backend.skills.sandbox_capability import sandbox_capability
    from backend.skills.search_capability import web_capability

    return {
        "web": lambda: [web_capability],
        "documents": lambda: [documents_capability],
        "sandbox": lambda: [sandbox_capability],
        "memory": lambda: [memory_capability],
    }


def capabilities_for(tool_groups: list[str]) -> list[Capability]:
    """Resolve granted tool-group names to capability objects; unknown names are skipped.

    Unknown entries can only come from hand-edited DB rows (the schemas validate tool lists), so
    they are logged and ignored rather than failing the dispatch.
    """
    builders = _tool_group_builders()
    capabilities: list[Capability] = []
    for group in tool_groups:
        builder = builders.get(group)
        if builder is None:
            logger.warning("unknown tool group %r on a sub-agent spec; skipping", group)
            continue
        capabilities.extend(builder())
    return capabilities


def _can_delegate(
    depth: int, recipients: list[str] | None, max_depth: int = SWARM_MAX_DEPTH
) -> bool:
    """Whether an agent at ``depth`` with these chart edges may be granted its own send_message.

    The child of this dispatch runs at ``depth + 1``; it may delegate further only while that
    stays under ``max_depth`` (the conversation's setting, defaulting to :data:`SWARM_MAX_DEPTH`)
    and it actually has teammates to message.
    """
    return bool(recipients) and (depth + 1) < max_depth


def _effective_max_depth(deps: GraphDependencies) -> int:
    """The conversation's max orchestration depth, or the env default when unset."""
    return deps.swarm_max_depth or SWARM_MAX_DEPTH


def _effective_max_parallel(deps: GraphDependencies) -> int:
    """The conversation's max concurrent agents per batch, or the env default when unset."""
    return deps.swarm_max_parallel or SWARM_MAX_PARALLEL


def _subagent_system_prompt(row: dict, can_delegate: bool) -> str:
    """The dispatched agent's system prompt: its spec, framed as a member of the agency.

    When ``can_delegate`` the prompt lists the teammates it may ``send_message`` (its chart edges),
    matching the send_message tool it is actually granted.
    """
    recipients = list(row.get("recipients") or [])
    prompt = (
        f"You are '{row.get('name')}', a specialist agent in an agency.\n"
        f"ROLE: {row.get('role') or 'specialist'}\n"
        f"{row.get('instructions') or ''}\n"
        "A teammate dispatched you with ONE assignment. You cannot see the wider conversation — "
        "work only from the assignment you were given. Do it completely, then reply with a focused "
        "report of what you did and found (your reply goes to the agent that messaged you, not the "
        "end user). If you created documents, name them in the report instead of pasting their "
        "full content."
    )
    examples = (row.get("examples") or "").strip()
    if examples:
        prompt += f"\n\n# Examples\n{examples}"
    if can_delegate and recipients:
        prompt += (
            "\nYou are also a SUB-ORCHESTRATOR: you may delegate parts of this work to your "
            f"teammates {', '.join(recipients)}. Batch INDEPENDENT sub-tasks into ONE `send_messages` "
            "call so they run in PARALLEL (use a single `send_message` only for a one-off or "
            "dependent step). Give each a self-contained assignment (they cannot see your context) "
            "and fold their reports into your own."
        )
    return prompt


async def _assigned_skills_block(deps: GraphDependencies, skills: list[str]) -> str:
    """A prompt block listing the skills assigned to a sub-agent (name + description).

    Sub-agents don't get :func:`register_system_prompt`, so the per-turn "skills available" block the
    main agent enjoys must be baked into the delegate's static ``instructions`` here. Descriptions
    come from :func:`repo.list_skills` (metadata), filtered to the assigned names. Best-effort: any
    failure returns "" so a dispatch is never blocked.
    """
    if not skills:
        return ""
    try:
        catalog = {s.get("name"): s for s in await repo.list_skills(deps.db, deps.user_id)}
    except Exception:  # noqa: BLE001 — skill recall is best-effort; never abort the dispatch.
        logger.warning("assigned-skills lookup failed; continuing without it", exc_info=True)
        return ""
    lines = skill_listing_lines(skills, catalog)
    if not lines:
        return ""
    return (
        "\n\nSKILLS available to you (focused procedures; call load_skill(name) to read a skill's "
        "full instructions before using it):\n" + "\n".join(lines)
    )


async def dispatch_message(
    deps: GraphDependencies,
    recipient: str,
    message: str,
    context: str | None = None,
) -> AgentRunReport:
    """Deliver one message to a teammate and return its report. Tolerant: never raises.

    This is the shared agency ``send_message`` mechanism, used by the orchestrator's
    ``send_message``/``send_messages`` tools and by every specialist that is granted the
    communication capability. It enforces the caller's communication chart
    (``deps.agency_recipients``: ``None`` = the entry point, which may message anyone; otherwise
    the recipient must be on the list), looks up the recipient spec (a bad name becomes an error
    report, not an exception), and runs it via :func:`run_subagent` one hop deeper.
    """
    try:
        row = await repo.get_agent_spec(deps.db, deps.user_id, recipient)
    except Exception as exc:  # noqa: BLE001 — a DB hiccup must not abort a parallel batch.
        logger.warning("agent lookup failed for %r: %s", recipient, exc, exc_info=True)
        return AgentRunReport(
            agent_id=recipient, task=message, error=f"Agent lookup failed: {exc}"
        )
    if row is None:
        return AgentRunReport(
            agent_id=recipient,
            task=message,
            error=(
                f"No agent named or with id {recipient!r}. Call list_agents to see the roster, "
                "or create_agent to define this specialist first."
            ),
        )
    # Chart enforcement: a dispatched specialist (agency_recipients set) may only message the
    # teammates its spec declares. The entry-point orchestrator (None) may message anyone.
    if deps.agency_recipients is not None and row.get("name") not in deps.agency_recipients:
        allowed = ", ".join(deps.agency_recipients) or "(none)"
        return AgentRunReport(
            agent_id=row.get("agent_id", recipient),
            name=row.get("name") or "",
            task=message,
            error=(
                f"{row.get('name') or recipient!r} is not in your communication chart. You may "
                f"send_message only to: {allowed}."
            ),
        )
    recipients = list(row.get("recipients") or [])
    can_delegate = _can_delegate(deps.agency_depth, recipients, _effective_max_depth(deps))
    prompt = message
    if context:
        prompt += f"\n\nCONTEXT FROM THE SENDER:\n{context}"
    outcome = await run_subagent(
        deps,
        instructions=_subagent_system_prompt(row, can_delegate),
        tool_groups=list(row.get("tools") or []),
        prompt=prompt,
        recipients=recipients,
        skills=list(row.get("skills") or []),
        spec_model=row.get("model") or "",
        visibility=row.get("output_visibility") or "user_facing",
        agent_id=row.get("agent_id", recipient),
        agent_name=row.get("name") or recipient,
        instance_id=uuid4().hex[:8],
    )
    return AgentRunReport(
        agent_id=row.get("agent_id", recipient),
        name=row.get("name") or "",
        task=message,
        output=outcome.output,
        documents=outcome.documents,
        error=outcome.error,
    )


async def dispatch_messages(
    deps: GraphDependencies, messages: list[SendMessageArgs]
) -> list[AgentRunReport]:
    """Deliver a batch of INDEPENDENT messages concurrently; reports return in message order.

    The shared parallel fan-out behind both the orchestrator's ``send_messages`` tool and a
    sub-orchestrator's. Concurrency within one batch is capped by :data:`SWARM_MAX_PARALLEL`; each
    delivery is an independent, tolerant :func:`dispatch_message`, so one failure never aborts the
    rest. Nested batches each get their own semaphore — depth (:data:`SWARM_MAX_DEPTH`) and per-agent
    request limits bound the overall tree.
    """
    semaphore = asyncio.Semaphore(_effective_max_parallel(deps))

    async def _guarded(msg: SendMessageArgs) -> AgentRunReport:
        async with semaphore:
            return await dispatch_message(deps, msg.recipient, msg.message, msg.context)

    return list(await asyncio.gather(*(_guarded(m) for m in messages)))


_SEND_MESSAGE_INSTRUCTIONS = (
    "You are part of an agency and may delegate to teammates. Batch INDEPENDENT sub-tasks into ONE "
    "`send_messages` call so they run in PARALLEL; use a single `send_message` only for a one-off "
    "task or a step that depends on a previous result. Each teammate is given a self-contained "
    "assignment (they cannot see your context — include everything they need) and replies with a "
    "report. You can only message the teammates named in your instructions; an out-of-chart or "
    "failed message comes back as a report with an `error` you should handle."
)


def build_communication_capability() -> Capability:
    """A capability granting a dispatched specialist its own ``send_message``/``send_messages``.

    Added by :func:`run_subagent` to a delegate that has chart edges and is within the depth
    ceiling, so flows can recurse along the agency chart — this is what makes a specialist a
    *sub-orchestrator* that can itself fan out to workers in parallel. The top orchestrator gets the
    same tools from the swarm capability instead.
    """
    capability = Capability(id="AgencyComms", instructions=_SEND_MESSAGE_INSTRUCTIONS)

    @capability.tool
    async def send_message(
        ctx: RunContext[GraphDependencies], args: SendMessageArgs
    ) -> AgentRunReport:
        """Send one self-contained assignment to a teammate agent and get its report back."""
        return await dispatch_message(ctx.deps, args.recipient, args.message, args.context)

    @capability.tool
    async def send_messages(
        ctx: RunContext[GraphDependencies], args: SendMessagesArgs
    ) -> SwarmRunResult:
        """Fan several INDEPENDENT assignments out to teammates concurrently (one report each)."""
        return SwarmRunResult(reports=await dispatch_messages(ctx.deps, args.messages))

    return capability


# The delegate's own document-producing tools — deliberately NOT send_message/deep_research:
# documents made further down the chart already ride back on that dispatch's report, so
# collecting them here too would double the artifact cards.
_COLLECTED_DOCUMENT_TOOLS = frozenset({"create_document", "run_python"})


def _document_collector(bucket: list[DocumentInfo]) -> Hooks:
    """Hooks that record every document a sub-agent persists, for the outcome's ``documents``.

    The main stream's ``_document_events`` only sees the orchestrator's own tool results, so
    documents created *inside* a delegated run would be invisible to the UI without this — the
    swarm tools surface them on their results, and ``stream_run`` turns those into the same
    artifact-card frames a direct ``create_document`` gets.
    """
    hooks = Hooks()

    @hooks.on.after_tool_execute
    async def _collect(
        ctx: Any, *, call: ToolCallPart, tool_def: Any, args: Any, result: Any
    ) -> Any:
        bucket.extend(
            doc
            for doc in iter_result_documents(
                call.tool_name, result, tools=_COLLECTED_DOCUMENT_TOOLS
            )
            if isinstance(doc, DocumentInfo)
        )
        return result

    return hooks


@dataclass
class SubagentOutcome:
    """What a delegated run produced: the report text, persisted documents, or an error."""

    output: str = ""
    documents: list[DocumentInfo] = field(default_factory=list)
    error: str | None = None


def _build_dispatch_agent(
    deps: GraphDependencies,
    model: Model | str | None,
    spec_model: str,
    *,
    instructions: str,
    capabilities: list[Capability],
) -> tuple[Agent[GraphDependencies, str], str]:
    """Build the dispatch's ``Agent``, tolerating an unresolvable per-agent model override.

    ``model`` is the test seam (a literal ``Model``/string) and wins outright when given —
    ``resolve_model`` is not even consulted. Otherwise a non-empty ``spec_model`` (the AgentSpec's
    per-agent override label) is tried first via the same :func:`resolve_model` helper
    ``main.build_agent`` uses for ``deps.model``.

    Dispatch NEVER fails on a bad label. A label can go bad two ways: :func:`resolve_model` itself
    can raise, OR — for a syntactically plausible hosted ``provider:model`` string it passes straight
    through unresolved — constructing the ``Agent`` on it can raise instead (pydantic_ai's model
    inference rejects an unknown provider only at ``Agent()`` construction, not inside
    ``resolve_model``). Both are caught here as one attempt; either failure falls back to building the
    ``Agent`` on the conversation's model (``deps.model``) plus a note line for the caller to prefix
    onto the report, so the operator sees why the override didn't apply.
    """
    if model is None:
        label = (spec_model or "").strip()
        if label:
            try:
                resolved = resolve_model(label)
                agent: Agent[GraphDependencies, str] = Agent(
                    resolved,
                    deps_type=GraphDependencies,
                    instructions=instructions,
                    capabilities=capabilities,
                )
                return agent, ""
            except Exception as exc:  # noqa: BLE001 — dispatch must never fail on a bad model label.
                logger.warning(
                    "spec model %r unresolvable; falling back to the conversation model: %s",
                    label, exc, exc_info=True,
                )
                note = (
                    f"[Note: this agent's configured model ({label!r}) is unavailable; ran on the "
                    "conversation model instead.]\n\n"
                )
                fallback: Agent[GraphDependencies, str] = Agent(
                    resolve_model(deps.model),
                    deps_type=GraphDependencies,
                    instructions=instructions,
                    capabilities=capabilities,
                )
                return fallback, note
        model = resolve_model(deps.model)
    return (
        Agent(
            model,
            deps_type=GraphDependencies,
            instructions=instructions,
            capabilities=capabilities,
        ),
        "",
    )


async def run_subagent(
    deps: GraphDependencies,
    *,
    instructions: str,
    tool_groups: list[str],
    prompt: str,
    recipients: list[str] | None = None,
    skills: list[str] | None = None,
    request_limit: int | None = None,
    model: Model | str | None = None,
    spec_model: str = "",
    visibility: str = "user_facing",
    agent_id: str = "",
    agent_name: str = "",
    instance_id: str = "",
) -> SubagentOutcome:
    """Run one delegated task to completion and return its outcome. Never raises.

    The sub-agent shares the parent's dependencies (fresh run-scoped dicts, no ontology state
    leaks) and runs on the conversation's model (``deps.model``) unless ``model`` overrides it
    (the test seam) or ``spec_model`` (the AgentSpec's per-agent override label) resolves to one —
    see :func:`_build_dispatch_agent`: an unresolvable ``spec_model`` never fails the dispatch, it
    falls back to the conversation model and prefixes a note onto the returned output. Documents it
    creates are collected onto the outcome so the caller can reference them instead of recreating
    them. ``visibility`` (``"user_facing"``/``"internal"``) rides onto the streamed ``agent_start``
    frame so the UI's reading mode can collapse internal specialists' lanes.

    ``recipients`` are this delegate's agency communication-chart edges. When it has any and the
    depth ceiling (:data:`SWARM_MAX_DEPTH`) is not yet reached, it is granted its own
    ``send_message`` tool so flows can recurse one hop further; its dependencies are stamped with
    the chart position (``agency_recipients``/``agency_depth``) so its own dispatches are enforced
    and bounded.

    When ``deps.event_sink`` is set, the delegate's work is *streamed* and each event is pushed
    onto the sink as a frame tagged with ``agent_id``/``name``/``instance_id`` (plus
    ``agent_start``/``agent_end`` lifecycle frames), so ``stream_run`` can render the sub-agent's
    thinking/tool calls live and coloured. Otherwise the legacy blocking ``agent.run`` path is
    used (CLI / tests). Either way this never raises — a broken delegate becomes
    ``SubagentOutcome.error``.
    """
    documents: list[DocumentInfo] = []
    # Skills assigned to this specialist (swarm orchestrator's choice): grant the load_skill tool,
    # scope the delegate's active skill set to exactly these (so the sandbox mounts only them), and
    # bake their descriptions into the static prompt (sub-agents have no register_system_prompt).
    skill_caps: list[Capability] = []
    if skills:
        skill_caps = build_skills()
        instructions = instructions + await _assigned_skills_block(deps, list(skills))
    sub_deps = replace(
        deps,
        proposed_schemas={},
        proposed_edges={},
        agency_recipients=recipients,
        agency_depth=deps.agency_depth + 1,
        enabled_skills=list(skills or []),
    )
    comms = (
        [build_communication_capability()]
        if _can_delegate(deps.agency_depth, recipients, _effective_max_depth(deps))
        else []
    )
    agent, model_note = _build_dispatch_agent(
        deps,
        model,
        spec_model,
        instructions=instructions,
        capabilities=[
            *capabilities_for(tool_groups),
            *skill_caps,
            *comms,
            _document_collector(documents),
        ],
    )
    limits = UsageLimits(request_limit=request_limit or DEFAULT_REQUEST_LIMIT)

    if deps.event_sink is None:
        # Legacy blocking path: no live trace channel (CLI / non-swarm / tests).
        try:
            result = await agent.run(prompt, deps=sub_deps, usage_limits=limits)
        except Exception as exc:  # noqa: BLE001 — a broken delegate must never abort the orchestrator.
            logger.warning(
                "sub-agent run failed: %s: %s", type(exc).__name__, exc, exc_info=True
            )
            return SubagentOutcome(
                documents=documents,  # whatever it persisted before failing is still real
                error=f"{type(exc).__name__}: {exc}",
            )
        return SubagentOutcome(output=model_note + result.output, documents=documents)

    # Streaming path: relay this delegate's events onto the shared sink, tagged with its identity.
    sink = deps.event_sink

    def emit(frame: dict[str, Any]) -> None:
        # Pushing to the sink must never abort the delegate (tolerance contract). An unbounded
        # asyncio.Queue.put_nowait won't block; we still guard against any unexpected failure.
        try:
            sink.put_nowait({**frame, "agent_id": agent_id, "name": agent_name,
                             "instance_id": instance_id})
        except Exception:  # noqa: BLE001 — a sink hiccup can't be allowed to break the run.
            logger.warning("sub-agent event_sink push failed; dropping frame", exc_info=True)

    output = model_note
    # Repair reasoning leaked across channels via literal <think>/</think> tags (e.g. Ollama
    # qwen3), so a delegate's report text is the answer only, not its trapped chain-of-thought.
    splitter = ReasoningSplitter()

    def route(channel: str, text: str) -> None:
        nonlocal output
        if not text:
            return
        if channel == "text":
            output += text
        emit({"type": channel, "delta": text})

    def namespaced(tool_call_id: Any) -> str:
        # Namespace by instance so the UI's tool_result->tool_call match never collides with
        # the orchestrator or a sibling running the same spec.
        return f"{instance_id}:{'' if tool_call_id is None else tool_call_id}"

    emit({"type": "agent_start", "visibility": visibility})
    try:
        async with agent.run_stream_events(
            prompt, deps=sub_deps, usage_limits=limits
        ) as stream:
            async for event in stream:
                # Shared frame mapping (backend.streaming). skill_use_frame surfaces "Using skill
                # X" the moment a specialist invokes one (tagged via emit like the other frames so
                # it lands in the specialist's bubble). No on_tool_result document frames here —
                # documents ride back on the report and the orchestrator's _document_events path
                # turns them into artifact cards (emitting them here too would double the cards).
                map_stream_event(
                    event,
                    splitter=splitter,
                    emit=emit,
                    route=route,
                    skill_frame=skill_use_frame,
                    tool_call_id=namespaced,
                )
        # Release any partial-tag tail the splitter held back at the very end.
        flush_splitter(splitter, route)
    except Exception as exc:  # noqa: BLE001 — a broken delegate must never abort the orchestrator.
        logger.warning("sub-agent run failed: %s: %s", type(exc).__name__, exc, exc_info=True)
        return SubagentOutcome(
            documents=documents,  # whatever it persisted before failing is still real
            error=f"{type(exc).__name__}: {exc}",
        )
    finally:
        emit({"type": "agent_end"})
    return SubagentOutcome(output=output, documents=documents)
