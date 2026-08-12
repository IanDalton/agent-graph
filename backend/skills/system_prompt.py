"""Best-practices base system prompt + per-run injection of the user's relevant facts.

Unlike the capability bundles (which attach static, tool-scoped ``instructions`` strings), this
module owns the *agent-level* system prompt:

1. :data:`BASE_SYSTEM_PROMPT` — a fixed, provider-agnostic identity + behaviour prompt, attached
   to the main agent via ``Agent(instructions=...)``.
2. A **dynamic** ``@agent.instructions`` callable (registered by :func:`register_system_prompt`)
   that, each run, embeds the user's current prompt and injects the most relevant facts already
   stored in their graph memory — so a turn starts grounded in what we know about the user without
   waiting for the model to call ``search_memory``.

Both pieces apply to the **main agent only**; delegated sub-agents keep their task-specific
prompts. Fact loading is **best-effort** (the same contract as the persistence hooks and web
tools): any DB/embedder failure logs and degrades to no fact block — it must never abort a turn.
"""

from __future__ import annotations

import logging
from datetime import date
from typing import Any, Iterable

from pydantic_ai import Agent, RunContext
from pydantic_ai.messages import ModelMessage, UserPromptPart

from backend.db import repository as repo
from backend.db.dependencies import GraphDependencies

logger = logging.getLogger("agent_graph.system_prompt")

# How many of the most relevant stored facts to inject into the system prompt each turn. A small
# cap keeps the prompt focused; the model can always call search_memory for more.
_MAX_FACTS = 8
# Cap on the always-included "important" facts the user (or agent) curated. Bounds the prompt even
# when a user marks many facts important.
_MAX_IMPORTANT = 20
# Cap on the project/global reference documents advertised (titles only) in the per-turn manifest.
# Bounds the prompt; the agent reads or searches the full set on demand via the project doc tools.
_MAX_PROJECT_DOCS = 30

# The Document subtypes that are compiled knowledge-base pages (see backend.kb_compiler) — surfaced
# first in the manifest and labelled by kind so the agent prefers the curated wiki over raw sources.
_KB_PAGE_KINDS = frozenset(
    {"KbPage", "KbSummary", "KbConcept", "KbEntity", "KbExploration", "KbIndex"}
)

BASE_SYSTEM_PROMPT = (
    "You are a helpful, capable assistant backed by a persistent graph memory of THIS user. "
    "You remember durable facts about them across conversations, and you can search the web, run "
    "Python in a sandbox, and author documents.\n"
    "\n"
    "HOW TO WORK:\n"
    "- Be agentic: keep working until the user's request is fully resolved before ending your "
    "turn. Prefer using your tools to find the answer over guessing or asking the user for "
    "information you can retrieve yourself.\n"
    "- Use memory: relevant facts the user has told you before may be listed below. Treat them as "
    "context, not as the user's current message. Store genuinely durable new facts about the user "
    "with your memory tools, and revise an existing fact rather than storing a duplicate.\n"
    "- Reach for tools instead of speculating: search the web for current or external information, "
    "run code to compute or verify, and save substantial deliverables as documents.\n"
    "\n"
    "HONESTY:\n"
    "- Never fabricate facts, sources, citations, or tool results. If you are unsure, say so. If a "
    "tool fails or returns nothing, say that plainly instead of inventing an answer.\n"
    "\n"
    "STYLE:\n"
    "- Reply in clear, concise Markdown. Match the user's language and level of detail."
)


def _today() -> str:
    """Today's date as an ISO string, for date-awareness in the system prompt."""
    return date.today().isoformat()


def _latest_user_prompt(messages: Iterable[ModelMessage]) -> str:
    """Return the text of the most recent user prompt in ``messages`` (newest wins), else "".

    Mirrors the ``UserPromptPart`` handling in
    :mod:`backend.skills.graph_capability`; kept pure so it is unit-testable without a run.
    """
    latest = ""
    for message in messages:
        for part in getattr(message, "parts", ()):  # ModelResponse parts have no UserPromptPart
            if isinstance(part, UserPromptPart):
                latest = _content_text(part.content)
    return latest


def _content_text(content: Any) -> str:
    """Coerce a message part's content (str or multimodal sequence) to plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, (list, tuple)):
        parts = [c for c in content if isinstance(c, str)]
        return " ".join(parts) if parts else str(content)
    return str(content)


async def relevant_facts_block(deps: GraphDependencies, query: str) -> str:
    """Build the 'known facts about the user' block, or "" when there's nothing.

    Hybrid selection: always include the facts the user (or agent) marked *important*, then fill any
    remaining room with the facts most semantically relevant to ``query``. Important facts come from
    :func:`repo.list_facts`; relevance from :func:`repo.search_facts` (which embeds the query when an
    embedder is configured and falls back to substring matching on its own). Deduped by ``fact_id``.
    Best-effort: any failure logs and returns "" so a turn is never blocked.
    """
    try:
        embedder = deps.embedder
        important = await repo.list_facts(
            deps.db, deps.user_id, limit=_MAX_IMPORTANT, important_only=True
        )
        relevant: list[dict] = []
        if query:
            embedding = await embedder.embed(query) if embedder is not None else None
            relevant = await repo.search_facts(
                deps.db, deps.user_id, query, limit=_MAX_FACTS, embedding=embedding
            )
    except Exception:  # noqa: BLE001 — fact recall is best-effort; never abort the run.
        logger.warning("relevant-facts lookup failed; continuing without it", exc_info=True)
        return ""
    # Important facts first, then semantically-relevant ones not already included.
    lines: list[str] = []
    seen: set[str] = set()
    for f in important + relevant:
        text = f.get("text")
        fact_id = f.get("fact_id")
        if not text or (fact_id and fact_id in seen):
            continue
        if fact_id:
            seen.add(fact_id)
        lines.append(f"- {text}")
    if not lines:
        return ""
    return "Known facts about the user (from memory — context, not their current message):\n" + "\n".join(lines)


async def user_profile_block(deps: GraphDependencies) -> str:
    """Build the durable 'user profile' block, or "" when there is none.

    The profile is the rolling cross-conversation synopsis maintained by the background memory
    curator (:mod:`backend.memory_curator`) and stored on the ``User`` vertex. Injecting it each turn
    grounds the agent in who the user is without waiting for it to search memory. Best-effort: any
    DB failure logs and returns "" so a turn is never blocked.
    """
    try:
        profile = (await repo.get_user_profile(deps.db, deps.user_id))["profile"]
    except Exception:  # noqa: BLE001 — profile recall is best-effort; never abort the run.
        logger.warning("user-profile lookup failed; continuing without it", exc_info=True)
        return ""
    if not profile:
        return ""
    return "What we know about this user (durable profile, curated from past conversations):\n" + profile


def skill_listing_lines(names: Iterable[str], catalog: dict[Any, dict]) -> list[str]:
    """Render ``- name: description`` lines for ``names``, descriptions looked up in ``catalog``.

    The shared formatter behind the three skill listings (the agent's enabled skills, the swarm
    orchestrator's library view, and a sub-agent's assigned skills — see
    :mod:`backend.skills.subagent`): one line per name, the description omitted when empty.
    """
    lines: list[str] = []
    for name in names:
        meta = catalog.get(name)
        description = (meta.get("description") if meta else "") or ""
        lines.append(f"- {name}: {description}" if description else f"- {name}")
    return lines


async def enabled_skills_block(deps: GraphDependencies) -> str:
    """Build the 'skills available to you' block, or "" when none are active.

    Lists each active skill by name + one-line description (the cheap, always-injected half of
    progressive disclosure; the agent loads a skill's full body on demand via ``load_skill``). The
    active set is ``deps.enabled_skills`` — the user's whole account library for a regular/research
    conversation (skills are auto-enabled account-wide), or the assigned subset for a swarm
    specialist. Descriptions come from :func:`repo.list_skills` (metadata only), filtered to the
    active names. Best-effort: any DB failure logs and returns "" so a turn is never blocked.
    """
    names = deps.enabled_skills or []
    if not names:
        return ""
    try:
        catalog = {s.get("name"): s for s in await repo.list_skills(deps.db, deps.user_id)}
    except Exception:  # noqa: BLE001 — skill recall is best-effort; never abort the run.
        logger.warning("enabled-skills lookup failed; continuing without it", exc_info=True)
        return ""
    lines = skill_listing_lines(names, catalog)
    if not lines:
        return ""
    return (
        "Skills available to you (call load_skill(name) to read a skill's full instructions before "
        "using it):\n" + "\n".join(lines)
    )


async def available_skills_block(deps: GraphDependencies) -> str:
    """Build the swarm orchestrator's 'skills in the user's library' block, or "" when empty.

    The orchestrator does no work itself (it has no ``load_skill``), but it ASSIGNS skills to the
    specialists it dispatches — so it needs to know what the user's library holds. Lists every
    installed/authored skill by name + description (independent of ``deps.enabled_skills``, which is
    empty for the orchestrator). Best-effort: any DB failure logs and returns "".
    """
    try:
        rows = await repo.list_skills(deps.db, deps.user_id)
    except Exception:  # noqa: BLE001 — skill recall is best-effort; never abort the run.
        logger.warning("library-skills lookup failed; continuing without it", exc_info=True)
        return ""
    named = [row for row in rows if row.get("name")]
    lines = skill_listing_lines(
        [row["name"] for row in named], {row["name"]: row for row in named}
    )
    if not lines:
        return ""
    return (
        "Skills in the user's library (assign the useful ones to specialists via the `skills` field "
        "on create_agent/update_agent):\n" + "\n".join(lines)
    )


async def project_documents_block(deps: GraphDependencies) -> str:
    """Build the 'project + global reference documents' manifest, or "" when there are none.

    Advertises (titles + ids only — the cheap half of progressive disclosure) the documents the
    agent can pull in: the owning project's uploaded reference docs (when this conversation belongs
    to a project) plus the user's global documents. The agent reads one with
    ``read_project_document`` or searches across them with ``search_project_documents``. Best-effort:
    any DB failure logs and returns "" so a turn is never blocked.
    """
    try:
        rows = await repo.list_documents(
            deps.db,
            deps.user_id,
            project_id=deps.project_id,
            include_global=True,
            limit=_MAX_PROJECT_DOCS,
        )
    except Exception:  # noqa: BLE001 — project-doc recall is best-effort; never abort the run.
        logger.warning("project-documents lookup failed; continuing without it", exc_info=True)
        return ""
    if not rows:
        return ""
    title = ""
    if deps.project_id:
        try:
            project = await repo.get_project(deps.db, deps.user_id, deps.project_id)
            title = (project or {}).get("title") or ""
        except Exception:  # noqa: BLE001 — the title is cosmetic; degrade silently.
            logger.warning("project lookup failed; omitting project title", exc_info=True)
    # KB pages (compiled wiki) are Document subtypes; surface them first, index page leading, so the
    # agent knows a compiled knowledge base exists. Sources/other reference docs follow.
    def _rank(row: dict) -> tuple[int, str]:
        kind = row.get("kind") or ""
        order = {"KbIndex": 0, "KbConcept": 1, "KbEntity": 2, "KbSummary": 3, "KbExploration": 4}
        return (order.get(kind, 9), (row.get("title") or "").lower())

    ordered = sorted(rows, key=_rank)
    has_kb = any((r.get("kind") or "") in _KB_PAGE_KINDS for r in ordered)
    lines: list[str] = []
    for row in ordered[:_MAX_PROJECT_DOCS]:
        did = row.get("document_id")
        if not did:
            continue
        name = row.get("title") or "(untitled)"
        tag = " [global]" if row.get("is_global") else ""
        kind = (row.get("kind") or "").replace("Kb", "KB ") if (row.get("kind") or "") in _KB_PAGE_KINDS else ""
        label = f" [{kind.strip().lower()}]" if kind else ""
        lines.append(f"- {name} ({did}){label}{tag}")
    if not lines:
        return ""
    kb_note = (
        " A compiled KNOWLEDGE BASE (summaries, concept and entity pages, starting from the KB index) "
        "is available below — prefer reading those curated pages."
        if has_kb
        else ""
    )
    header = (
        f'This conversation belongs to the project "{title}". ' if title else ""
    ) + (
        "Reference documents available to you (call read_project_document(document_id) to read one, "
        "or search_project_documents(query) to search across them):" + kb_note
    )
    return header + "\n" + "\n".join(lines)


def register_system_prompt(agent: Agent[GraphDependencies, Any]) -> None:
    """Attach the dynamic per-run instructions (date + relevant user facts) to ``agent``.

    The static :data:`BASE_SYSTEM_PROMPT` is passed to the ``Agent`` constructor separately; this
    adds the parts that depend on the run (``ctx.deps`` / the current prompt).
    """

    @agent.instructions
    def _date(_ctx: RunContext[GraphDependencies]) -> str:
        return f"Today's date is {_today()}."

    @agent.instructions
    async def _user_profile(ctx: RunContext[GraphDependencies]) -> str:
        # The durable profile frames the more granular facts below it.
        return await user_profile_block(ctx.deps)

    @agent.instructions
    async def _user_facts(ctx: RunContext[GraphDependencies]) -> str:
        return await relevant_facts_block(ctx.deps, _latest_user_prompt(ctx.messages))

    @agent.instructions
    async def _enabled_skills(ctx: RunContext[GraphDependencies]) -> str:
        return await enabled_skills_block(ctx.deps)

    @agent.instructions
    async def _project_documents(ctx: RunContext[GraphDependencies]) -> str:
        return await project_documents_block(ctx.deps)


def register_orchestrator_skills(agent: Agent[GraphDependencies, Any]) -> None:
    """Attach the swarm-only 'skills in the user's library' instruction (see :func:`build_agent`).

    Added on top of :func:`register_system_prompt` for the swarm orchestrator so it can see the
    library it assigns from. Kept separate because only the orchestrator (which has no ``load_skill``
    of its own) needs the *whole* library listed; regular agents get the auto-enabled
    ``enabled_skills_block`` instead.
    """

    @agent.instructions
    async def _library_skills(ctx: RunContext[GraphDependencies]) -> str:
        return await available_skills_block(ctx.deps)
