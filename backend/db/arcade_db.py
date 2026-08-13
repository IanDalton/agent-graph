"""Async HTTP client for ArcadeDB.

Wraps the ArcadeDB REST API (https://docs.arcadedb.com/#HTTP-API):

- writes / DDL  -> POST /api/v1/command/{database}
- idempotent reads -> POST /api/v1/query/{database}

Both endpoints accept ``{"language": ..., "command": ..., "params": {...}}`` and
authenticate with HTTP Basic auth. Connection settings come from the environment
with the docker-compose defaults baked in, so a fresh checkout works out of the box.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
from typing import Any

import httpx
from dotenv import load_dotenv

from backend.embeddings import embedding_dimension
from backend.http_retry import request_with_retry

load_dotenv()

logger = logging.getLogger("agent_graph.db")

# Defaults mirror docker-compose.yml (arcadedb service).
DEFAULT_URL = "http://localhost:2480"
# Treated as a *base/prefix*: each user gets their own database named
# ``{DEFAULT_DATABASE}_{sanitized_user_id}_{hash}`` (see ``database_name_for_user``).
DEFAULT_DATABASE = "AgentMemory"
# The server root user; required for schema (DDL) operations and for creating
# databases. The per-database `admin` user from docker-compose cannot do either.
DEFAULT_USER = "root"
DEFAULT_PASSWORD = "playwithdata"

# Characters ArcadeDB database names safely allow.
_SAFE_DB_CHARS = re.compile(r"[^A-Za-z0-9_]")


def database_name_for_user(user_id: str, base: str | None = None) -> str:
    """Return the per-user database name, e.g. ``AgentMemory_u1_3f2a1b9c``.

    Each user is isolated in their own ArcadeDB database so one user's data can
    never appear in another user's queries. The raw ``user_id`` is sanitized to
    the characters ArcadeDB allows, then a short hash of the *original* id is
    appended so two ids that differ only in stripped characters (e.g. ``a.b`` vs
    ``a-b``) still map to distinct databases.
    """
    base = base or os.getenv("ARCADE_DATABASE", DEFAULT_DATABASE)
    sanitized = _SAFE_DB_CHARS.sub("_", user_id).strip("_") or "user"
    digest = hashlib.sha1(user_id.encode("utf-8")).hexdigest()[:8]
    return f"{base}_{sanitized}_{digest}"


class ArcadeClient:
    """Thin async wrapper around the ArcadeDB HTTP API.

    Reuses a single :class:`httpx.AsyncClient`. Call :meth:`aclose` on shutdown,
    or use the client as an async context manager.
    """

    # Databases (keyed by ``url/database``) whose existence + schema have already been ensured in
    # this process. ``ensure_database``/``ensure_schema`` are idempotent but cost ~30 sequential
    # round-trips; without this cache every read request (message load, summary, conversation list)
    # re-ran them, which is what made conversation loading slow. Cleared on process restart, so a
    # redeploy that adds schema still re-ensures.
    _ensured: set[str] = set()

    def __init__(
        self,
        url: str | None = None,
        database: str | None = None,
        user: str | None = None,
        password: str | None = None,
        *,
        timeout: float = 30.0,
        max_retries: int = 5,
        retry_base_delay: float = 0.1,
        retry_max_delay: float = 5.0,
    ) -> None:
        self.url = (url or os.getenv("ARCADE_URL", DEFAULT_URL)).rstrip("/")
        self.database = database or os.getenv("ARCADE_DATABASE", DEFAULT_DATABASE)
        user = user or os.getenv("ARCADE_USER", DEFAULT_USER)
        password = password or os.getenv("ARCADE_PASSWORD", DEFAULT_PASSWORD)
        # ArcadeDB answers 503 when momentarily overloaded (e.g. a burst of fact
        # writes in one turn) or while a freshly created database is opening.
        # These are transient, so retry the request with exponential backoff.
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay
        self.retry_max_delay = retry_max_delay
        self._client = httpx.AsyncClient(
            base_url=self.url,
            auth=(user, password),
            timeout=timeout,
            headers={"Content-Type": "application/json"},
        )

    async def __aenter__(self) -> "ArcadeClient":
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _post(self, endpoint: str, sql: str, params: dict[str, Any] | None) -> list[dict[str, Any]]:
        body: dict[str, Any] = {"language": "sql", "command": sql}
        if params:
            body["params"] = params
        resp = await self._request_with_retry(f"/api/v1/{endpoint}/{self.database}", body)
        # ArcadeDB returns {"result": [...]} for both command and query.
        return resp.json().get("result", [])

    async def _request_with_retry(self, path: str, body: dict[str, Any]) -> httpx.Response:
        """POST ``body`` to ``path``, retrying transient failures with capped exponential backoff.

        Transient = a 503 (ArcadeDB's "try again shortly": overloaded, or a database still opening)
        or a connection/read transport error. Every other HTTP status is raised immediately. Each
        retry and the final give-up are logged so overload is visible instead of silent.
        """
        return await request_with_retry(
            lambda: self._client.post(path, json=body),
            max_retries=self.max_retries,
            base_delay=self.retry_base_delay,
            max_delay=self.retry_max_delay,
            retryable_status=lambda status: status == 503,
            logger=logger,
            label="ArcadeDB",
            target=path,
            log_status_retries=True,
            log_give_up=True,
            status_error_message=f"503 Service Unavailable for {path}",
        )

    async def _server_command(self, command: str) -> dict[str, Any]:
        """Run a server-level command (``create database``, ``drop database``, ...).

        Hits ``POST /api/v1/server`` which requires the server root user.
        """
        resp = await self._client.post("/api/v1/server", json={"command": command})
        resp.raise_for_status()
        return resp.json()

    async def database_exists(self) -> bool:
        """True if the configured database already exists on the server."""
        resp = await self._client.get(f"/api/v1/exists/{self.database}")
        resp.raise_for_status()
        return bool(resp.json().get("result", False))

    @property
    def _ensure_key(self) -> str:
        return f"{self.url}/{self.database}"

    async def ensure_database(self) -> None:
        """Create the configured database if it does not yet exist. Idempotent.

        Per-user isolation: each user's :class:`ArcadeClient` points at its own
        database, created on first use. Requires the server root user.

        Skips the existence check entirely once this database has been ensured in this process
        (see :attr:`_ensured`), so repeated requests don't pay the round-trip.
        """
        if self._ensure_key in ArcadeClient._ensured:
            return
        if not await self.database_exists():
            await self._server_command(f"create database {self.database}")

    async def command(self, sql: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """Run a write/DDL statement against the configured database."""
        return await self._post("command", sql, params)

    async def query(self, sql: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """Run an idempotent (read-only) query. The endpoint itself rejects mutations."""
        return await self._post("query", sql, params)

    async def ensure_schema(self) -> None:
        """Create the vertex/edge types and indexes the agent relies on.

        Idempotent: every statement uses ``IF NOT EXISTS`` so it is safe to call
        on every startup. Cached per process (see :attr:`_ensured`): the ~30 DDL round-trips run
        once per database, not on every request.
        """
        if self._ensure_key in ArcadeClient._ensured:
            return
        statements = [
            # Vertex types (`IF NOT EXISTS` is a suffix in ArcadeDB SQL).
            "CREATE VERTEX TYPE User IF NOT EXISTS",
            "CREATE VERTEX TYPE Conversation IF NOT EXISTS",
            "CREATE VERTEX TYPE Message IF NOT EXISTS",
            # One vertex per run: the serialized Pydantic AI messages (tool calls + returns
            # included) for faithful conversation replay. See repository.append_run_messages.
            "CREATE VERTEX TYPE RunMessages IF NOT EXISTS",
            # One vertex per completed assistant turn: the JSON frames of its stream (thinking/
            # tool_call/tool_result/text/…), joined to Message rows via turn_id, so the web UI can
            # replay a turn's full agent activity after reload. See repository.append_turn_trace.
            "CREATE VERTEX TYPE TurnTrace IF NOT EXISTS",
            "CREATE VERTEX TYPE Fact IF NOT EXISTS",
            "CREATE VERTEX TYPE LogEntry IF NOT EXISTS",
            # Agent-authored documents (reports, notes, code listings) surfaced in the web UI's
            # Documents tab; text-based ones are user-editable there. See repository.create_document.
            "CREATE VERTEX TYPE Document IF NOT EXISTS",
            # Swarm sub-agent definitions (name, role, system prompt, tool grants) — the roster the
            # swarm orchestrator builds and dispatches. See repository.create_agent_spec.
            "CREATE VERTEX TYPE AgentSpec IF NOT EXISTS",
            # Marketplace skills synced from the Anthropic Agent Skills catalog: a skill's
            # instructions body + its bundled files, enabled per-conversation. See repository.create_skill.
            "CREATE VERTEX TYPE Skill IF NOT EXISTS",
            # Projects group conversations under a shared system prompt + uploaded reference
            # documents the agent can query across the group. See repository.create_project.
            "CREATE VERTEX TYPE Project IF NOT EXISTS",
            # Knowledge-base artifacts (OpenKB-style wiki) — vertex types that EXTEND Document so
            # they inherit its document_id/embedding/project_id properties + indexes and resolve
            # polymorphically in every SELECT FROM Document (the Documents UI, search_documents and
            # the vector index keep working unchanged). The vertex TYPE itself encodes the kind, so
            # no extra "kind" column is needed; @type is read back. See backend.kb_compiler.
            #   KbSource  = an uploaded reference doc (the KB's raw material)
            #   KbPage    = base for every generated wiki page; its subtypes are the page kinds.
            "CREATE VERTEX TYPE KbSource IF NOT EXISTS EXTENDS Document",
            "CREATE VERTEX TYPE KbPage IF NOT EXISTS EXTENDS Document",
            "CREATE VERTEX TYPE KbSummary IF NOT EXISTS EXTENDS KbPage",
            "CREATE VERTEX TYPE KbConcept IF NOT EXISTS EXTENDS KbPage",
            "CREATE VERTEX TYPE KbEntity IF NOT EXISTS EXTENDS KbPage",
            "CREATE VERTEX TYPE KbExploration IF NOT EXISTS EXTENDS KbPage",
            "CREATE VERTEX TYPE KbIndex IF NOT EXISTS EXTENDS KbPage",
            # Edge types
            "CREATE EDGE TYPE HAS_CONVERSATION IF NOT EXISTS",
            "CREATE EDGE TYPE HAS_MESSAGE IF NOT EXISTS",
            "CREATE EDGE TYPE HAS_RUN_MESSAGES IF NOT EXISTS",
            # Links the Conversation to its per-turn stream traces.
            "CREATE EDGE TYPE HAS_TURN_TRACE IF NOT EXISTS",
            "CREATE EDGE TYPE KNOWS IF NOT EXISTS",
            "CREATE EDGE TYPE LOGGED IF NOT EXISTS",
            "CREATE EDGE TYPE HAS_DOCUMENT IF NOT EXISTS",
            # Links the User to agent-created instance nodes (see repository.create_node).
            "CREATE EDGE TYPE HAS_NODE IF NOT EXISTS",
            # Links the User to their swarm sub-agent definitions.
            "CREATE EDGE TYPE HAS_AGENT IF NOT EXISTS",
            # Links the User to their synced marketplace skills.
            "CREATE EDGE TYPE HAS_SKILL IF NOT EXISTS",
            # Links the User to their projects (HAS_DOCUMENT is reused to link a Project to its
            # uploaded reference documents — edge types aren't endpoint-typed in ArcadeDB).
            "CREATE EDGE TYPE HAS_PROJECT IF NOT EXISTS",
            # Cross-links between knowledge-base pages (concept->entity, summary->concept, …). The
            # compiler also writes Obsidian-style [[wikilinks]] in bodies; this edge is the
            # graph-traversable form. Endpoints are Document subtypes (Kb* pages).
            "CREATE EDGE TYPE KB_LINK IF NOT EXISTS",
            # A source document's generated summary: KbSource -HAS_SUMMARY-> KbSummary.
            "CREATE EDGE TYPE HAS_SUMMARY IF NOT EXISTS",
            # Provenance: which source(s) a KB page was derived from / mentions.
            # KbSummary|KbConcept|KbEntity -MENTIONS-> KbSource. Makes "which docs mention X" a 1-hop query.
            "CREATE EDGE TYPE MENTIONS IF NOT EXISTS",
            # Key properties + unique indexes (enable lookups and uniqueness).
            "CREATE PROPERTY User.user_id IF NOT EXISTS STRING",
            "CREATE INDEX IF NOT EXISTS ON User (user_id) UNIQUE",
            "CREATE PROPERTY Conversation.conversation_id IF NOT EXISTS STRING",
            "CREATE INDEX IF NOT EXISTS ON Conversation (conversation_id) UNIQUE",
            "CREATE PROPERTY Message.message_id IF NOT EXISTS STRING",
            "CREATE INDEX IF NOT EXISTS ON Message (message_id) UNIQUE",
            "CREATE PROPERTY RunMessages.run_id IF NOT EXISTS STRING",
            "CREATE INDEX IF NOT EXISTS ON RunMessages (run_id) UNIQUE",
            "CREATE PROPERTY RunMessages.conversation_id IF NOT EXISTS STRING",
            "CREATE INDEX IF NOT EXISTS ON RunMessages (conversation_id) NOTUNIQUE",
            "CREATE PROPERTY TurnTrace.trace_id IF NOT EXISTS STRING",
            "CREATE INDEX IF NOT EXISTS ON TurnTrace (trace_id) UNIQUE",
            "CREATE PROPERTY TurnTrace.conversation_id IF NOT EXISTS STRING",
            "CREATE INDEX IF NOT EXISTS ON TurnTrace (conversation_id) NOTUNIQUE",
            "CREATE PROPERTY TurnTrace.turn_id IF NOT EXISTS STRING",
            "CREATE INDEX IF NOT EXISTS ON TurnTrace (turn_id) NOTUNIQUE",
            "CREATE PROPERTY TurnTrace.frames IF NOT EXISTS STRING",
            "CREATE PROPERTY TurnTrace.created_at IF NOT EXISTS STRING",
            "CREATE PROPERTY Fact.fact_id IF NOT EXISTS STRING",
            "CREATE INDEX IF NOT EXISTS ON Fact (fact_id) UNIQUE",
            "CREATE PROPERTY LogEntry.log_id IF NOT EXISTS STRING",
            "CREATE INDEX IF NOT EXISTS ON LogEntry (log_id) UNIQUE",
            "CREATE PROPERTY Document.document_id IF NOT EXISTS STRING",
            "CREATE INDEX IF NOT EXISTS ON Document (document_id) UNIQUE",
            "CREATE PROPERTY Document.conversation_id IF NOT EXISTS STRING",
            "CREATE INDEX IF NOT EXISTS ON Document (conversation_id) NOTUNIQUE",
            "CREATE PROPERTY Document.user_id IF NOT EXISTS STRING",
            "CREATE INDEX IF NOT EXISTS ON Document (user_id) NOTUNIQUE",
            "CREATE PROPERTY AgentSpec.agent_id IF NOT EXISTS STRING",
            "CREATE INDEX IF NOT EXISTS ON AgentSpec (agent_id) UNIQUE",
            "CREATE PROPERTY AgentSpec.user_id IF NOT EXISTS STRING",
            "CREATE INDEX IF NOT EXISTS ON AgentSpec (user_id) NOTUNIQUE",
            # The agency communication chart: the names of teammates this specialist may
            # send_message to. Missing/NULL on pre-agency rows reads back as no edges (a leaf).
            "CREATE PROPERTY AgentSpec.recipients IF NOT EXISTS LIST",
            # The marketplace skills granted to this specialist (by name). Missing/NULL ⇒ none.
            "CREATE PROPERTY AgentSpec.skills IF NOT EXISTS LIST",
            # Orchestration enrichment (additive, tolerant defaults — see repository._normalize_agent_spec):
            # few-shot examples appended to the prompt, reading-mode visibility, per-agent model override.
            "CREATE PROPERTY AgentSpec.examples IF NOT EXISTS STRING",
            "CREATE PROPERTY AgentSpec.output_visibility IF NOT EXISTS STRING",
            "CREATE PROPERTY AgentSpec.model IF NOT EXISTS STRING",
            "CREATE PROPERTY Skill.skill_id IF NOT EXISTS STRING",
            "CREATE INDEX IF NOT EXISTS ON Skill (skill_id) UNIQUE",
            "CREATE PROPERTY Skill.user_id IF NOT EXISTS STRING",
            "CREATE INDEX IF NOT EXISTS ON Skill (user_id) NOTUNIQUE",
            # Projects: a per-user container grouping conversations + reference documents.
            "CREATE PROPERTY Project.project_id IF NOT EXISTS STRING",
            "CREATE INDEX IF NOT EXISTS ON Project (project_id) UNIQUE",
            "CREATE PROPERTY Project.user_id IF NOT EXISTS STRING",
            "CREATE INDEX IF NOT EXISTS ON Project (user_id) NOTUNIQUE",
            # Knowledge-base compilation status surfaced in the UI: kb_status is
            # 'idle'/'compiling'/'error' (NULL/absent ⇒ never compiled) and kb_compiled_at is the
            # ISO timestamp of the last successful build. See backend.kb_compiler.
            "CREATE PROPERTY Project.kb_status IF NOT EXISTS STRING",
            "CREATE PROPERTY Project.kb_compiled_at IF NOT EXISTS STRING",
            # A conversation's owning project (NULL/absent ⇒ ungrouped) and a document's owning
            # project (set on project-scoped uploads instead of conversation_id). Both NOTUNIQUE.
            "CREATE PROPERTY Conversation.project_id IF NOT EXISTS STRING",
            "CREATE INDEX IF NOT EXISTS ON Conversation (project_id) NOTUNIQUE",
            "CREATE PROPERTY Document.project_id IF NOT EXISTS STRING",
            "CREATE INDEX IF NOT EXISTS ON Document (project_id) NOTUNIQUE",
            # Non-unique lookup indexes used by the repository queries.
            "CREATE PROPERTY Message.conversation_id IF NOT EXISTS STRING",
            "CREATE INDEX IF NOT EXISTS ON Message (conversation_id) NOTUNIQUE",
            "CREATE PROPERTY Message.user_id IF NOT EXISTS STRING",
            "CREATE INDEX IF NOT EXISTS ON Message (user_id) NOTUNIQUE",
            # Stamps the turn that produced this message so the reload path can join the TurnTrace.
            # No index: only ever looked up via the owning Message row, never queried on its own.
            "CREATE PROPERTY Message.turn_id IF NOT EXISTS STRING",
            "CREATE PROPERTY Fact.user_id IF NOT EXISTS STRING",
            "CREATE INDEX IF NOT EXISTS ON Fact (user_id) NOTUNIQUE",
            # Whether a fact is included in the agent's per-turn context. Default-true semantics:
            # reads treat a missing/NULL value as important, so existing facts need no backfill.
            "CREATE PROPERTY Fact.important IF NOT EXISTS BOOLEAN",
        ]
        # Semantic search: when an embedding dimension is configured, give Fact a vector property and
        # an HNSW (LSM_VECTOR) index so search_facts can rank by similarity. ARRAY_OF_FLOATS (not
        # `LIST OF FLOAT`) is required — verified against ArcadeDB, a bound JSON array binds as
        # ARRAY_OF_FLOATS and a `LIST OF FLOAT` property rejects it. buildGraphNow:false because a
        # fresh per-user DB is empty; the graph builds lazily on the first vectorNeighbors query.
        dim = embedding_dimension()
        if dim:
            metadata = (
                f"METADATA {{\"dimensions\": {dim}, \"similarity\": \"COSINE\", \"buildGraphNow\": false}}"
            )
            statements += [
                "CREATE PROPERTY Fact.embedding IF NOT EXISTS ARRAY_OF_FLOATS",
                f"CREATE INDEX IF NOT EXISTS ON Fact (embedding) LSM_VECTOR {metadata}",
                # Messages get the same vector treatment so search_messages can rank conversation
                # history by similarity (with a LIKE fallback), mirroring the Fact contract.
                "CREATE PROPERTY Message.embedding IF NOT EXISTS ARRAY_OF_FLOATS",
                f"CREATE INDEX IF NOT EXISTS ON Message (embedding) LSM_VECTOR {metadata}",
                # Documents get the same treatment so search_documents can semantically rank a
                # project's (and the user's global) reference docs, with a LIKE fallback.
                "CREATE PROPERTY Document.embedding IF NOT EXISTS ARRAY_OF_FLOATS",
                f"CREATE INDEX IF NOT EXISTS ON Document (embedding) LSM_VECTOR {metadata}",
            ]
        for stmt in statements:
            await self.command(stmt)
        # Both existence and schema are now guaranteed for this database in this process.
        ArcadeClient._ensured.add(self._ensure_key)
