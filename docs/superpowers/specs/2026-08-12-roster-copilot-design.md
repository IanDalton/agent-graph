# Roster Copilot — Phase 3 of the rowboat adaptation

Date: 2026-08-12. Branch: `feature/roster-copilot` (stacked on `feature/gpu-autodetect` → PR #4 → #2 → #1).

## Purpose

A copilot chat inside the org-chart editor (rowboat's editor+copilot side-by-side pattern): the user
describes what they want ("add a data-analyst that the team-lead can dispatch"), the copilot streams
reasoning and **proposal cards** (create / edit / delete agent), and Apply mutates the roster through
the existing CRUD — with the chart visibly updating.

## Decisions (user-fixed)

- **Placement**: inside the roster chart dialog; the right panel toggles Config ⇄ Copilot.
- **Protocol**: proposal TOOLS on a dedicated Pydantic AI agent (schema-validated, streamed as the
  existing `tool_call` frames) — NOT rowboat's fenced-markdown `copilot_change` parsing, which is
  fragile on local 7B–30B models.
- Ephemeral chat per dialog session; no persistence, no Conversation rows.

## Backend

### `backend/skills/copilot_capability.py` (new)

- `build_copilot_agent(model, agents, tool_groups, skills) -> Agent` — a fresh single-purpose agent
  per request (mirrors `run_subagent`'s construction style, no persistence hooks, no memory).
  System prompt sections: role ("you design this user's agent roster; you PROPOSE, never apply"),
  the current roster as JSON (name/role/instructions/tools/skills/recipients per agent),
  the `TOOL_GROUPS` catalog with descriptions, the skill library (name + description), and design
  guidance (single-purpose agents, minimal grants, self-contained instructions, chart shape).
- Three tools, **validate-only, never mutate**; each returns the normalized proposal payload the
  frontend renders, or raises `ModelRetry` with a specific message so the model corrects itself:
  - `propose_create_agent(name, role, instructions, tools, skills, recipients, change_description)`
    — kebab-name regex (same as NewAgentForm: `^[a-z][a-z0-9-]{1,39}$`), name not taken, every tool
    in TOOL_GROUPS, every skill in the library, every recipient an existing agent name (or one
    proposed earlier THIS RUN — track proposed names in a run-scoped set, like the ontology
    pipeline's proposed_schemas pattern).
  - `propose_update_agent(name, changes, change_description)` — target exists (by name or id);
    `changes` is a partial dict over role/instructions/tools/skills/recipients validated the same
    way; empty changes rejected.
  - `propose_delete_agent(name, change_description)` — target exists; the payload includes which
    other agents currently list it as a recipient (the UI shows the cascade warning; the client-side
    cleanup from Phase 2 handles it on apply).
- Bounded: `UsageLimits(request_limit=COPILOT_REQUEST_LIMIT)` (default 15, env-overridable).

### `POST /api/copilot/stream` (in `backend/api.py`)

Request: `{ user_id, messages: [{role: "user"|"assistant", content: str}, ...], model?, effort? }` —
the whole chat history each turn (stateless server). The handler loads the roster + skills + config,
builds the copilot agent, and streams via the exact `_sse` + `map_stream_event` infra `chat_stream`
uses (thinking/text/tool_call/tool_result/final/error frames). Nothing is persisted. Tolerant: DB
failures loading roster context degrade to empty sections, never a 500.

## Frontend

### Dialog integration (`frontend/src/swarm/rosterchart.tsx`, modified)

Header gains a right-panel toggle (Config ⇄ Copilot, lucide `Bot`/`Settings2` segmented control).
Copilot state (messages, streaming) lives in `rosterchart.tsx` so it survives panel toggles but
resets when the dialog closes. Node-click while in Copilot view switches to Config (existing
behavior priority); a "back to copilot" affordance is the same toggle.

### `frontend/src/swarm/copilotpanel.tsx` (new)

Message list + composer (Textarea + send, Enter submits, Escape does NOT close the dialog while the
composer is focused — stopPropagation). Streams through `readSseStream`/`streamChat`-style fetch
(reuse `frontend/src/api/stream.ts` helpers with the new endpoint; AbortController stop button).
Frames fold with the existing `foldevents.applyEvent` into a local message's steps: thinking →
ThinkingBlock, text → markdown, `tool_call` for propose_* → an action card (below), other frames
ignored. Errors → inline notice in the panel.

### `frontend/src/swarm/copilotactioncard.tsx` (new)

- Card per proposal: blue left-accent create / amber edit / red delete (the RosterChip/DispatchPill
  Tailwind vocabulary); title `Create|Edit|Delete agent: <name>`; the change_description as body.
- **Edit cards** show a field-level diff computed against the live `agents` from AppContext:
  changed fields only, old → new (truncated instructions with expand). **Delete cards** list the
  agents whose recipients reference the target.
- **Stale detection**: the card captures the target's `updated_at` at render; if the live agent has
  changed since (or was deleted / name taken for creates), show an amber "roster changed — review
  before applying" note; Apply still allowed after the warning.
- **Apply**: create → `createAgent` (try/catch); edit → `updateAgent(id, changes)` (boolean); delete
  → the dialog's existing `removeAgent` cleanup path (confirm + recipients cleanup). Success flips
  the card to "Applied ✓" (disabled); failure → the dialog error strip via the existing `onError`
  wiring. No auto-apply, no Apply All (YAGNI).

## Error handling

- Proposal tools reject invalid payloads with ModelRetry — the model corrects within the run.
- Stream failure → error frame → inline panel notice; partial cards stay usable.
- Apply failures reuse Phase 2's error strip; optimistic rollback already handled by AppContext.

## Testing

- Backend: unit tests per tool validation rule (name regex, collisions, unknown tool/skill/recipient,
  update-target-missing, delete-cascade payload) via direct tool invocation with a stub roster;
  endpoint test with FunctionModel streaming a propose_create_agent call end-to-end (frames arrive,
  nothing persisted).
- Frontend: `npx tsc --noEmit` + `npm run build`; manual E2E: open dialog → Copilot → ask for a new
  agent → card streams in → Apply → node appears in chart; edit + delete flows; stale warning after
  editing the same agent in Config view.
