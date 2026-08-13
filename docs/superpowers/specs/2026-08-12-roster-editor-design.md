# Visual Roster / Org-Chart Editor — Phase 2 of the rowboat adaptation

Date: 2026-08-12. Branch: `feature/roster-editor` (stacked on `feature/turn-traces`, PR #1).

## Purpose

Make the swarm roster a first-class visual, editable org chart — rowboat's editor idea applied to
agent-graph's explicit `AgentSpec.recipients` model (deliberately NOT rowboat's prose-embedded
@mention graph). One surface shows structure (who can message whom), configuration (click-to-edit),
and activity (what each agent did in the latest turn, live and after reload).

## Decisions (user-fixed)

- **Placement**: full-screen dialog, opened from a compact preview card in the ContextPane Agents tab
  (same pattern as the memory graph: `MemoryGraphCard` → `Dialog`).
- **Edge editing**: drag-to-connect on the chart grants A→B messaging; selecting an edge and deleting
  revokes it. The config sheet's "Can message" checkboxes remain as an equivalent input.
- **Activity badges**: included — nodes show the latest turn's per-agent dispatch state.
- **Branch**: stacked on `feature/turn-traces` (uses Phase 1's `flowFromTrace`).
- Zero backend changes: `/api/agents` GET/POST/PATCH/DELETE already suffice.

## Components

| Unit | Responsibility | Depends on |
|---|---|---|
| `frontend/src/swarm/rosterchart.tsx` (new) | Full-screen dialog: ReactFlow canvas + config side sheet; all chart interaction logic | reactflow, `AppContext` (agents, swarmFlow, CRUD actions), `agentconfigform`, `rosterlayout` |
| `frontend/src/swarm/rosterchartcard.tsx` (new) | Compact read-only chart preview in the Agents tab; click/expand opens the dialog | `rosterlayout`, `colorForAgent` |
| `frontend/src/swarm/rosterlayout.ts` (new) | Pure layered top-down layout: orchestrator root, agents ranked by BFS depth over recipients edges (unreachable agents in a final rank); deterministic | none (pure) |
| `frontend/src/panes/agentconfigform.tsx` (new, extraction) | The per-agent edit form body (role, instructions, tools/skills/recipients CheckGroups, save/delete) extracted from `agentroster.tsx`'s `AgentCard`; reused by the tab list (unchanged UX) and the dialog sheet | `AppContext` |
| `frontend/src/panes/agentroster.tsx` (modified) | Keeps the list UX, delegates form body to `agentconfigform`; `NewAgentForm` also exported for the dialog | `agentconfigform` |
| `frontend/src/panes/contextpane.tsx` (modified) | Agents tab gains the preview card above the list | `rosterchartcard` |

## Chart semantics

- **Nodes**: one per `AgentSpec`, labeled name + one-line role, left-accent colored by
  `colorForAgent(agent_id)` (matches chat lanes). A distinguished **Orchestrator** root node
  (not an AgentSpec; subtitle "can message every agent" — its implicit edges are not drawn).
- **Edges**: one per `(A, recipient B)` pair, A→B arrow, "delegates to" semantics. Self-edges and
  duplicates are impossible by construction (recipients is a set of other agents' names).
- **Drag-to-connect** A→B: optimistic add of B to A's recipients + `PATCH /api/agents/{A}`;
  on failure revert and show an inline error strip in the dialog header.
- **Edge delete** (select + Delete key, or the edge's × affordance): same optimistic PATCH pattern
  removing the recipient. Edges from the Orchestrator node cannot exist; connections into it are
  rejected (recipients may only name AgentSpecs).
- **Node click**: opens the agent in the side sheet (`agentconfigform`). Sheet stays in sync with
  chart edits (both go through AppContext state).
- **New agent**: "+" toolbar button opens `NewAgentForm` in the sheet; on create the chart re-lays-out.
- **Delete agent**: confirm dialog; after deletion, any other agent whose recipients named the deleted
  agent gets a cleanup PATCH (the backend does not cascade recipients — verify during implementation;
  if it does, drop the client-side cleanup).
- **Repositioning**: node drag is session-local only (no persistence of positions in Phase 2).

## Activity badges

A small overlay on each node showing the latest turn's dispatch state for that spec:
- Source of truth: `AppContext.swarmFlow` — already maintained live by `useChat.reduceFlow` and
  restored on reload by Phase 1's `flowFromTrace`.
- Mapping: `swarmFlow.agents` values matched by `agentId`; multiple concurrent instances of the same
  spec aggregate (sum `toolCount`, `running` if any instance running).
- Render: spinner while running; "N tools" count; check when done; nothing when the spec didn't run
  in the latest turn. The old hub-and-spoke `SwarmFlowCard` remains untouched.

## Error handling

- All CRUD errors: revert optimistic state, inline error strip (dismissable) in the dialog; never
  block the chart. AppContext CRUD actions already surface errors — reuse their pattern.
- Empty roster (non-swarm users): preview card and dialog show an empty state with the "+" action.

## Testing / verification

No frontend test harness exists. Verification:
- `npm run build` clean (tsc + vite).
- `rosterlayout.ts` is pure and deterministic — structured for future unit tests.
- Manual E2E in the running stack: open chart, create agent, drag A→B, verify checkbox sync in sheet,
  delete edge, delete agent (recipients cleaned), run a swarm turn and watch badges live, reload and
  see badges restored from the persisted trace.
