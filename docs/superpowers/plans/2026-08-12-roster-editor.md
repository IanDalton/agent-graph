# Visual Roster / Org-Chart Editor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A full-screen, editable ReactFlow org chart of the swarm roster (nodes = AgentSpec, edges = recipients) with drag-to-connect edge editing, click-to-edit config sheet, and live/last-turn activity badges.

**Architecture:** Frontend-only (the `/api/agents` CRUD and `AppContext` actions already exist). A pure layout module computes layered positions; a dialog component owns all chart interactivity; the existing per-agent form is extracted for reuse in the dialog's side sheet; a compact preview card lives in the ContextPane Agents tab. Spec: `docs/superpowers/specs/2026-08-12-roster-editor-design.md`.

**Tech Stack:** React 18 + TypeScript + Vite, reactflow (existing dep), shadcn/Tailwind, lucide-react.

## Global Constraints

- **Zero backend changes.** Verified: `delete_agent_spec` does NOT cascade other agents' `recipients` — the dialog must clean them client-side after a delete.
- **Lowercase filenames** (case-folding filesystem gotcha).
- **No new dependencies**; literal Tailwind class strings only (JIT purge).
- Existing interfaces (do not change their signatures):
  - `AgentSpec { agent_id: string; name: string; role: string; instructions: string; tools: string[]; skills: string[]; recipients: string[] }` — `recipients` holds agent **names**, not ids (`frontend/src/types.ts:67`).
  - `useApp()` provides `agents: AgentSpec[]`, `refreshAgents(): Promise<void>`, `createAgent(agent: Omit<AgentSpec,"agent_id">): Promise<void>`, `updateAgent(agentId: string, patch: Partial<Omit<AgentSpec,"agent_id"|"name">>): Promise<void>` (already optimistic with rollback), `deleteAgent(agentId: string): Promise<void>`, `swarmFlow: SwarmFlowState | null` (`frontend/src/state/appcontext.tsx:159-163`).
  - `SwarmFlowState = { active: boolean; agents: Record<string /*instanceId*/, { agentId: string; name: string; instanceId: string; status: "running"|"done"; toolCount: number }> }` (`frontend/src/types.ts`).
  - `colorForAgent(agentId: string)` returns a stable color record including `.hsl` (`frontend/src/swarm/agentcolors.ts`).
- Null-tolerance: legacy specs may have `tools`/`skills`/`recipients` as null — normalize with `?? []` everywhere (see `agentroster.tsx:12-16`).
- Verification commands (no frontend test harness exists): `cd frontend && npx tsc --noEmit` per task, `npm run build` before each commit.

---

### Task 1: Pure layout + activity aggregation (`rosterlayout.ts`)

**Files:**
- Create: `frontend/src/swarm/rosterlayout.ts`

**Interfaces:**
- Consumes: `AgentSpec`, `SwarmFlowState` from `@/types`.
- Produces (later tasks rely on these exact names):
  - `export const ORCHESTRATOR_NODE_ID = "__orchestrator__";`
  - `export function layoutRoster(agents: AgentSpec[]): Map<string, { x: number; y: number }>` — keyed by `agent_id` plus `ORCHESTRATOR_NODE_ID`.
  - `export function rosterEdges(agents: AgentSpec[]): Array<{ id: string; sourceId: string; targetId: string }>` — one entry per (agent A, recipient name B) pair resolvable to an existing agent; `id` is `` `${A.agent_id}->${B.agent_id}` ``.
  - `export function aggregateSwarmFlow(flow: SwarmFlowState | null): Map<string, { running: boolean; toolCount: number }>` — keyed by `agentId`, aggregating instances (sum toolCount, running if any running).

- [ ] **Step 1: Implement the module**

```ts
import type { AgentSpec, SwarmFlowState } from "@/types";

export const ORCHESTRATOR_NODE_ID = "__orchestrator__";

const X_GAP = 220;
const Y_GAP = 120;

/** Resolve recipients (names) to agent ids; silently drops names with no matching spec. */
export function rosterEdges(agents: AgentSpec[]) {
  const byName = new Map(agents.map((a) => [a.name, a]));
  const edges: Array<{ id: string; sourceId: string; targetId: string }> = [];
  for (const a of agents) {
    for (const name of a.recipients ?? []) {
      const target = byName.get(name);
      if (target && target.agent_id !== a.agent_id) {
        edges.push({ id: `${a.agent_id}->${target.agent_id}`, sourceId: a.agent_id, targetId: target.agent_id });
      }
    }
  }
  return edges;
}

/** Layered top-down layout: orchestrator rank 0; roots (agents no one messages) rank 1;
 *  BFS over recipients edges below; cycle/unreachable leftovers in a final rank.
 *  Deterministic: agents sorted by name within a rank. */
export function layoutRoster(agents: AgentSpec[]): Map<string, { x: number; y: number }> {
  const edges = rosterEdges(agents);
  const targets = new Set(edges.map((e) => e.targetId));
  const out = new Map<string, string[]>();
  for (const e of edges) out.set(e.sourceId, [...(out.get(e.sourceId) ?? []), e.targetId]);

  const rank = new Map<string, number>();
  const roots = agents.filter((a) => !targets.has(a.agent_id));
  let frontier = roots.map((a) => a.agent_id);
  frontier.forEach((id) => rank.set(id, 1));
  let depth = 1;
  while (frontier.length > 0) {
    depth += 1;
    const next: string[] = [];
    for (const id of frontier) {
      for (const t of out.get(id) ?? []) {
        if (!rank.has(t)) {
          rank.set(t, depth);
          next.push(t);
        }
      }
    }
    frontier = next;
  }
  const maxRank = Math.max(1, ...rank.values());
  for (const a of agents) if (!rank.has(a.agent_id)) rank.set(a.agent_id, maxRank + 1); // cycles/orphans

  // Group by rank, sort by name, centre each row around x=0.
  const rows = new Map<number, AgentSpec[]>();
  for (const a of agents) {
    const r = rank.get(a.agent_id)!;
    rows.set(r, [...(rows.get(r) ?? []), a]);
  }
  const pos = new Map<string, { x: number; y: number }>();
  pos.set(ORCHESTRATOR_NODE_ID, { x: 0, y: 0 });
  for (const [r, row] of rows) {
    row.sort((a, b) => a.name.localeCompare(b.name));
    row.forEach((a, i) => {
      pos.set(a.agent_id, { x: (i - (row.length - 1) / 2) * X_GAP, y: r * Y_GAP });
    });
  }
  return pos;
}

/** Latest-turn activity per SPEC (multiple concurrent instances aggregate). */
export function aggregateSwarmFlow(flow: SwarmFlowState | null) {
  const acc = new Map<string, { running: boolean; toolCount: number }>();
  if (!flow) return acc;
  for (const inst of Object.values(flow.agents)) {
    const prev = acc.get(inst.agentId) ?? { running: false, toolCount: 0 };
    acc.set(inst.agentId, {
      running: prev.running || inst.status === "running",
      toolCount: prev.toolCount + inst.toolCount,
    });
  }
  return acc;
}
```

- [ ] **Step 2: Verify types**

Run: `cd frontend && npx tsc --noEmit` — Expected: clean.

- [ ] **Step 3: Commit**

```bash
git add frontend/src/swarm/rosterlayout.ts
git commit -m "feat: pure roster layout + swarm-flow aggregation helpers"
```

---

### Task 2: Extract the agent config form (`agentconfigform.tsx`)

**Files:**
- Create: `frontend/src/panes/agentconfigform.tsx`
- Modify: `frontend/src/panes/agentroster.tsx`

**Interfaces:**
- Consumes: `useApp()` CRUD actions; `AgentSpec`.
- Produces:
  - `export function AgentConfigForm({ agent }: { agent: AgentSpec })` — the editable body currently inlined in `AgentCard` (`agentroster.tsx:80-175`): role input, Tools/Skills/Can-message `CheckGroup`s, instructions textarea, dirty-tracked Save calling `updateAgent(agent.agent_id, { role, instructions, tools, skills, recipients })`. **Must reset its local state when `agent` prop changes** (key the internal state off `agent.agent_id + agent.updated_at`, or use a `useEffect` reset) — the dialog reuses one mounted form across node clicks, unlike the list where each card owns one agent.
  - `export function NewAgentForm({ onCreated }: { onCreated?: () => void })` — moved from `agentroster.tsx:180-263`, unchanged except the optional `onCreated` callback invoked after a successful create.
  - `CheckGroup`, `sameSet`, `toggle` move into `agentconfigform.tsx` (they are only used by the form).

- [ ] **Step 1: Create `agentconfigform.tsx`** by moving `CheckGroup`/`sameSet`/`toggle`, the `AgentCard` body (as `AgentConfigForm`), and `NewAgentForm` out of `agentroster.tsx`. Preserve all Tailwind classes and behavior byte-for-byte; the only new code is the prop-change reset and the `onCreated` hook.

- [ ] **Step 2: Rewire `agentroster.tsx`**: `AgentCard` keeps its collapsible header/delete button and renders `<AgentConfigForm agent={agent} />` when open; the list's `<NewAgentForm />` usage keeps working (no `onCreated`).

- [ ] **Step 3: Verify** — `cd frontend && npx tsc --noEmit` clean; `npm run build` clean; roster tab behavior unchanged by inspection of the diff (pure extraction).

- [ ] **Step 4: Commit**

```bash
git add frontend/src/panes/agentconfigform.tsx frontend/src/panes/agentroster.tsx
git commit -m "refactor: extract AgentConfigForm + NewAgentForm for reuse by the roster chart"
```

---

### Task 3: The org-chart editor dialog (`rosterchart.tsx`)

**Files:**
- Create: `frontend/src/swarm/rosterchart.tsx`

**Interfaces:**
- Consumes: Task 1's `layoutRoster`/`rosterEdges`/`aggregateSwarmFlow`/`ORCHESTRATOR_NODE_ID`; Task 2's `AgentConfigForm`/`NewAgentForm`; `useApp()` (`agents`, `refreshAgents`, `updateAgent`, `deleteAgent`, `swarmFlow`); `colorForAgent`; the `Dialog` component used by the memory graph (see `frontend/src/panes/graphpane.tsx` for the exact expand-to-dialog pattern to copy).
- Produces: `export function RosterChart({ open, onClose }: { open: boolean; onClose: () => void })`.

- [ ] **Step 1: Build the dialog skeleton** — full-screen `Dialog` (copy `graphpane.tsx`'s pattern) containing a flex row: chart area (`flex-1`) and a 320px right sheet. Header: title "Agent org chart", a `+ New agent` button (opens `NewAgentForm` in the sheet), a dismissable error strip slot, close button. Call `refreshAgents()` on open (`useEffect` on `open`).

- [ ] **Step 2: Derive ReactFlow nodes/edges** with `useMemo` over `agents`, `swarmFlow`, and a `positions` state:

```tsx
// positions: session-local drag overrides, Map<agent_id, {x,y}>; initialised from layoutRoster(agents)
// and re-seeded when the agent set changes (new/deleted agents), preserving existing overrides.
const activity = aggregateSwarmFlow(swarmFlow);
const nodes: Node[] = [orchestratorNode(), ...agents.map((a) => ({
  id: a.agent_id,
  position: positions.get(a.agent_id) ?? { x: 0, y: 0 },
  data: { label: <RosterNodeLabel agent={a} activity={activity.get(a.agent_id)} /> },
  style: nodeStyle(colorForAgent(a.agent_id).hsl, selectedId === a.agent_id),
}))];
const edges: Edge[] = rosterEdges(agents).map((e) => ({
  id: e.id, source: e.sourceId, target: e.targetId,
  markerEnd: { type: MarkerType.ArrowClosed },
  style: { stroke: "hsl(215 16% 50%)", strokeWidth: 1.5 },
}));
```

`RosterNodeLabel`: name (font-medium), truncated one-line role, and when `activity` is set an activity row — `Loader2 animate-spin` while running, `` `${toolCount} tools` `` count, `Check` when done. `nodeStyle`: reuse `swarmflowcard.tsx:115-127`'s shape (border in the agent color, `hsl(var(--card))` background) plus a selection ring when selected. Orchestrator node: `ORCHESTRATOR_NODE_ID`, gray `hsl(215 16% 60%)`, subtitle "can message every agent", `connectable: false`.

- [ ] **Step 3: Wire interactivity**

```tsx
// Grant A→B on drag-connect. Recipients store NAMES.
const onConnect = useCallback((c: Connection) => {
  const source = agents.find((a) => a.agent_id === c.source);
  const target = agents.find((a) => a.agent_id === c.target);
  if (!source || !target || source.agent_id === target.agent_id) return;
  const current = source.recipients ?? [];
  if (current.includes(target.name)) return;
  updateAgent(source.agent_id, { recipients: [...current, target.name] })
    .catch(() => setError(`Could not grant ${source.name} → ${target.name}`));
}, [agents, updateAgent]);

// Revoke on edge delete (Delete/Backspace on a selected edge fires onEdgesDelete).
const onEdgesDelete = useCallback((deleted: Edge[]) => {
  for (const e of deleted) {
    const source = agents.find((a) => a.agent_id === e.source);
    const target = agents.find((a) => a.agent_id === e.target);
    if (!source || !target) continue;
    updateAgent(source.agent_id, {
      recipients: (source.recipients ?? []).filter((n) => n !== target.name),
    }).catch(() => setError(`Could not revoke ${source.name} → ${target.name}`));
  }
}, [agents, updateAgent]);
```

- `onNodeClick`: ignore `ORCHESTRATOR_NODE_ID`; otherwise `setSelectedId(agent_id)` — the sheet shows `<AgentConfigForm agent={selected} />` plus a Delete button.
- `onNodeDragStop`: store the position override in `positions` (session-local only).
- ReactFlow props: `nodesConnectable`, `elementsSelectable`, `fitView`, `deleteKeyCode={["Backspace", "Delete"]}`, `proOptions={{ hideAttribution: true }}`, `<Background gap={16} />`, `<Controls />`.
- `updateAgent` is already optimistic with rollback (appcontext), so no manual revert — the `.catch` only sets the error strip.

- [ ] **Step 4: Agent deletion with recipients cleanup**

```tsx
const removeAgent = useCallback(async (agent: AgentSpec) => {
  if (!window.confirm(`Delete agent "${agent.name}"?`)) return;
  await deleteAgent(agent.agent_id).catch(() => setError(`Could not delete ${agent.name}`));
  // Backend does not cascade recipients — clean dangling references client-side.
  for (const other of agents) {
    if (other.agent_id !== agent.agent_id && (other.recipients ?? []).includes(agent.name)) {
      await updateAgent(other.agent_id, {
        recipients: (other.recipients ?? []).filter((n) => n !== agent.name),
      }).catch(() => setError(`Could not clean ${other.name}'s recipients`));
    }
  }
  setSelectedId(null);
}, [agents, deleteAgent, updateAgent]);
```

- [ ] **Step 5: Verify** — `npx tsc --noEmit` and `npm run build` clean.

- [ ] **Step 6: Commit**

```bash
git add frontend/src/swarm/rosterchart.tsx
git commit -m "feat: full-screen editable roster org chart with activity badges"
```

---

### Task 4: Preview card + Agents-tab integration (`rosterchartcard.tsx`)

**Files:**
- Create: `frontend/src/swarm/rosterchartcard.tsx`
- Modify: `frontend/src/panes/contextpane.tsx` (Agents tab: render the card above `<AgentRoster />`)

**Interfaces:**
- Consumes: Task 1 layout helpers, Task 3's `RosterChart`, `useApp().agents`, `colorForAgent`.
- Produces: `export function RosterChartCard()` — self-contained (owns the dialog `open` state).

- [ ] **Step 1: Build the card** — mirror `swarmflowcard.tsx`'s Card shell (title "Org chart", `Network` icon) with a 220px non-interactive ReactFlow (`nodesDraggable={false} nodesConnectable={false} elementsSelectable={false} zoomOnScroll={false} panOnDrag={false}`) rendering the same nodes/edges as Task 3 minus activity badges and selection, plus an expand button (`Maximize2` icon) and click-anywhere-to-open; renders `<RosterChart open={open} onClose={() => setOpen(false)} />`. Empty roster → the card shows "No agents yet — open to add one" and still opens the dialog.

- [ ] **Step 2: Integrate** — in `contextpane.tsx`'s Agents tab, render `<RosterChartCard />` immediately above `<AgentRoster />`.

- [ ] **Step 3: Verify** — `npx tsc --noEmit`; `npm run build`; then live E2E against the running stack (rsync to `/home/selenios/agent-graph-local` and `docker compose -p agent-graph --profile dev up -d --build frontend-dev`, see memory note): open a swarm conversation → Agents tab → expand chart; create an agent; drag an edge; verify the sheet checkbox sync; delete an edge; delete an agent and confirm no dangling recipients (reopen another agent's form); run a swarm turn and watch badges; reload and confirm badges restore from the persisted trace.

- [ ] **Step 4: Commit**

```bash
git add frontend/src/swarm/rosterchartcard.tsx frontend/src/panes/contextpane.tsx
git commit -m "feat: roster chart preview card in the Agents tab"
```
