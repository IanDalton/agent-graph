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
