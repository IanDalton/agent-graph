import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import ReactFlow, {
  Background,
  Controls,
  MarkerType,
  useEdgesState,
  useNodesState,
  type Connection,
  type Edge,
  type Node,
  type NodeDragHandler,
  type NodeMouseHandler,
} from "reactflow";
import "reactflow/dist/style.css";
import { Bot, Check, EyeOff, Loader2, Network, Plus, Settings2, Trash2, X } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Dialog } from "@/components/ui/dialog";
import { cn } from "@/lib/utils";
import { useApp } from "@/state/appcontext";
import { colorForAgent } from "@/swarm/agentcolors";
import { CopilotPanel } from "@/swarm/copilotpanel";
import {
  ORCHESTRATOR_NODE_ID,
  aggregateSwarmFlow,
  layoutRoster,
  rosterEdges,
} from "@/swarm/rosterlayout";
import { AgentConfigForm, NewAgentForm } from "@/panes/agentconfigform";
import type { AgentSpec } from "@/types";

/** Which content the right-hand panel shows: the existing node-config sheet, or the copilot
 *  chat. A segmented control in the header switches between them. */
type RightView = "config" | "copilot";

const ORCHESTRATOR_COLOR = "hsl(215 16% 60%)";

/** Reused shape from swarmflowcard.tsx's ReactFlow nodes, plus a selection ring. `internal` dashes
 *  the border — a subtle, always-on (both debug modes) structural cue that this agent's output
 *  stays inside the swarm rather than reaching the end user. */
function nodeStyle(color: string, selected: boolean, internal?: boolean): React.CSSProperties {
  return {
    fontSize: 11,
    borderRadius: 8,
    padding: "6px 10px",
    minWidth: 130,
    border: `2px ${internal ? "dashed" : "solid"} ${color}`,
    background: "hsl(var(--card))",
    color: "hsl(var(--foreground))",
    boxShadow: selected ? `0 0 0 2px ${color}66` : undefined,
  };
}

function RosterNodeLabel({
  agent,
  activity,
}: {
  agent: AgentSpec;
  activity?: { running: boolean; toolCount: number };
}) {
  const internal = agent.output_visibility === "internal";
  return (
    <div className="text-left leading-tight">
      <div className="flex max-w-[150px] items-center gap-1">
        <span className="truncate font-medium">{agent.name}</span>
        {internal && (
          <EyeOff
            className="size-2.5 shrink-0 opacity-60"
            aria-label="Internal (output not shown to the user)"
          >
            <title>Internal — output not shown to the user</title>
          </EyeOff>
        )}
      </div>
      <div className="max-w-[150px] truncate text-[9px] opacity-70">{agent.role}</div>
      {activity && (
        <div className="mt-0.5 flex items-center gap-1 text-[9px] opacity-80">
          {activity.running ? (
            <Loader2 className="size-2.5 animate-spin" />
          ) : (
            <Check className="size-2.5" />
          )}
          {activity.toolCount} tools
        </div>
      )}
    </div>
  );
}

function orchestratorNode(): Node {
  return {
    id: ORCHESTRATOR_NODE_ID,
    position: { x: 0, y: 0 },
    connectable: false,
    // Never a real deletion target (it isn't a persisted agent) — and, more importantly, this
    // blocks ReactFlow's Delete-key handling from removing it (and mass-revoking its edges) the
    // moment node selection actually works (see the `deletable: false` note below).
    deletable: false,
    draggable: false,
    data: {
      label: (
        <div className="text-center leading-tight">
          <div className="font-medium">Orchestrator</div>
          <div className="text-[9px] opacity-70">can message every agent</div>
        </div>
      ),
    },
    style: nodeStyle(ORCHESTRATOR_COLOR, false),
  };
}

/** Full-screen editable org chart: drag between nodes to grant messaging (A -> B means A can
 *  message B), select Delete on an edge to revoke it, click a node to edit its config in the side
 *  sheet, drag a node to reposition it (session-local only — layoutRoster still drives the initial
 *  and re-seeded positions). Mirrors graphpane.tsx's expand-to-Dialog pattern. */
export function RosterChart({ open, onClose }: { open: boolean; onClose: () => void }) {
  const { agents, refreshAgents, updateAgent, deleteAgent, swarmFlow } = useApp();
  const [positions, setPositions] = useState<Map<string, { x: number; y: number }>>(new Map());
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [showNewAgent, setShowNewAgent] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // Which content the right panel shows. Both panels stay mounted the whole time the dialog is
  // open (toggled with `hidden`, not conditional rendering) so the copilot's chat state survives
  // switching to Config and back — closing the dialog unmounts the whole tree (`open` false ⇒
  // `Dialog` returns null), which is the only place that state should reset.
  const [rightView, setRightView] = useState<RightView>("config");

  useEffect(() => {
    if (open) refreshAgents();
  }, [open, refreshAgents]);

  // Session-local drag overrides: seeded from layoutRoster, re-seeded only for agents added since
  // (or dropped) — existing overrides for still-present agents are preserved, so editing one
  // agent's config never resets everyone else's dragged layout.
  useEffect(() => {
    setPositions((prev) => {
      const ids = new Set(agents.map((a) => a.agent_id));
      const stale = [...prev.keys()].some((id) => !ids.has(id));
      const missing = agents.some((a) => !prev.has(a.agent_id));
      if (!stale && !missing) return prev;
      const layout = layoutRoster(agents);
      const next = new Map<string, { x: number; y: number }>();
      for (const a of agents) {
        next.set(a.agent_id, prev.get(a.agent_id) ?? layout.get(a.agent_id) ?? { x: 0, y: 0 });
      }
      return next;
    });
  }, [agents]);

  const activity = useMemo(() => aggregateSwarmFlow(swarmFlow), [swarmFlow]);

  const derivedNodes: Node[] = useMemo(
    () => [
      orchestratorNode(),
      ...agents.map((a) => ({
        id: a.agent_id,
        position: positions.get(a.agent_id) ?? { x: 0, y: 0 },
        data: { label: <RosterNodeLabel agent={a} activity={activity.get(a.agent_id)} /> },
        style: nodeStyle(
          colorForAgent(a.agent_id).hsl,
          selectedId === a.agent_id,
          a.output_visibility === "internal"
        ),
        // Never a real deletion target here — agent removal only happens through the sheet's
        // confirm-gated Delete button (removeAgent), never via ReactFlow's Delete-key node removal
        // (which has no confirm and would silently drop every edge touching the node).
        deletable: false,
      })),
    ],
    [agents, positions, activity, selectedId]
  );

  const derivedEdges: Edge[] = useMemo(
    () =>
      rosterEdges(agents).map((e) => ({
        id: e.id,
        source: e.sourceId,
        target: e.targetId,
        markerEnd: { type: MarkerType.ArrowClosed },
        style: { stroke: "hsl(215 16% 50%)", strokeWidth: 1.5 },
      })),
    [agents]
  );

  // ReactFlow must be given real, state-held nodes/edges (via useNodesState/useEdgesState) wired to
  // onNodesChange/onEdgesChange — a fully "controlled" nodes/edges pair with no change handlers
  // drops edge-click selection in v11, which silently breaks two things: the Delete key never fires
  // onEdgesDelete (the spec's "select an edge, press Delete to revoke" is unreachable), and node
  // dragging has no live visual feedback (position changes never reach local state mid-drag). These
  // two hooks own the moment-to-moment interaction state (selection, in-progress drag position);
  // the effects below re-seed them from the derived truth (agents/positions/activity/selectedId)
  // only when that truth actually changes — never on every render — so an in-progress drag or a
  // freshly-selected edge is never clobbered mid-interaction.
  const [nodes, setNodes, onNodesChange] = useNodesState([] as Node[]);
  const [edges, setEdges, onEdgesChange] = useEdgesState([] as Edge[]);

  // The id of the node currently mid-drag (set in onNodeDragStart, cleared in onNodeDragStop). A
  // ref, not state: it must be readable synchronously inside the re-seed effect below without
  // itself triggering a re-render/re-seed on every drag start/stop.
  const draggingIdRef = useRef<string | null>(null);

  useEffect(() => {
    // `activity` (swarmFlow-derived) can churn on ~every SSE frame during a live swarm run, which
    // recomputes `derivedNodes` and would otherwise re-seed `nodes` mid-drag — snapping the node
    // being dragged back to its last-committed position, since its live in-progress position lives
    // only in ReactFlow's own node state until onNodeDragStop commits it to `positions`. While a
    // drag is in progress, splice the dragged node's CURRENT (live) position back into the freshly
    // derived list instead of skipping the update outright, so every other node's data (activity
    // badges, selection ring) still updates live during the drag.
    const draggingId = draggingIdRef.current;
    if (!draggingId) {
      setNodes(derivedNodes);
      return;
    }
    setNodes((current) => {
      const live = current.find((n) => n.id === draggingId);
      if (!live) return derivedNodes;
      return derivedNodes.map((n) => (n.id === draggingId ? { ...n, position: live.position } : n));
    });
  }, [derivedNodes, setNodes]);
  useEffect(() => setEdges(derivedEdges), [derivedEdges, setEdges]);

  // Grant A->B on drag-connect. Recipients store NAMES.
  const onConnect = useCallback(
    async (c: Connection) => {
      const source = agents.find((a) => a.agent_id === c.source);
      const target = agents.find((a) => a.agent_id === c.target);
      if (!source || !target || source.agent_id === target.agent_id) return;
      const current = source.recipients ?? [];
      if (current.includes(target.name)) return;
      const ok = await updateAgent(source.agent_id, { recipients: [...current, target.name] });
      if (!ok) setError(`Could not grant ${source.name} → ${target.name}`);
    },
    [agents, updateAgent]
  );

  // Revoke on edge delete (Delete/Backspace on a selected edge fires onEdgesDelete).
  const onEdgesDelete = useCallback(
    async (deleted: Edge[]) => {
      for (const e of deleted) {
        const source = agents.find((a) => a.agent_id === e.source);
        const target = agents.find((a) => a.agent_id === e.target);
        if (!source || !target) continue;
        const ok = await updateAgent(source.agent_id, {
          recipients: (source.recipients ?? []).filter((n) => n !== target.name),
        });
        if (!ok) setError(`Could not revoke ${source.name} → ${target.name}`);
      }
    },
    [agents, updateAgent]
  );

  const onNodeClick: NodeMouseHandler = useCallback((_e, node) => {
    if (node.id === ORCHESTRATOR_NODE_ID) return;
    setShowNewAgent(false);
    setSelectedId(node.id);
    setRightView("config");
  }, []);

  const onNodeDragStart: NodeDragHandler = useCallback((_e, node) => {
    if (node.id === ORCHESTRATOR_NODE_ID) return;
    draggingIdRef.current = node.id;
  }, []);

  const onNodeDragStop: NodeDragHandler = useCallback((_e, node) => {
    draggingIdRef.current = null;
    if (node.id === ORCHESTRATOR_NODE_ID) return;
    setPositions((prev) => new Map(prev).set(node.id, node.position));
  }, []);

  const removeAgent = useCallback(
    async (agent: AgentSpec) => {
      if (!window.confirm(`Delete agent "${agent.name}"?`)) return;
      const deleted = await deleteAgent(agent.agent_id);
      if (!deleted) {
        setError(`Could not delete ${agent.name}`);
        return; // Backend delete failed — the agent still exists, so don't touch anyone's recipients.
      }
      // Backend does not cascade recipients — clean dangling references client-side, but only now
      // that the delete is confirmed to have actually happened.
      for (const other of agents) {
        if (other.agent_id !== agent.agent_id && (other.recipients ?? []).includes(agent.name)) {
          const ok = await updateAgent(other.agent_id, {
            recipients: (other.recipients ?? []).filter((n) => n !== agent.name),
          });
          if (!ok) setError(`Could not clean ${other.name}'s recipients`);
        }
      }
      setSelectedId(null);
    },
    [agents, deleteAgent, updateAgent]
  );

  const selected = agents.find((a) => a.agent_id === selectedId) ?? null;

  return (
    <Dialog
      open={open}
      onClose={onClose}
      title="Agent org chart"
      className="h-[90vh] w-[95vw] max-w-[1600px]"
    >
      <div className="flex items-center gap-1.5 border-b border-border px-4 py-2 pr-12 text-sm font-medium">
        <Network className="size-4 text-muted-foreground" />
        Agent org chart
        <div className="ml-auto flex items-center gap-1 rounded-lg border border-border bg-muted/30 p-0.5">
          <button
            type="button"
            onClick={() => setRightView("config")}
            title="Config"
            aria-pressed={rightView === "config"}
            className={cn(
              "flex items-center gap-1 rounded-md px-2 py-1 text-xs font-medium transition-colors",
              rightView === "config"
                ? "bg-background text-foreground shadow-sm"
                : "text-muted-foreground hover:text-foreground"
            )}
          >
            <Settings2 className="size-3.5" />
            Config
          </button>
          <button
            type="button"
            onClick={() => setRightView("copilot")}
            title="Copilot"
            aria-pressed={rightView === "copilot"}
            className={cn(
              "flex items-center gap-1 rounded-md px-2 py-1 text-xs font-medium transition-colors",
              rightView === "copilot"
                ? "bg-background text-foreground shadow-sm"
                : "text-muted-foreground hover:text-foreground"
            )}
          >
            <Bot className="size-3.5" />
            Copilot
          </button>
        </div>
        <Button
          variant="outline"
          size="sm"
          className="h-7 gap-1 text-xs"
          onClick={() => {
            setSelectedId(null);
            setShowNewAgent(true);
            setRightView("config");
          }}
        >
          <Plus className="size-3.5" />
          New agent
        </Button>
      </div>
      {error && (
        <div className="flex items-center justify-between gap-2 border-b border-destructive/30 bg-destructive/10 px-4 py-1.5 text-xs text-destructive">
          {error}
          <button
            type="button"
            onClick={() => setError(null)}
            className="shrink-0 text-destructive hover:opacity-70"
            title="Dismiss"
          >
            <X className="size-3.5" />
          </button>
        </div>
      )}
      <div className="flex min-h-0 flex-1">
        <div className="min-w-0 flex-1">
          <ReactFlow
            nodes={nodes}
            edges={edges}
            onNodesChange={onNodesChange}
            onEdgesChange={onEdgesChange}
            onConnect={onConnect}
            onEdgesDelete={onEdgesDelete}
            onNodeClick={onNodeClick}
            onNodeDragStart={onNodeDragStart}
            onNodeDragStop={onNodeDragStop}
            nodesConnectable
            elementsSelectable
            fitView
            deleteKeyCode={["Backspace", "Delete"]}
            proOptions={{ hideAttribution: true }}
          >
            <Background gap={16} />
            <Controls />
          </ReactFlow>
        </div>
        <div
          className={cn(
            "w-[320px] shrink-0 overflow-y-auto border-l border-border p-3",
            rightView !== "config" && "hidden"
          )}
        >
          {showNewAgent ? (
            <NewAgentForm
              defaultOpen
              onCreated={() => setShowNewAgent(false)}
              onError={setError}
            />
          ) : selected ? (
            <div className="space-y-2">
              <div className="flex items-center justify-between gap-2">
                <span className="min-w-0 truncate text-sm font-medium">{selected.name}</span>
                <Button
                  variant="ghost"
                  size="icon"
                  className="size-6 shrink-0 text-muted-foreground hover:text-destructive"
                  onClick={() => removeAgent(selected)}
                  title="Delete agent"
                >
                  <Trash2 className="size-3.5" />
                </Button>
              </div>
              <AgentConfigForm agent={selected} onError={setError} />
            </div>
          ) : (
            <p className="text-xs text-muted-foreground">
              Click a node to edit its config, drag between nodes to grant messaging, select an
              edge and press Delete to revoke it, or add a new agent above.
            </p>
          )}
        </div>
        {/* Kept mounted (hidden via CSS, not unmounted) whenever Config is showing, so the
            copilot's chat state survives toggling — see the `rightView` state comment above. */}
        <div
          className={cn(
            "flex w-[320px] shrink-0 flex-col border-l border-border",
            rightView !== "copilot" && "hidden"
          )}
        >
          <CopilotPanel onError={setError} />
        </div>
      </div>
    </Dialog>
  );
}
