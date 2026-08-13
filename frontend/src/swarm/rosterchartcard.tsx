import { useMemo, useState } from "react";
import ReactFlow, { Background, MarkerType, type Edge, type Node } from "reactflow";
import "reactflow/dist/style.css";
import { EyeOff, Maximize2, Network } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { useApp } from "@/state/appcontext";
import { colorForAgent } from "@/swarm/agentcolors";
import { ORCHESTRATOR_NODE_ID, layoutRoster, rosterEdges } from "@/swarm/rosterlayout";
import { RosterChart } from "@/swarm/rosterchart";

const ORCHESTRATOR_COLOR = "hsl(215 16% 60%)";

/** Reused shape from rosterchart.tsx's nodeStyle, minus the selection ring (nothing is ever
 *  selected in this read-only preview). `internal` dashes the border, same subtle cue as the
 *  full chart, visible in both debug modes (structural info, not reading-mode content). */
function nodeStyle(color: string, internal?: boolean): React.CSSProperties {
  return {
    fontSize: 11,
    borderRadius: 8,
    padding: "6px 10px",
    minWidth: 130,
    border: `2px ${internal ? "dashed" : "solid"} ${color}`,
    background: "hsl(var(--card))",
    color: "hsl(var(--foreground))",
  };
}

/** Right-pane card (Agents tab): a compact, non-interactive preview of the agent org chart, with
 *  an expand button and click-anywhere-to-open into the full editable `RosterChart` dialog. Unlike
 *  MemoryGraphCard, an empty roster still opens the dialog (that's how you add the first agent). */
export function RosterChartCard() {
  const { agents } = useApp();
  const [open, setOpen] = useState(false);

  const { nodes, edges } = useMemo(() => {
    const positions = layoutRoster(agents);
    const nodes: Node[] = [
      {
        id: ORCHESTRATOR_NODE_ID,
        position: positions.get(ORCHESTRATOR_NODE_ID) ?? { x: 0, y: 0 },
        data: {
          label: (
            <div className="text-center leading-tight">
              <div className="font-medium">Orchestrator</div>
            </div>
          ),
        },
        style: nodeStyle(ORCHESTRATOR_COLOR),
      },
      ...agents.map((a) => {
        const internal = a.output_visibility === "internal";
        return {
          id: a.agent_id,
          position: positions.get(a.agent_id) ?? { x: 0, y: 0 },
          data: {
            label: (
              <div className="text-left leading-tight">
                <div className="flex max-w-[150px] items-center gap-1">
                  <span className="truncate font-medium">{a.name}</span>
                  {internal && (
                    <EyeOff
                      className="size-2.5 shrink-0 opacity-60"
                      aria-label="Internal (output not shown to the user)"
                    >
                      <title>Internal — output not shown to the user</title>
                    </EyeOff>
                  )}
                </div>
                <div className="max-w-[150px] truncate text-[9px] opacity-70">{a.role}</div>
              </div>
            ),
          },
          style: nodeStyle(colorForAgent(a.agent_id).hsl, internal),
        };
      }),
    ];
    const edges: Edge[] = rosterEdges(agents).map((e) => ({
      id: e.id,
      source: e.sourceId,
      target: e.targetId,
      markerEnd: { type: MarkerType.ArrowClosed },
      style: { stroke: "hsl(215 16% 50%)", strokeWidth: 1.5 },
    }));
    return { nodes, edges };
  }, [agents]);

  const hasAgents = agents.length > 0;

  return (
    <Card>
      <CardHeader className="flex-row items-center justify-between space-y-0 pb-2">
        <CardTitle className="flex items-center gap-1.5 text-sm">
          <Network className="size-3.5 text-muted-foreground" />
          Org chart
        </CardTitle>
        <Button
          variant="ghost"
          size="icon"
          className="size-6 text-muted-foreground"
          onClick={() => setOpen(true)}
          title="Expand org chart"
        >
          <Maximize2 className="size-3.5" />
        </Button>
      </CardHeader>
      <CardContent>
        {hasAgents ? (
          <button
            type="button"
            onClick={() => setOpen(true)}
            title="Expand org chart"
            className="block h-[220px] w-full overflow-hidden rounded-md border border-border"
          >
            {/* pointer-events-none: the preview is a single click target that opens the editor. */}
            <div className="pointer-events-none size-full">
              <ReactFlow
                nodes={nodes}
                edges={edges}
                fitView
                fitViewOptions={{ padding: 0.25 }}
                minZoom={0.1}
                nodesDraggable={false}
                nodesConnectable={false}
                elementsSelectable={false}
                zoomOnScroll={false}
                panOnDrag={false}
                zoomOnDoubleClick={false}
                proOptions={{ hideAttribution: true }}
              >
                <Background gap={16} />
              </ReactFlow>
            </div>
          </button>
        ) : (
          <button
            type="button"
            onClick={() => setOpen(true)}
            className="block w-full rounded-md border border-dashed border-border p-3 text-left text-xs text-muted-foreground hover:bg-accent/50"
          >
            No agents yet — open to add one
          </button>
        )}
      </CardContent>

      <RosterChart open={open} onClose={() => setOpen(false)} />
    </Card>
  );
}
