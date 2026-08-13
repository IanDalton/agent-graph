import { useState } from "react";
import { Check, ChevronRight, Loader2 } from "lucide-react";

import { cn } from "@/lib/utils";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Markdown } from "@/components/markdown";
import { DocumentCard, SkillChip } from "@/components/chatbubble";
import { useApp } from "@/state/appcontext";
import { resolveVisibility } from "@/lib/stepvisibility";
import type { AgentRef, AgentSpec, ChatMessage, Step } from "@/types";
import { AgentBubble } from "./agentbubble";
import { SwarmStepItem } from "./swarmstepitem";
import { colorForAgent } from "./agentcolors";

/** One concurrent sub-agent's merged trace within a parallel phase. */
export interface AgentLane {
  agent: AgentRef;
  steps: Step[];
}

// Up to this many concurrent agents render side-by-side as columns; beyond it, a tabbed switcher
// (so a wide fan-out doesn't overwhelm the narrow chat column).
const COLUMNS_MAX = 2;

function toolCount(steps: Step[]): number {
  return steps.reduce((n, s) => (s.kind === "tool" ? n + 1 : n), 0);
}

/** Merge adjacent thinking / agent_text steps in a lane into one block.
 *
 *  The reducer only coalesces *consecutive* same-instance deltas, but concurrent agents' frames
 *  arrive interleaved (A's token, B's token, A's token…), so within a flat list each token lands as
 *  its own step. Once we've bucketed a single agent's steps into a lane they're adjacent again, so
 *  re-merging here turns the per-token "Reasoning" spam back into proper thinking/report blocks. */
function coalesce(steps: Step[]): Step[] {
  const out: Step[] = [];
  for (const s of steps) {
    const last = out[out.length - 1];
    if (
      last &&
      (last.kind === "thinking" || last.kind === "agent_text") &&
      last.kind === s.kind
    ) {
      out[out.length - 1] = { ...last, text: last.text + (s as typeof last).text };
    } else {
      out.push(s);
    }
  }
  return out;
}

function laneSteps(lane: AgentLane, forceVisible?: boolean) {
  return coalesce(lane.steps).map((s) => (
    <SwarmStepItem key={s.id} step={s} forceVisible={forceVisible} />
  ));
}

/** Renders one parallel phase (the concurrent sub-agents between two orchestrator steps) in a
 *  SHARED space instead of a wall of interleaved bubbles: a single bubble for one agent, columns
 *  for a few, and a tabbed switcher for many. Per-agent running state comes from the turn's
 *  `agents` map; each lane keeps its own colour (shared with the flow diagram). This is the
 *  debug-on rendering — pixel-identical to before the reading-mode toggle existed; `forceVisible`
 *  (unset here in the normal debug-on call) is threaded through only when `CollapsedPhase` renders
 *  this as its explicitly-expanded view, so the full lane detail shows regardless of the global
 *  toggle. */
function FullLanes({
  lanes,
  isRunning,
  forceVisible,
}: {
  lanes: AgentLane[];
  isRunning: (id: string) => boolean;
  forceVisible?: boolean;
}) {
  // One agent → a plain bubble, no extra chrome.
  if (lanes.length === 1) {
    const lane = lanes[0];
    return (
      <AgentBubble agent={lane.agent} running={isRunning(lane.agent.instanceId)}>
        {laneSteps(lane, forceVisible)}
      </AgentBubble>
    );
  }

  // A few agents → side-by-side columns; all visible at once.
  if (lanes.length <= COLUMNS_MAX) {
    return (
      <div className={cn("grid gap-2", lanes.length === 2 ? "grid-cols-2" : "grid-cols-1")}>
        {lanes.map((lane) => (
          <AgentBubble
            key={lane.agent.instanceId}
            agent={lane.agent}
            running={isRunning(lane.agent.instanceId)}
            className="min-w-0"
          >
            {laneSteps(lane, forceVisible)}
          </AgentBubble>
        ))}
      </div>
    );
  }

  // Many agents → a tabbed switcher: chips with status + tool count, one trace shown at a time.
  return (
    <TabbedLanes lanes={lanes} isRunning={isRunning} forceVisible={forceVisible} />
  );
}

/** The final `agent_text` step of a (coalesced) lane — the specialist's report — or null. */
function finalReport(lane: AgentLane): Extract<Step, { kind: "agent_text" }> | null {
  const coalesced = coalesce(lane.steps);
  for (let i = coalesced.length - 1; i >= 0; i--) {
    const s = coalesced[i];
    if (s.kind === "agent_text" && s.text.trim()) return s;
  }
  return null;
}

/** One collapsed-phase row: colour dot, name, tool count, running/done indicator, plus everything
 *  the plan guarantees stays visible without expanding — the lane's skill chips, document cards,
 *  and (for user-facing agents) the final report (agent_text) — rendered below the strip. An
 *  `internal` agent's report is omitted here: its output is swarm-internal plumbing, not something
 *  the reading-mode user should see without explicitly expanding the phase (`forceVisible` still
 *  shows it, since that's the "show me everything" escape hatch). */
function LaneSummaryRow({
  lane,
  running,
  internal,
}: {
  lane: AgentLane;
  running: boolean;
  internal: boolean;
}) {
  const color = colorForAgent(lane.agent.agentId);
  const tools = toolCount(lane.steps);
  const report = finalReport(lane);
  const skills = lane.steps.filter(
    (s): s is Extract<Step, { kind: "skill" }> => s.kind === "skill"
  );
  const documents = lane.steps.filter(
    (s): s is Extract<Step, { kind: "document" }> => s.kind === "document"
  );
  return (
    <div className="space-y-1">
      <div className="flex items-center gap-2 rounded-md border border-white/5 bg-slate-900/30 px-2.5 py-1.5 text-xs">
        <span className={cn("inline-block size-2 shrink-0 rounded-full", color.dot)} />
        <span className={cn("truncate font-medium font-mono", color.text)}>
          {lane.agent.name || lane.agent.agentId}
        </span>
        {tools > 0 && (
          <span className="rounded bg-white/10 px-1 text-[10px] text-muted-foreground">
            {tools} {tools === 1 ? "tool" : "tools"}
          </span>
        )}
        <span className="ml-auto shrink-0">
          {running ? (
            <Loader2 className="size-3 animate-spin text-muted-foreground" />
          ) : (
            <Check className="size-3 text-emerald-500" />
          )}
        </span>
      </div>
      {skills.length > 0 && (
        <div className="flex flex-wrap gap-1.5">
          {skills.map((s) => (
            <SkillChip key={s.id} step={s} />
          ))}
        </div>
      )}
      {documents.map((d) => (
        <DocumentCard key={d.id} step={d} />
      ))}
      {report && !internal && (
        <div className="prose prose-invert prose-sm max-w-none rounded-lg border border-white/10 bg-slate-900/40 px-2.5 py-2 text-xs">
          <Markdown>{report.text}</Markdown>
        </div>
      )}
    </div>
  );
}

/** Reading-mode view of a parallel phase: one collapsed summary strip per lane (colour dot, name,
 *  tool count, running/done state, and the specialist's final report). A chevron expands the whole
 *  phase back to the full-lane view. Collapsed by default; local state so each phase toggles
 *  independently, and it resets to collapsed whenever the toggle flips back off (this component
 *  only mounts while `showDebug` is off, so it remounts fresh each time). */
function CollapsedPhase({
  lanes,
  isRunning,
  messageAgents,
  roster,
}: {
  lanes: AgentLane[];
  isRunning: (id: string) => boolean;
  messageAgents: ChatMessage["agents"] | undefined;
  roster: AgentSpec[];
}) {
  const [expanded, setExpanded] = useState(false);
  return (
    <div className="space-y-1.5">
      <button
        type="button"
        onClick={() => setExpanded((o) => !o)}
        className="flex w-full items-center gap-2 rounded-lg border border-white/5 bg-white/[0.02] px-2.5 py-1.5 text-left text-xs text-muted-foreground transition-colors hover:bg-white/5"
      >
        <ChevronRight
          className={cn("size-3 shrink-0 transition-transform", expanded && "rotate-90")}
        />
        <span>{lanes.length} {lanes.length === 1 ? "agent" : "agents"}</span>
      </button>
      {expanded ? (
        // Explicitly expanded: show the full lanes as if debug were on, so the "N tools" badge's
        // steps are actually revealed instead of staying filtered by the (still-off) global toggle.
        <FullLanes lanes={lanes} isRunning={isRunning} forceVisible />
      ) : (
        <div className="space-y-1.5 pl-1">
          {lanes.map((lane) => (
            <LaneSummaryRow
              key={lane.agent.instanceId}
              lane={lane}
              running={isRunning(lane.agent.instanceId)}
              internal={resolveVisibility(messageAgents, roster, lane.agent) === "internal"}
            />
          ))}
        </div>
      )}
    </div>
  );
}

export function ParallelAgents({
  lanes,
  agents,
}: {
  lanes: AgentLane[];
  agents?: ChatMessage["agents"];
}) {
  const { showDebug, agents: roster } = useApp();
  const isRunning = (id: string) => agents?.[id]?.running ?? false;

  if (!showDebug) {
    return (
      <CollapsedPhase lanes={lanes} isRunning={isRunning} messageAgents={agents} roster={roster} />
    );
  }

  return <FullLanes lanes={lanes} isRunning={isRunning} />;
}

function TabbedLanes({
  lanes,
  isRunning,
  forceVisible,
}: {
  lanes: AgentLane[];
  isRunning: (id: string) => boolean;
  forceVisible?: boolean;
}) {
  // Controlled so each chip knows whether it's the active one and can highlight itself.
  const [active, setActive] = useState(lanes[0].agent.instanceId);
  return (
    <Tabs
      defaultValue={lanes[0].agent.instanceId}
      value={active}
      onValueChange={setActive}
      className="space-y-1.5"
    >
      <TabsList className="flex h-auto w-full flex-wrap justify-start gap-1 bg-transparent p-0">
        {lanes.map((lane) => (
          <LaneChip
            key={lane.agent.instanceId}
            lane={lane}
            running={isRunning(lane.agent.instanceId)}
            active={active === lane.agent.instanceId}
          />
        ))}
      </TabsList>
      {lanes.map((lane) => {
        const color = colorForAgent(lane.agent.agentId);
        return (
          <TabsContent key={lane.agent.instanceId} value={lane.agent.instanceId}>
            <div
              className={cn(
                "space-y-1.5 rounded-lg border border-white/5 border-l-2 py-1.5 pl-2.5 pr-1.5",
                color.border,
                color.bg
              )}
            >
              {laneSteps(lane, forceVisible)}
            </div>
          </TabsContent>
        );
      })}
    </Tabs>
  );
}

/** A tab trigger for one agent: colour dot, name, running/done indicator, and tool-call count.
 *  The active chip is highlighted (brighter background + ring); the others read as dimmed. */
function LaneChip({
  lane,
  running,
  active,
}: {
  lane: AgentLane;
  running: boolean;
  active: boolean;
}) {
  const color = colorForAgent(lane.agent.agentId);
  const tools = toolCount(lane.steps);
  return (
    <TabsTrigger
      value={lane.agent.instanceId}
      className={cn(
        "flex-none gap-1.5 border font-mono transition-colors",
        active
          ? "border-white/20 bg-white/10 text-foreground shadow-sm"
          : "border-transparent opacity-60 hover:bg-white/5 hover:opacity-100"
      )}
    >
      <span className={cn("inline-block size-2 shrink-0 rounded-full", color.dot)} />
      <span className={cn("max-w-[10rem] truncate", color.text)}>
        {lane.agent.name || lane.agent.agentId}
      </span>
      {running ? (
        <Loader2 className="size-3 shrink-0 animate-spin text-muted-foreground" />
      ) : (
        <Check className="size-3 shrink-0 text-emerald-500" />
      )}
      {tools > 0 && (
        <span className="rounded bg-white/10 px-1 text-[10px] text-muted-foreground">{tools}</span>
      )}
    </TabsTrigger>
  );
}
