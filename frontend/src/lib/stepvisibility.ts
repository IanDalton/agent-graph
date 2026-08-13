import type { AgentSpec, ChatMessage } from "@/types";
import type { Step } from "@/types";

/** Swarm tools that dispatch work to a sub-agent. Not "internal" — in reading mode
 *  (`showDebug` off) these render as a compact {@link DispatchPill} instead of being hidden. */
export const DISPATCH_TOOLS = new Set(["send_message", "send_messages", "deep_research"]);

/** Roster-management tools. Always visible (as `RosterChip`), on or off — the roster is
 *  user-meaningful, not internal plumbing. */
export const ROSTER_TOOLS = new Set(["create_agent", "update_agent", "delete_agent", "list_agents"]);

/** Steps hidden entirely when the debug toggle is off (thinking + generic tool chips).
 *  Dispatch tools are NOT internal (they render as pills); roster tools stay visible. */
export function isInternalStep(step: Step): boolean {
  if (step.kind === "thinking") return true;
  if (step.kind === "tool") {
    const name = step.tool.toolName ?? "";
    return !DISPATCH_TOOLS.has(name) && !ROSTER_TOOLS.has(name);
  }
  return false;
}

/** Resolve a dispatched agent's `output_visibility`: prefer the frame-stamped value on the
 *  message's `agents` map (set on agent_start by Task 2's backend stamping, carried through
 *  persisted traces), falling back to a roster lookup by agentId for legacy traces recorded
 *  before the stamp existed, defaulting to "user_facing" (the same default the backend/spec
 *  use for unset/legacy agents). */
export function resolveVisibility(
  messageAgents: ChatMessage["agents"] | undefined,
  roster: AgentSpec[],
  ref: { agentId: string; instanceId: string }
): "user_facing" | "internal" {
  const stamped = messageAgents?.[ref.instanceId]?.visibility;
  if (stamped === "internal" || stamped === "user_facing") return stamped;
  const specVisibility = roster.find((a) => a.agent_id === ref.agentId)?.output_visibility;
  return specVisibility === "internal" ? "internal" : "user_facing";
}
