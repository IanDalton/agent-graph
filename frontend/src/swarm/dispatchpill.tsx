import { Check, Loader2 } from "lucide-react";

import type { Step } from "@/types";
import { parseSendMessageArgs, parseSendMessagesArgs } from "./parseswarm";

type ToolStep = Extract<Step, { kind: "tool" }>;

/** `tool.args` is normally the flat call args, but some models format the call with an extra
 *  wrapping level (`{ args: { recipient, message } }`); try the raw shape first, then unwrap once. */
function unwrapArgs(raw: unknown): unknown {
  if (raw && typeof raw === "object" && !Array.isArray(raw) && "args" in (raw as Record<string, unknown>)) {
    return (raw as Record<string, unknown>).args;
  }
  return raw;
}

function pillLabel(step: ToolStep): string {
  const name = step.tool.toolName ?? "";
  const raw = step.tool.args;
  if (name === "send_message") {
    const args = parseSendMessageArgs(raw) ?? parseSendMessageArgs(unwrapArgs(raw));
    return `Orchestrator ▸ ${args?.recipient || "agent"}`;
  }
  if (name === "send_messages") {
    const args = parseSendMessagesArgs(raw) ?? parseSendMessagesArgs(unwrapArgs(raw));
    const n = args?.messages.length;
    return `Orchestrator ▸ ${n ? `${n} agents` : "agents"}`;
  }
  // deep_research (the only other DISPATCH_TOOLS member)
  return "Orchestrator ▸ deep research";
}

/** A compact, centered summary pill for a dispatch-tool step (send_message / send_messages /
 *  deep_research), shown in reading mode (`showDebug` off) instead of the rich
 *  SwarmTaskBoard/RunAgentCard/DeepResearchPanel cards. Errors aren't parsed here — pills are
 *  summaries; full detail lives behind the debug toggle. */
export function DispatchPill({ step }: { step: ToolStep }) {
  return (
    <div className="flex justify-center py-0.5">
      <div className="inline-flex items-center gap-2 rounded-full border border-white/10 bg-white/5 px-3 py-1 text-xs text-muted-foreground">
        <span className="font-mono">{pillLabel(step)}</span>
        {step.tool.done ? (
          <Check className="size-3 shrink-0 text-emerald-500" />
        ) : (
          <Loader2 className="size-3 shrink-0 animate-spin text-muted-foreground" />
        )}
      </div>
    </div>
  );
}
