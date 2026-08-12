import type { Step } from "@/types";
import { ToolChip } from "@/components/toolchip";
import { Markdown } from "@/components/markdown";
import { DocumentCard, SkillChip, ThinkingBlock } from "@/components/chatbubble";
import { SwarmTaskBoard } from "./swarmtaskboard";
import { RunAgentCard } from "./runagentcard";
import { DeepResearchPanel } from "./deepresearchpanel";
import { RosterChip } from "./rosterchip";

/** Routes a Step to the correct swarm-aware renderer. The generic step renderers
 *  (ThinkingBlock/DocumentCard/SkillChip) are shared with the regular chat's ChatBubble. */
export function SwarmStepItem({ step }: { step: Step }) {
  if (step.kind === "thinking") {
    if (!step.text.trim()) return null;
    return <ThinkingBlock text={step.text} />;
  }
  if (step.kind === "text") {
    // The orchestrator's own answer, interleaved in the chain (same styling as the bottom bubble).
    return step.text.trim() ? (
      <div className="break-words rounded-2xl border border-white/10 bg-slate-900/40 px-4 py-2.5 text-sm leading-relaxed text-foreground">
        <Markdown>{step.text}</Markdown>
      </div>
    ) : null;
  }
  if (step.kind === "document") {
    return <DocumentCard step={step} />;
  }
  if (step.kind === "agent_text") {
    // A sub-agent's streamed report (its reply to the orchestrator), shown inside its bubble.
    if (!step.text.trim()) return null;
    return (
      <div className="prose prose-invert prose-sm max-w-none rounded-lg border border-white/10 bg-slate-900/40 px-2.5 py-2 text-xs">
        <Markdown>{step.text}</Markdown>
      </div>
    );
  }
  if (step.kind === "skill") {
    return <SkillChip step={step} />;
  }

  // Tool steps: route based on tool name
  const toolName = step.tool.toolName || "";

  switch (toolName) {
    case "send_messages":
      return <SwarmTaskBoard tool={step.tool} />;
    case "send_message":
      return <RunAgentCard tool={step.tool} />;
    case "deep_research":
      return <DeepResearchPanel tool={step.tool} />;
    case "create_agent":
    case "update_agent":
    case "delete_agent":
    case "list_agents":
      return <RosterChip tool={step.tool} />;
    default:
      return <ToolChip tool={step.tool} />;
  }
}
