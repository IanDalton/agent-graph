import type { AgentRef, ChatMessage, StreamEvent, SwarmFlowState } from "@/types";

export const newId = () =>
  typeof crypto !== "undefined" && "randomUUID" in crypto
    ? crypto.randomUUID()
    : Math.random().toString(36).slice(2);

/** Resolve the producing agent of a tagged stream frame (undefined = the orchestrator). */
export function tagOf(ev: {
  agent_id?: string;
  name?: string;
  instance_id?: string;
}): AgentRef | undefined {
  return ev.agent_id
    ? { agentId: ev.agent_id, name: ev.name ?? "", instanceId: ev.instance_id ?? "" }
    : undefined;
}

/** Two steps belong to the same producer when their agent instance matches (both undefined =
 *  orchestrator). Used to coalesce streamed thinking/text without merging concurrent agents. */
export const sameInstance = (a?: AgentRef, b?: AgentRef) => a?.instanceId === b?.instanceId;

/** Fold a stream frame into the live swarm flow snapshot (orchestrator→agents diagram). Returns
 *  the same reference when nothing relevant changed, so non-swarm turns stay null. */
export function reduceFlow(prev: SwarmFlowState | null, ev: StreamEvent): SwarmFlowState | null {
  switch (ev.type) {
    case "agent_start": {
      const agents = { ...(prev?.agents ?? {}) };
      agents[ev.instance_id] = {
        agentId: ev.agent_id,
        name: ev.name,
        instanceId: ev.instance_id,
        status: "running",
        toolCount: agents[ev.instance_id]?.toolCount ?? 0,
      };
      return { active: true, agents };
    }
    case "tool_call": {
      if (!ev.instance_id || !prev) return prev;
      const node = prev.agents[ev.instance_id];
      if (!node) return prev;
      return {
        ...prev,
        agents: { ...prev.agents, [ev.instance_id]: { ...node, toolCount: node.toolCount + 1 } },
      };
    }
    case "agent_end": {
      const node = prev?.agents[ev.instance_id];
      if (!prev || !node) return prev;
      return {
        ...prev,
        agents: { ...prev.agents, [ev.instance_id]: { ...node, status: "done" } },
      };
    }
    case "final":
    case "error":
      return prev ? { ...prev, active: false } : prev;
    default:
      return prev;
  }
}

/** Coalesce a streamed delta into the message's trailing step when it has the same kind AND
 *  producer (so concurrent swarm agents' runs stay in separate blocks); otherwise open a new
 *  step. Renders the chronological `thinking → tool → thinking` interleave faithfully. */
export function appendDelta(
  m: ChatMessage,
  kind: "thinking" | "text" | "agent_text",
  delta: string,
  agent: AgentRef | undefined
): ChatMessage {
  const steps = m.steps ?? [];
  const last = steps[steps.length - 1];
  if (last && last.kind === kind && sameInstance(last.agent, agent)) {
    const next = steps.slice();
    next[next.length - 1] = { ...last, text: last.text + delta };
    return { ...m, steps: next };
  }
  return { ...m, steps: [...steps, { id: newId(), kind, text: delta, agent }] };
}

/** Apply one stream frame to an assistant message, folding it the same way whether the frame
 *  arrived live (usechat's reducer) or is being replayed from a persisted trace (replayTrace). */
export function applyEvent(m: ChatMessage, ev: StreamEvent): ChatMessage {
  switch (ev.type) {
    case "thinking":
      return appendDelta(m, "thinking", ev.delta, tagOf(ev));
    case "text": {
      // Orchestrator text (untagged) is the agent's own answer — interleaved into the chain as
      // a `text` step (coalesced like thinking, so `text → tool → text` renders chronologically)
      // AND mirrored into `content` (the canonical answer string for Copy/regenerate/reload).
      // A sub-agent's text (tagged) is its report — an `agent_text` step inside that agent's
      // bubble, never the final answer.
      const agent = tagOf(ev);
      if (!agent) {
        return {
          ...appendDelta(m, "text", ev.delta, agent),
          content: m.content + ev.delta,
        };
      }
      return appendDelta(m, "agent_text", ev.delta, agent);
    }
    case "tool_call":
      return {
        ...m,
        steps: [
          ...(m.steps ?? []),
          {
            id: ev.tool_call_id ?? newId(),
            kind: "tool",
            agent: tagOf(ev),
            tool: {
              toolName: ev.tool_name,
              toolCallId: ev.tool_call_id,
              args: ev.args,
              done: false,
            },
          },
        ],
      };
    case "tool_result":
      // tool_call_ids are instance-namespaced by the backend, so this match stays correct
      // across concurrent same-spec dispatches.
      return {
        ...m,
        steps: (m.steps ?? []).map((s) =>
          s.kind === "tool" && s.tool.toolCallId === ev.tool_call_id && !s.tool.done
            ? { ...s, tool: { ...s.tool, result: ev.content, done: true } }
            : s
        ),
      };
    case "agent_start":
      return {
        ...m,
        agents: {
          ...(m.agents ?? {}),
          // `visibility` is the frame-stamped output_visibility (Task 2's backend stamping);
          // undefined for pre-stamp/legacy traces, resolved with a roster fallback at render time
          // (see lib/stepvisibility.ts's resolveVisibility).
          [ev.instance_id]: { name: ev.name, running: true, visibility: ev.visibility },
        },
      };
    case "agent_end": {
      const agents = m.agents ?? {};
      const prev = agents[ev.instance_id];
      return {
        ...m,
        agents: {
          ...agents,
          // Spread `prev` first so the visibility stamped on agent_start survives — this case used
          // to rebuild the entry from scratch (name + running only), silently dropping it.
          [ev.instance_id]: { ...prev, name: prev?.name ?? ev.name, running: false },
        },
      };
    }
    case "document":
      // An artifact card in the chain — a big tap target that opens the document
      // in the side panel (the auto-focus side effect lives in runStream, not here).
      return {
        ...m,
        steps: [
          ...(m.steps ?? []),
          {
            id: newId(),
            kind: "document",
            documentId: ev.document_id,
            title: ev.title,
            mimeType: ev.mime_type,
            action: ev.action,
          },
        ],
      };
    case "skill":
      // A "using/saved skill X" chip in the chain (parallel to the document card). Tagged with
      // the producing agent so it lands in the right bubble in swarm mode.
      return {
        ...m,
        steps: [
          ...(m.steps ?? []),
          {
            id: newId(),
            kind: "skill",
            skillName: ev.skill_name,
            action: ev.action,
            agent: tagOf(ev),
          },
        ],
      };
    case "final":
      // The streamed `text` deltas already built both `content` and the inline `text` step(s)
      // faithfully, so don't rewrite the steps here (ev.text is the WHOLE answer — overwriting
      // a single step with it would duplicate any pre-tool text fragment). Just finalize content
      // (falling back to ev.text for the no-stream case, where there are no text steps and the
      // bottom bubble renders it).
      return {
        ...m,
        content: ev.text || m.content,
        streaming: false,
      };
    case "error":
      return {
        ...m,
        streaming: false,
        error: ev.message,
      };
    default:
      return m;
  }
}

/** Rebuild a full assistant `ChatMessage` from a persisted trace (GET /api/conversations/{id}/messages'
 *  `trace`), folding the same frames through `applyEvent` the live stream used — so a reloaded
 *  conversation renders identical thinking blocks, tool chips, swarm lanes and document cards.
 *  `content` is the stored Message text, used only as a fallback if the trace produced no text
 *  itself (e.g. a defensively-empty trace); ordinarily the `final` frame already sets content. */
export function replayTrace(content: string, frames: StreamEvent[]): ChatMessage {
  const seed: ChatMessage = { id: newId(), role: "assistant", content: "", streaming: true, steps: [] };
  const result = frames.reduce(applyEvent, seed);
  return { ...result, streaming: false, content: result.content || content };
}

/** Rebuild the swarm flow snapshot (ContextPane diagram) from a persisted trace. `reduceFlow`'s
 *  `final` case sets `active: false`, which is exactly the desired reloaded (non-live) state, and
 *  it returns null for traces with no agent_start frames, self-guarding non-swarm turns. */
export function flowFromTrace(frames: StreamEvent[]): SwarmFlowState | null {
  return frames.reduce(reduceFlow, null);
}
