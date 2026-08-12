import { useCallback, useEffect, useRef, useState, type KeyboardEvent } from "react";
import { Loader2, Send, Square } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { cn } from "@/lib/utils";
import { streamCopilot } from "@/api/stream";
import { applyEvent, newId } from "@/hooks/foldevents";
import { ThinkingBlock } from "@/components/chatbubble";
import { Markdown } from "@/components/markdown";
import { useApp } from "@/state/appcontext";
import type { ChatMessage, Step } from "@/types";

/** Placeholder for a `propose_*` tool step: a bordered chip naming the proposed action.
 *  Task 4 swaps this seam for the real actionable card (diff preview + Apply/Reject). */
function renderProposal(step: Extract<Step, { kind: "tool" }>) {
  return (
    <div className="rounded-xl border border-dashed border-primary/40 bg-primary/5 px-3 py-2 text-xs text-muted-foreground">
      Proposal:{" "}
      <span className="font-mono font-medium text-foreground">{step.tool.toolName}</span>
    </div>
  );
}

/** Renders one node of the copilot's chronological chain: reasoning collapses into
 *  `ThinkingBlock`, answer text renders as markdown, `propose_*` tool steps route through
 *  {@link renderProposal}, and every other tool step (internal plumbing) renders nothing. */
function CopilotStepItem({ step }: { step: Step }) {
  if (step.kind === "thinking") {
    return step.text.trim() ? <ThinkingBlock text={step.text} /> : null;
  }
  if (step.kind === "text") {
    return step.text.trim() ? (
      <div className="break-words rounded-2xl border border-white/10 bg-slate-900/40 px-3 py-2 text-sm leading-relaxed text-foreground">
        <Markdown>{step.text}</Markdown>
      </div>
    ) : null;
  }
  if (step.kind === "tool") {
    return (step.tool.toolName ?? "").startsWith("propose_") ? renderProposal(step) : null;
  }
  return null;
}

/** One chat turn. Mirrors ChatBubble's shape but stays local to the copilot panel — no
 *  regenerate/copy actions, no swarm agent lanes, since a copilot turn never delegates. */
function CopilotBubble({ message }: { message: ChatMessage }) {
  const isUser = message.role === "user";
  const steps = message.steps ?? [];
  // On a live turn the answer is interleaved into the chain as `text` step(s); suppress the
  // redundant bottom bubble in that case (mirrors ChatBubble's `hasInlineText` guard).
  const hasInlineText = steps.some((s) => s.kind === "text");
  const empty = !message.content && steps.length === 0;

  return (
    <div className={cn("flex w-full", isUser ? "justify-end" : "justify-start")}>
      <div className="max-w-[92%] space-y-1.5">
        {!isUser && steps.length > 0 && (
          <div className="space-y-1.5">
            {steps.map((s) => (
              <CopilotStepItem key={s.id} step={s} />
            ))}
          </div>
        )}
        {!hasInlineText && (message.content || (!isUser && empty && message.streaming)) && (
          <div
            className={cn(
              "break-words rounded-2xl px-3 py-2 text-sm leading-relaxed",
              isUser
                ? "whitespace-pre-wrap bg-primary text-primary-foreground"
                : "border border-white/10 bg-slate-900/40 text-foreground"
            )}
          >
            {isUser ? message.content : <Markdown>{message.content}</Markdown>}
            {!isUser && message.streaming && empty && (
              <Loader2 className="inline size-4 animate-spin align-middle text-muted-foreground" />
            )}
          </div>
        )}
        {message.error && (
          <div className="rounded-xl border border-destructive/50 bg-destructive/10 px-3 py-2 text-xs text-destructive">
            {message.error}
          </div>
        )}
      </div>
    </div>
  );
}

/** The copilot chat panel: a small stateless-backend chat (POST /api/copilot/stream, no
 *  server-side conversation — every turn resends the full history) that lets the user ask the
 *  roster copilot to reshape the org chart. Proposal tool calls render as placeholder chips for
 *  now (Task 4 wires the real cards + apply flow). Local `messages` state is intentionally NOT
 *  lifted or persisted — see rosterchart.tsx for how it survives the Config⇄Copilot toggle while
 *  still resetting when the dialog itself closes. */
export function CopilotPanel({ onError }: { onError: (msg: string) => void }) {
  const { userId, model, effort } = useApp();
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [text, setText] = useState("");
  const [sending, setSending] = useState(false);
  const abortRef = useRef<AbortController | null>(null);

  const patchLast = useCallback((patch: (m: ChatMessage) => ChatMessage) => {
    setMessages((prev) => {
      if (prev.length === 0) return prev;
      const copy = prev.slice();
      copy[copy.length - 1] = patch(copy[copy.length - 1]);
      return copy;
    });
  }, []);

  const send = useCallback(async () => {
    const value = text.trim();
    if (!value || sending) return;
    setText("");
    const history: ChatMessage[] = [
      ...messages,
      { id: newId(), role: "user", content: value },
    ];
    setMessages([
      ...history,
      { id: newId(), role: "assistant", content: "", streaming: true, steps: [] },
    ]);
    const controller = new AbortController();
    abortRef.current = controller;
    setSending(true);
    try {
      await streamCopilot(
        {
          user_id: userId,
          messages: history.map((m) => ({ role: m.role, content: m.content })),
          model: model || undefined,
          effort: effort || undefined,
        },
        (event) => {
          patchLast((m) => applyEvent(m, event));
          if (event.type === "error") onError(event.message);
        },
        controller.signal
      );
    } catch (err) {
      if (!controller.signal.aborted) {
        const msg = err instanceof Error ? err.message : String(err);
        patchLast((m) => ({ ...m, streaming: false, error: msg }));
        onError(msg);
      }
    } finally {
      setSending(false);
    }
  }, [text, sending, messages, userId, model, effort, patchLast, onError]);

  const stop = useCallback(() => {
    abortRef.current?.abort();
    patchLast((m) => (m.streaming ? { ...m, streaming: false } : m));
    setSending(false);
  }, [patchLast]);

  // The dialog can close mid-stream (rosterchart.tsx unmounts this panel outright when it does)
  // — without this, the fetch/SSE loop and the local llama.cpp generation it's driving would keep
  // running for a turn nobody is listening to, and reopening + sending again would race two turns.
  useEffect(() => () => abortRef.current?.abort(), []);

  const onKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    // The composer lives inside the roster Dialog, which closes on Escape — stop it from
    // bubbling there while the user is mid-message.
    e.stopPropagation();
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      void send();
    }
  };

  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="flex min-h-0 flex-1 flex-col gap-2 overflow-y-auto p-3">
        {messages.length === 0 ? (
          <p className="text-xs text-muted-foreground">
            Ask the copilot to add an agent, wire up messaging, or reshape the roster — it will
            propose changes here before anything is applied.
          </p>
        ) : (
          messages.map((m) => <CopilotBubble key={m.id} message={m} />)
        )}
      </div>
      <div className="border-t border-border p-2">
        <div className="flex items-end gap-1.5 rounded-xl border border-white/10 bg-slate-900/40 p-1.5">
          <Textarea
            value={text}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={onKeyDown}
            placeholder="Ask the copilot…"
            rows={1}
            className="max-h-32 min-h-[36px] resize-none overflow-y-auto border-0 bg-transparent px-2 py-1.5 text-sm shadow-none focus-visible:ring-0"
          />
          {sending ? (
            <Button
              type="button"
              size="icon"
              variant="secondary"
              onClick={stop}
              aria-label="Stop"
              className="size-8 shrink-0 rounded-lg"
            >
              <Square className="size-3.5 fill-current" />
            </Button>
          ) : (
            <Button
              type="button"
              size="icon"
              onClick={() => void send()}
              disabled={!text.trim()}
              aria-label="Send"
              className="size-8 shrink-0 rounded-lg"
            >
              <Send className="size-4" />
            </Button>
          )}
        </div>
        <p className="mt-1 px-1 text-[10px] text-muted-foreground/60">
          Enter to send · Shift+Enter for newline
        </p>
      </div>
    </div>
  );
}
