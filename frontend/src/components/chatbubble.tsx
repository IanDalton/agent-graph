import React, { useState } from "react";
import {
  Brain,
  Check,
  ChevronRight,
  Copy,
  FileText,
  Image as ImageIcon,
  Loader2,
  RefreshCw,
  Sparkles,
} from "lucide-react";

import { cn } from "@/lib/utils";
import type { Attachment, ChatMessage, Step } from "@/types";
import { ToolChip } from "@/components/toolchip";
import { Markdown } from "@/components/markdown";
import { useCopyToClipboard } from "@/components/ui/copybutton";
import { useApp } from "@/state/appcontext";
import { DISPATCH_TOOLS, isInternalStep } from "@/lib/stepvisibility";
import { DispatchPill } from "@/swarm/dispatchpill";

/** A collapsible reasoning run — one segment of the agent's thinking between tool calls.
 *  Shared with the swarm step renderer (SwarmStepItem). */
export function ThinkingBlock({ text }: { text: string }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="rounded-xl border border-white/10 bg-slate-900/40 text-xs text-muted-foreground">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        className="flex w-full items-center gap-2 rounded-xl px-2.5 py-1.5 text-left transition-colors hover:bg-white/5"
      >
        <ChevronRight
          className={cn("size-3 shrink-0 transition-transform", open && "rotate-90")}
        />
        <Brain className="size-3 shrink-0" />
        <span className="font-medium">Reasoning</span>
      </button>
      {open && (
        <pre className="whitespace-pre-wrap break-words border-t border-white/10 px-2.5 py-2 font-sans">
          {text}
        </pre>
      )}
    </div>
  );
}

/** The artifact card: a big tap target dropped into the chat when the agent creates
 *  (or revises) a document. Clicking it spotlights the document in the side panel.
 *  Shared with the swarm step renderer (SwarmStepItem). */
export function DocumentCard({
  step,
}: {
  step: Extract<Step, { kind: "document" }>;
}) {
  const { featureDocument } = useApp();
  return (
    <button
      type="button"
      onClick={() => featureDocument(step.documentId)}
      title="Open in the Documents panel"
      className="flex w-full items-center gap-3 rounded-xl border border-primary/30 bg-primary/10 px-3 py-3 text-left transition-colors hover:border-primary/60 hover:bg-primary/20"
    >
      <span className="flex size-10 shrink-0 items-center justify-center rounded-lg bg-primary/20">
        <FileText className="size-5 text-primary" />
      </span>
      <span className="min-w-0 flex-1">
        <span className="block truncate text-sm font-semibold">
          {step.title || "Document"}
        </span>
        <span className="block truncate text-xs text-muted-foreground">
          {step.action === "created" ? "Document created" : "Document updated"}
          {step.mimeType ? ` · ${step.mimeType}` : ""} · click to open
        </span>
      </span>
      <ChevronRight className="size-4 shrink-0 text-muted-foreground" />
    </button>
  );
}

/** The files a user attached to their message. A live turn carries base64 `data` (images render
 *  inline); after a reload only `document_id` is present, so the card opens the persisted document
 *  in the Documents panel. */
function AttachmentThumbs({ attachments }: { attachments: Attachment[] }) {
  const { featureDocument } = useApp();
  return (
    <div className="flex flex-wrap justify-end gap-2">
      {attachments.map((a, i) => {
        const isImage = a.mime_type.startsWith("image/");
        if (isImage && a.data) {
          return (
            <img
              key={i}
              src={`data:${a.mime_type};base64,${a.data}`}
              alt={a.filename}
              className="max-h-40 max-w-[12rem] rounded-xl border border-white/10 object-cover"
            />
          );
        }
        const Icon = isImage ? ImageIcon : FileText;
        const label = <span className="max-w-[10rem] truncate">{a.filename}</span>;
        const base =
          "flex items-center gap-2 rounded-xl border border-white/10 bg-slate-900/40 px-3 py-2 text-left text-xs text-muted-foreground";
        if (a.document_id) {
          return (
            <button
              key={i}
              type="button"
              onClick={() => featureDocument(a.document_id!)}
              title="Open in the Documents panel"
              className={cn(base, "transition-colors hover:border-white/20 hover:bg-white/5")}
            >
              <Icon className="size-4 shrink-0" />
              {label}
            </button>
          );
        }
        return (
          <div key={i} title={a.filename} className={base}>
            <Icon className="size-4 shrink-0" />
            {label}
          </div>
        );
      })}
    </div>
  );
}

/** A small "using/saved skill X" chip, dropped into the chain when the agent uses or authors
 *  a skill. Shared with the swarm step renderer (SwarmStepItem). */
export function SkillChip({ step }: { step: Extract<Step, { kind: "skill" }> }) {
  const label = step.action === "created" ? "Saved skill" : "Using skill";
  return (
    <div className="inline-flex items-center gap-2 self-start rounded-xl border border-primary/20 bg-primary/5 px-2.5 py-1.5 text-xs">
      <Sparkles className="size-3.5 shrink-0 text-primary" />
      <span className="text-muted-foreground">{label}</span>
      <span className="font-medium text-foreground">{step.skillName}</span>
    </div>
  );
}

/** Renders one node of the chronological chain in arrival order. */
function StepItem({ step }: { step: Step }) {
  const { showDebug } = useApp();
  // Reading mode: dispatch-tool steps (rare outside swarm, but kept uniform) collapse to a
  // summary pill; everything else `isInternalStep` flags (thinking, generic tool chips) is hidden.
  if (!showDebug) {
    if (step.kind === "tool" && DISPATCH_TOOLS.has(step.tool.toolName ?? "")) {
      return <DispatchPill step={step} />;
    }
    if (isInternalStep(step)) return null;
  }
  if (step.kind === "thinking") {
    if (!step.text.trim()) return null;
    return <ThinkingBlock text={step.text} />;
  }
  if (step.kind === "text") {
    // The main agent's own answer, interleaved in the chain (same styling as the bottom bubble).
    return step.text.trim() ? (
      <div className="break-words rounded-2xl border border-white/10 bg-slate-900/40 px-4 py-2.5 text-sm leading-relaxed text-foreground">
        <Markdown>{step.text}</Markdown>
      </div>
    ) : null;
  }
  if (step.kind === "document") {
    return <DocumentCard step={step} />;
  }
  if (step.kind === "skill") {
    return <SkillChip step={step} />;
  }
  // agent_text only appears in swarm mode (rendered by SwarmStepItem); render plainly if it
  // ever reaches the default renderer.
  if (step.kind === "agent_text") {
    return step.text.trim() ? (
      <div className="whitespace-pre-wrap rounded-xl border border-white/10 bg-slate-900/40 px-2.5 py-2 text-xs text-muted-foreground">
        {step.text}
      </div>
    ) : null;
  }
  return <ToolChip tool={step.tool} />;
}

/** Low-profile, hover-revealed action row on a completed assistant turn. */
function MessageActions({
  content,
  onRegenerate,
}: {
  content: string;
  onRegenerate?: () => void;
}) {
  const { copied, copy } = useCopyToClipboard();

  const btn =
    "rounded-md p-1.5 text-muted-foreground transition-colors hover:bg-white/5 hover:text-foreground";

  return (
    <div className="flex items-center gap-1 opacity-0 transition-opacity group-hover:opacity-100">
      <button
        type="button"
        onClick={() => copy(content)}
        aria-label="Copy"
        title="Copy"
        className={btn}
      >
        {copied ? (
          <Check className="size-3.5 text-emerald-500" />
        ) : (
          <Copy className="size-3.5" />
        )}
      </button>
      {onRegenerate && (
        <button
          type="button"
          onClick={onRegenerate}
          aria-label="Regenerate"
          title="Regenerate"
          className={btn}
        >
          <RefreshCw className="size-3.5" />
        </button>
      )}
    </div>
  );
}

/** Memoized: the useChat reducer preserves the identity of untouched messages, so a streaming
 *  delta re-renders only the in-flight bubble instead of (and re-parsing markdown for) every
 *  bubble in the conversation. Callers must keep `renderSteps` referentially stable per message. */
export const ChatBubble = React.memo(function ChatBubble({
  message,
  onRegenerate,
  renderSteps,
}: {
  message: ChatMessage;
  /** Provided only for the latest assistant turn (re-runs the last prompt). */
  onRegenerate?: () => void;
  /** Optional custom renderer for the WHOLE steps array. Lets a mode group steps —
   *  e.g. swarm wraps each sub-agent's contiguous run in a coloured bubble. */
  renderSteps?: (steps: Step[]) => React.ReactNode;
}) {
  const { showDebug } = useApp();
  const isUser = message.role === "user";
  const steps = message.steps ?? [];
  // In reading mode, filtered-out steps (thinking / generic tool chips) don't count as visible
  // output — otherwise a live turn spending its whole time in hidden tool calls would show nothing
  // at all until the first text delta, looking frozen. When showDebug is true this is exactly
  // `steps.length`, so the debug-on rendering is unchanged.
  const visibleStepCount = showDebug
    ? steps.length
    : steps.filter((s) => !isInternalStep(s)).length;
  const empty = !message.content && visibleStepCount === 0;
  // A finished assistant turn is "complete" once it has produced *something* — normally answer
  // content, but also a thinking-only turn (steps but no text): the backend's empty-answer fallback
  // (see main.stream_run) keeps that case rare, but the guard ensures such a turn still renders as
  // done (shows actions, no stuck spinner) rather than appearing hung.
  const completed =
    !isUser && !message.streaming && !message.error && (!!message.content || steps.length > 0);
  // On a live turn the answer is interleaved into the chain as `text` step(s); the bottom content
  // bubble is then redundant and is suppressed. Reloaded history turns carry content but no steps,
  // so they still fall back to the bottom bubble.
  const hasInlineText = steps.some((s) => s.kind === "text");

  return (
    <div className={cn("group flex w-full", isUser ? "justify-end" : "justify-start")}>
      <div className={cn("max-w-[80%] space-y-2", isUser ? "items-end" : "items-start")}>
        {isUser && message.attachments && message.attachments.length > 0 && (
          <AttachmentThumbs attachments={message.attachments} />
        )}

        {!isUser && steps.length > 0 &&
          (renderSteps ? (
            renderSteps(steps)
          ) : (
            <div className="space-y-1.5">
              {steps.map((s) => (
                <StepItem key={s.id} step={s} />
              ))}
            </div>
          ))}

        {!hasInlineText && (message.content || (!isUser && empty && message.streaming)) && (
          <div
            className={cn(
              "break-words rounded-2xl px-4 py-2.5 text-sm leading-relaxed",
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

        {completed && (
          <MessageActions content={message.content} onRegenerate={onRegenerate} />
        )}
      </div>
    </div>
  );
});
