import { useCallback, useEffect, useRef } from "react";
import { Eye, EyeOff } from "lucide-react";

import { Button } from "@/components/ui/button";
import { ScrollArea } from "@/components/ui/scroll-area";
import { useApp } from "@/state/appcontext";
import { useChat } from "@/hooks/usechat";
import { useStickyScroll } from "@/hooks/usestickyscroll";
import { ChatBubble } from "@/components/chatbubble";
import { Composer } from "@/components/composer";
import { ModeIcon, MODE_OPTIONS } from "@/components/modeicon";
import { SwarmSteps } from "@/swarm/swarmsteps";
import type { Attachment, ChatMessage, Conversation, Mode, Step } from "@/types";

/** A message composed before a conversation exists (new-chat flow), replayed once on mount. */
type PendingMessage = { text: string; attachments: Attachment[] };

/** Shown when pendingNewChat: mode picker cards above + composer below. Sending a message
 *  without picking a mode defaults to regular chat. */
function PendingCanvas({
  onPick,
  onSend,
  projectName,
}: {
  onPick: (mode: Mode) => void;
  onSend: (text: string, attachments: Attachment[]) => void;
  projectName?: string | null;
}) {
  return (
    <div className="flex h-full flex-col bg-slate-950">
      <div className="flex flex-1 flex-col items-center justify-center px-4">
        <div className="w-full max-w-lg">
          <h2 className="mb-1 text-center text-xl font-semibold text-white">
            Start a new conversation
          </h2>
          <p className="mb-8 text-center text-sm text-muted-foreground">
            {projectName ? (
              <>
                In project <span className="font-medium text-foreground">{projectName}</span> —
                choose a mode, or just type below
              </>
            ) : (
              "Choose a mode, or just type below for a regular chat"
            )}
          </p>
          <div className="flex flex-col gap-3">
            {MODE_OPTIONS.map((opt) => (
              <button
                key={opt.mode}
                type="button"
                onClick={() => onPick(opt.mode)}
                className="flex items-center gap-4 rounded-xl border border-white/10 bg-white/5 px-5 py-4 text-left transition-colors hover:border-white/20 hover:bg-white/10"
              >
                <ModeIcon mode={opt.mode} className="size-6 shrink-0 text-muted-foreground" />
                <span>
                  <span className="block font-medium text-white">{opt.label}</span>
                  <span className="block text-sm text-muted-foreground">{opt.desc}</span>
                </span>
              </button>
            ))}
          </div>
        </div>
      </div>
      <div className="mx-auto w-full max-w-3xl">
        <Composer disabled={false} sending={false} onSend={onSend} onStop={() => { }} />
      </div>
    </div>
  );
}

/** One chat row. Exists so the swarm `renderSteps` closure is memoized per message
 *  (keyed on the message's `agents`), keeping the memoized ChatBubble's props stable
 *  for untouched messages during streaming. */
function MessageRow({
  message,
  swarm,
  onRegenerate,
}: {
  message: ChatMessage;
  swarm: boolean;
  onRegenerate?: () => void;
}) {
  const renderSteps = useCallback(
    (steps: Step[]) => <SwarmSteps steps={steps} agents={message.agents} />,
    [message.agents]
  );
  return (
    <ChatBubble
      message={message}
      renderSteps={swarm ? renderSteps : undefined}
      onRegenerate={onRegenerate}
    />
  );
}

/**
 * The middle "Dynamic Canvas" for an open conversation. Regular/research and swarm threads
 * share this renderer — swarm mode only swaps in the swarm-aware step renderer and header
 * fallback title; future modes (Council debate) will branch on `conversation.mode` in
 * `Canvas` below, each its own component, without touching the shell.
 */
function ConversationCanvas({
  conversation,
  userId,
  onTurnComplete,
  autoSend,
  onAutoSent,
}: {
  conversation: Conversation;
  userId: string;
  onTurnComplete: () => void;
  autoSend?: PendingMessage;
  onAutoSent?: () => void;
}) {
  const swarm = conversation.mode === "swarm";
  const { showDebug, setShowDebug } = useApp();
  const { messages, sending, send, stop, regenerate } = useChat(
    conversation.conversation_id,
    userId,
    onTurnComplete
  );
  const viewportRef = useStickyScroll(messages);
  const autoSentRef = useRef(false);

  // Fire the deferred message once on mount (from composing before picking a mode).
  // The ref guard keeps it to a single send under React StrictMode's double mount.
  useEffect(() => {
    if (autoSend && !autoSentRef.current) {
      autoSentRef.current = true;
      send(autoSend.text, autoSend.attachments);
      onAutoSent?.();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    <div className="flex h-full flex-col bg-slate-950">
      <header className="flex items-center gap-2 border-b border-white/10 px-4 py-3">
        <ModeIcon mode={conversation.mode} className="size-4 text-muted-foreground" />
        <span className="text-sm font-medium">
          {conversation.title ?? (swarm ? "Agent swarm" : "Regular chat")}
        </span>
        <Button
          variant="ghost"
          size="icon"
          className="ml-auto size-7 text-muted-foreground hover:text-foreground"
          title={showDebug ? "Hide internal steps" : "Show internal steps"}
          onClick={() => setShowDebug(!showDebug)}
        >
          {showDebug ? <Eye className="size-4" /> : <EyeOff className="size-4" />}
        </Button>
      </header>

      <ScrollArea className="flex-1" viewportRef={viewportRef}>
        <div className="mx-auto flex max-w-3xl flex-col gap-4 p-4">
          {messages.length === 0 && (
            <div className="py-16 text-center text-sm text-muted-foreground">
              Start the conversation below.
            </div>
          )}
          {messages.map((m, i) => {
            const isLastAssistant =
              m.role === "assistant" && i === messages.length - 1;
            return (
              <MessageRow
                key={m.id}
                message={m}
                swarm={swarm}
                onRegenerate={isLastAssistant && !sending ? regenerate : undefined}
              />
            );
          })}
        </div>
      </ScrollArea>

      <div className="mx-auto w-full max-w-3xl">
        <Composer disabled={sending} sending={sending} onSend={send} onStop={stop} />
      </div>
    </div>
  );
}

export function Canvas({ onTurnComplete }: { onTurnComplete: () => void }) {
  const {
    activeConversation,
    userId,
    pendingNewChat,
    newConversation,
    activeProjectId,
    projects,
  } = useApp();
  const pendingMessageRef = useRef<PendingMessage | null>(null);
  const conversation = activeConversation;

  if (!conversation) {
    if (pendingNewChat) {
      const projectName =
        projects.find((p) => p.project_id === activeProjectId)?.title ?? null;
      return (
        <PendingCanvas
          projectName={activeProjectId ? projectName || "Untitled project" : null}
          onPick={(mode) => void newConversation(mode)}
          onSend={(text, attachments) => {
            pendingMessageRef.current = { text, attachments };
            void newConversation("regular");
          }}
        />
      );
    }
    return (
      <div className="flex h-full items-center justify-center text-sm text-muted-foreground">
        Select or create a conversation.
      </div>
    );
  }

  // Keying by id resets per-conversation chat state cleanly when switching threads.
  return (
    <ConversationCanvas
      key={conversation.conversation_id}
      conversation={conversation}
      userId={userId}
      onTurnComplete={onTurnComplete}
      autoSend={pendingMessageRef.current ?? undefined}
      onAutoSent={() => { pendingMessageRef.current = null; }}
    />
  );
}
