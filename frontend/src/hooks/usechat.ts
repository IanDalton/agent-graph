import { useCallback, useEffect, useReducer, useRef, useState } from "react";

import { api } from "@/api/client";
import { streamChat } from "@/api/stream";
import { applyEvent, flowFromTrace, newId, reduceFlow, replayTrace } from "@/hooks/foldevents";
import { useApp } from "@/state/appcontext";
import type { Attachment, ChatMessage, StreamEvent, SwarmFlowState } from "@/types";

type Action =
  | { kind: "load"; messages: ChatMessage[] }
  | { kind: "user"; id: string; content: string; assistantId: string; attachments?: Attachment[] }
  | { kind: "regenerate"; assistantId: string }
  | { kind: "stopped" }
  | { kind: "event"; event: StreamEvent };

/** Apply an update to the in-flight (last) assistant message. */
function patchLast(
  messages: ChatMessage[],
  patch: (m: ChatMessage) => ChatMessage
): ChatMessage[] {
  if (messages.length === 0) return messages;
  const idx = messages.length - 1;
  const copy = messages.slice();
  copy[idx] = patch(copy[idx]);
  return copy;
}

function reducer(state: ChatMessage[], action: Action): ChatMessage[] {
  switch (action.kind) {
    case "load":
      return action.messages;
    case "user":
      return [
        ...state,
        { id: action.id, role: "user", content: action.content, attachments: action.attachments },
        { id: action.assistantId, role: "assistant", content: "", streaming: true, steps: [] },
      ];
    case "regenerate": {
      // Drop a trailing assistant turn (the one being regenerated) and add a fresh
      // streaming placeholder, leaving the preceding user message intact.
      const trimmed =
        state.length && state[state.length - 1].role === "assistant"
          ? state.slice(0, -1)
          : state.slice();
      return [
        ...trimmed,
        { id: action.assistantId, role: "assistant", content: "", streaming: true, steps: [] },
      ];
    }
    case "stopped":
      // Manual interrupt: clear the typing indicator on the in-flight turn (idempotent).
      return patchLast(state, (m) => (m.streaming ? { ...m, streaming: false } : m));
    case "event":
      return patchLast(state, (m) => applyEvent(m, action.event));
    default:
      return state;
  }
}

export function useChat(
  conversationId: string | null,
  userId: string,
  onTurnComplete?: () => void
) {
  const { model, effort, featureDocument, refreshConversations, setSwarmFlow } = useApp();
  const [messages, dispatch] = useReducer(reducer, []);
  const [sending, setSending] = useState(false);
  const abortRef = useRef<AbortController | null>(null);
  // Latest swarm flow snapshot (kept in a ref so the streaming callback never reads a stale
  // closure); mirrored into AppContext for the ContextPane flow diagram.
  const flowRef = useRef<SwarmFlowState | null>(null);
  // True once a turn has started in this conversation. The component is keyed by
  // conversation id (Canvas), so a real conversation switch remounts useChat and this
  // ref starts false again — we deliberately never reset it within the effect below.
  const turnStartedRef = useRef(false);

  // Load persisted history whenever the active conversation changes.
  useEffect(() => {
    // A turn has already started here — the first message of a brand-new chat is
    // auto-sent on mount, and React StrictMode invokes this effect a second time.
    // Nothing is persisted server-side yet, so re-loading would fetch [] and wipe the
    // live turn (and the abort below would kill its stream). Leave local state intact.
    if (turnStartedRef.current) return;
    abortRef.current?.abort();
    dispatch({ kind: "load", messages: [] });
    if (!conversationId) return;
    let cancelled = false;
    (async () => {
      try {
        const stored = await api.getMessages(conversationId, userId);
        if (cancelled || turnStartedRef.current) return;
        dispatch({
          kind: "load",
          messages: stored.map((m) =>
            m.role === "assistant" && m.trace && m.trace.length > 0
              ? { ...replayTrace(m.content, m.trace), attachments: m.attachments }
              : {
                  id: newId(),
                  role: m.role,
                  content: m.content,
                  attachments: m.attachments,
                }
          ),
        });
        // Rebuild the swarm flow diagram (ContextPane) from the last traced assistant turn, so
        // reopening a swarm conversation shows its fan-out instead of a stale flow from whatever
        // conversation was viewed previously. Non-swarm traces fold to null (no agent_start).
        const lastTraced = [...stored]
          .reverse()
          .find((m) => m.role === "assistant" && m.trace && m.trace.length > 0);
        setSwarmFlow(lastTraced ? flowFromTrace(lastTraced.trace!) : null);
      } catch (err) {
        // Mirror the success path's guard: a stale rejection from a conversation we've since
        // navigated away from (cancelled) or that already started a live turn (turnStartedRef)
        // must not stomp whatever's now on screen — e.g. wiping conversation B's just-loaded flow,
        // or a live turn's in-progress flow, with this dead conversation A's null.
        if (cancelled || turnStartedRef.current) return;
        console.error("failed to load messages", err);
        // Don't leave a stale flow diagram (from whatever conversation was viewed previously)
        // on screen when this conversation's history failed to load.
        setSwarmFlow(null);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [conversationId, userId, setSwarmFlow]);

  // Shared streaming core for both fresh sends and regenerations. Dispatches each
  // event into the reducer; a user-initiated abort is swallowed (no error frame).
  const runStream = useCallback(
    async (prompt: string, signal: AbortSignal, attachments: Attachment[] = []) => {
      try {
        await streamChat(
          {
            user_id: userId,
            conversation_id: conversationId!,
            prompt,
            // Omit when unset so the backend falls back to its configured defaults.
            model: model || undefined,
            effort: effort || undefined,
            // Only the live base64 bytes are uploaded; reload-only refs (document_id) are skipped.
            attachments: attachments
              .filter((a) => a.data)
              .map((a) => ({ filename: a.filename, mime_type: a.mime_type, data: a.data! })),
          },
          (event) => {
            dispatch({ kind: "event", event });
            // Keep the swarm flow diagram (ContextPane) in step with the live trace.
            const nextFlow = reduceFlow(flowRef.current, event);
            if (nextFlow !== flowRef.current) {
              flowRef.current = nextFlow;
              setSwarmFlow(nextFlow);
            }
            // Spotlight a freshly created document: the side panel flips to the Documents
            // tab and opens it while the turn is still streaming.
            if (event.type === "document" && event.action === "created") {
              featureDocument(event.document_id);
            }
          },
          signal
        );
      } catch (err) {
        if (!signal.aborted) {
          dispatch({ kind: "event", event: { type: "error", message: String(err) } });
        }
      } finally {
        setSending(false);
        await refreshConversations().catch((err) => {
          console.error("failed to refresh conversations", err);
        });
        onTurnComplete?.();
      }
    },
    [
      conversationId,
      userId,
      model,
      effort,
      onTurnComplete,
      featureDocument,
      refreshConversations,
      setSwarmFlow,
    ]
  );

  const send = useCallback(
    async (prompt: string, attachments: Attachment[] = []) => {
      if (!conversationId || (!prompt.trim() && attachments.length === 0) || sending) return;
      const controller = new AbortController();
      abortRef.current = controller;
      turnStartedRef.current = true;
      setSending(true);
      flowRef.current = null;
      setSwarmFlow(null);
      dispatch({ kind: "user", id: newId(), content: prompt, assistantId: newId(), attachments });
      await runStream(prompt, controller.signal, attachments);
    },
    [conversationId, sending, runStream, setSwarmFlow]
  );

  // Abort the in-flight stream and clear the turn's typing indicator.
  const stop = useCallback(() => {
    abortRef.current?.abort();
    dispatch({ kind: "stopped" });
    setSending(false);
  }, []);

  // Re-run the most recent user prompt, replacing the trailing assistant turn
  // (no duplicate user bubble).
  const regenerate = useCallback(async () => {
    if (!conversationId || sending) return;
    const lastUser = [...messages].reverse().find((m) => m.role === "user");
    if (!lastUser) return;
    const controller = new AbortController();
    abortRef.current = controller;
    turnStartedRef.current = true;
    setSending(true);
    flowRef.current = null;
    setSwarmFlow(null);
    dispatch({ kind: "regenerate", assistantId: newId() });
    // Re-send the same uploads — but only those still carrying live bytes. After a reload the
    // attachments are reload-only refs (document_id, no data), so a regenerated turn omits them.
    await runStream(lastUser.content, controller.signal, lastUser.attachments ?? []);
  }, [conversationId, sending, messages, runStream, setSwarmFlow]);

  return { messages, sending, send, stop, regenerate };
}
