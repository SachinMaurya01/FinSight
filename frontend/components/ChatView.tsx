"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { useSearchParams } from "next/navigation";
import ChatMessage, { type UiMessage } from "./ChatMessage";
import ChatComposer from "./Composer";
import ThreadSidebar from "./ThreadSidebar";
import CitationDrawer, { type CitationSelection } from "./CitationDrawer";
import { askOnce, streamAsk, AskHttpError } from "@/lib/api";
import { initialStreamState, reduceStreamEvent } from "@/lib/sse";
import type { StreamState } from "@/lib/sse";
import { validateAskInput } from "@/lib/validation";
import styles from "@/styles/chat.module.css";

let nextMessageId = 1;

export default function ChatView() {
  const [messages, setMessages] = useState<UiMessage[]>([]);
  const [threads, setThreads] = useState<string[]>([]);
  const [activeThread, setActiveThread] = useState<string | null>(null);
  const [streaming, setStreaming] = useState(false);
  const [cooldownSeconds, setCooldownSeconds] = useState(0);
  const [composerError, setComposerError] = useState<string | null>(null);
  /** Dev-only key override; React state only, never persisted. */
  const [overrideKey, setOverrideKey] = useState("");
  const [drawer, setDrawer] = useState<CitationSelection | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const pendingStreamRef = useRef<StreamState | null>(null);
  const rafRef = useRef<number | null>(null);
  const bottomRef = useRef<HTMLDivElement | null>(null);

  // A reviewer approval links back here as /?thread=<id> to re-attach context.
  const searchParams = useSearchParams();
  useEffect(() => {
    const thread = searchParams.get("thread");
    if (thread) {
      setActiveThread(thread);
      setThreads((prev) => (prev.includes(thread) ? prev : [...prev, thread]));
    }
  }, [searchParams]);

  useEffect(() => {
    // Abort any in-flight stream when the user navigates away.
    return () => abortRef.current?.abort();
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages]);

  const patchMessage = useCallback((id: number, patch: (m: UiMessage) => UiMessage) => {
    setMessages((prev) => prev.map((m) => (m.id === id ? patch(m) : m)));
  }, []);

  const flushStream = useCallback(
    (id: number) => {
      if (rafRef.current !== null) return;
      rafRef.current = requestAnimationFrame(() => {
        rafRef.current = null;
        const next = pendingStreamRef.current;
        if (next) patchMessage(id, (m) => ({ ...m, stream: next }));
      });
    },
    [patchMessage],
  );

  const applyCooldown = useCallback((seconds: number | null) => {
    const wait = Number.isFinite(seconds) && seconds !== null && seconds > 0 ? Math.ceil(seconds) : 30;
    setCooldownSeconds(wait);
    const timer = setInterval(() => {
      setCooldownSeconds((s) => {
        if (s <= 1) clearInterval(timer);
        return Math.max(0, s - 1);
      });
    }, 1000);
  }, []);

  const handleAsk = useCallback(
    async (input: { query: string; k: string; ticker: string; fiscalYear: string }) => {
      setComposerError(null);
      const validated = validateAskInput({ ...input, threadId: activeThread ?? undefined });
      if (!validated.ok || !validated.params) {
        setComposerError(validated.error ?? "Invalid input.");
        return;
      }
      if (streaming) return;

      const controller = new AbortController();
      abortRef.current = controller;
      const userMsg: UiMessage = { id: nextMessageId++, role: "user", text: validated.params.query };
      const assistantId = nextMessageId++;
      const assistantMsg: UiMessage = {
        id: assistantId,
        role: "assistant",
        query: validated.params.query,
        stream: initialStreamState,
      };
      setMessages((prev) => [...prev, userMsg, assistantMsg]);
      setStreaming(true);

      const onEvent = (state: StreamState) => {
        pendingStreamRef.current = state;
        flushStream(assistantId);
        if (state.threadId) {
          const threadId = state.threadId;
          setThreads((prev) => (prev.includes(threadId) ? prev : [...prev, threadId]));
          setActiveThread(threadId);
        }
      };

      const failMessage = (detail: string) => {
        patchMessage(assistantId, (m) => ({ ...m, failed: true, failDetail: detail }));
      };

      try {
        await streamAsk(validated.params, { onEvent }, controller.signal, overrideKey || undefined);
        // Final state lands through the last onEvent flush.
        if (rafRef.current !== null) {
          cancelAnimationFrame(rafRef.current);
          rafRef.current = null;
        }
        const finalState = pendingStreamRef.current;
        if (finalState) patchMessage(assistantId, (m) => ({ ...m, stream: finalState }));
      } catch (error) {
        if (controller.signal.aborted) return; // re-ask/navigation abort: drop silently
        if (error instanceof AskHttpError) {
          if (error.status === 429) {
            applyCooldown(error.retryAfterSeconds);
            failMessage("Rate limited. Wait for the cooldown before asking again.");
          } else {
            // Surface 422 and other rejections from the backend.
            failMessage(`Request rejected (HTTP ${error.status}): ${JSON.stringify(error.detail).slice(0, 400)}`);
          }
        } else if (error instanceof TypeError) {
          // SSE failed to open → single non-streaming fallback.
          try {
            const response = await askOnce(validated.params, controller.signal, overrideKey || undefined);
            const fallbackState = reduceStreamEvent(initialStreamState, { event: "done", data: response });
            patchMessage(assistantId, (m) => ({ ...m, stream: fallbackState }));
          } catch (fallbackError) {
            if (fallbackError instanceof AskHttpError) {
              if (fallbackError.status === 429) applyCooldown(fallbackError.retryAfterSeconds);
              failMessage(
                `Streaming and fallback both failed (HTTP ${fallbackError.status}). ${JSON.stringify(
                  fallbackError.detail,
                ).slice(0, 300)}`,
              );
            } else {
              failMessage("Could not reach the backend.");
            }
          }
        } else {
          failMessage("The stream dropped. Ask again explicitly (no auto-retry).");
        }
      } finally {
        setStreaming(false);
        abortRef.current = null;
        pendingStreamRef.current = null;
      }
    },
    [activeThread, applyCooldown, flushStream, overrideKey, patchMessage, streaming],
  );

  const selectThread = useCallback((threadId: string | null) => {
    setActiveThread(threadId);
  }, []);

  return (
    <div className={styles.chat}>
      <ThreadSidebar
        threads={threads}
        activeThread={activeThread}
        onSelect={selectThread}
        overrideKey={overrideKey}
        onOverrideKeyChange={setOverrideKey}
      />
      <section className={styles.answerPane} aria-label="conversation">
        <div className={styles.messages}>
          {messages.length === 0 && (
            <div className={styles.empty}>
              Ask a question about the 10-K corpus. Answers stream in with inline citations like [1].
            </div>
          )}
          {messages.map((message) => (
            <ChatMessage
              key={message.id}
              message={message}
              activeCitationIndex={drawer?.messageId === message.id ? drawer.index : null}
              onCitationClick={(index) => setDrawer({ messageId: message.id, index })}
            />
          ))}
          <div ref={bottomRef} />
        </div>
        <ChatComposer
          onSubmit={handleAsk}
          disabled={streaming}
          cooldownSeconds={cooldownSeconds}
          error={composerError}
          activeThread={activeThread}
        />
      </section>
      {drawer && (
        <CitationDrawer
          selection={drawer}
          message={messages.find((m) => m.id === drawer.messageId) ?? null}
          onClose={() => setDrawer(null)}
        />
      )}
    </div>
  );
}
