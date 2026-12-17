"use client";

import { useMemo } from "react";
import StatusBanner from "./StatusBanner";
import ProgressRail from "./ProgressRail";
import { parseCitations } from "@/lib/citations";
import { bannersFor } from "@/lib/status";
import { initialStreamState } from "@/lib/sse";
import type { StreamState } from "@/lib/sse";
import styles from "@/styles/chat.module.css";

export interface UiMessage {
  id: number;
  role: "user" | "assistant";
  /** User message text, or (for assistant) the query being answered. */
  text?: string;
  query?: string;
  /** Present on assistant messages only. */
  stream?: StreamState;
  failed?: boolean;
  failDetail?: string;
}

interface Props {
  message: UiMessage;
  activeCitationIndex: number | null;
  onCitationClick: (index: number) => void;
}

/**
 * Chat message: user bubbles, and assistant messages that
 * render streaming tokens, then final status banners and citation chips.
 * LLM output is plain text with parsed chips — no dangerouslySetInnerHTML,
 * no markdown autolinking.
 */
export default function ChatMessage({ message, activeCitationIndex, onCitationClick }: Props) {
  if (message.role === "user") {
    return <div className={styles.userMessage}>{message.text}</div>;
  }
  return (
    <AssistantMessage
      message={message}
      activeCitationIndex={activeCitationIndex}
      onCitationClick={onCitationClick}
    />
  );
}

function AssistantMessage({ message, activeCitationIndex, onCitationClick }: Props) {
  const stream = message.stream ?? initialStreamState;
  const { failed, failDetail } = message;
  const final = stream.final;

  const banners = useMemo(() => {
    if (failed) return [];
    if (stream.final) return bannersFor(stream.final);
    if (stream.pending) return bannersFor(stream.pending);
    if (stream.phase === "degraded" && stream.error) {
      return [{ kind: "degraded" as const, title: "Degraded answer", detail: stream.error }];
    }
    return [];
  }, [failed, failDetail, stream]);

  const segments = useMemo(() => parseCitations(stream.text), [stream.text]);
  const clickable = Boolean(final) && final?.status !== "abstained";
  const inFlight = !final && !failed && stream.phase !== "degraded";

  return (
    <div className={styles.assistantMessage}>
      {stream.phase === "connecting" && !failed && <div className={styles.connecting}>connecting…</div>}
      {inFlight && <ProgressRail visited={stream.visited} current={stream.node} />}

      {failed ? (
        <div className={`${styles.bannerBase} ${styles.degradedBanner}`} role="alert">
          <strong>Request failed.</strong> {failDetail}
          <div>
            <button
              className={styles.retryButton}
              onClick={() => window.dispatchEvent(new CustomEvent("finsight:reask", { detail: message.query }))}
            >
              Re-ask
            </button>
          </div>
        </div>
      ) : (
        <>
          {stream.text.length > 0 && (
            <div className={styles.answerText}>
              {segments.map((segment, i) =>
                segment.kind === "text" ? (
                  <span key={i}>{segment.value}</span>
                ) : (
                  <button
                    key={i}
                    className={`${styles.citationChip} ${
                      activeCitationIndex === segment.index ? styles.citationChipActive : ""
                    }`}
                    disabled={!clickable}
                    onClick={() => onCitationClick(segment.index)}
                    aria-label={`Open source ${segment.index}`}
                    title={`Source ${segment.index}`}
                  >
                    {segment.index}
                  </button>
                ),
              )}
            </div>
          )}
          {banners.map((banner, i) => (
            <StatusBanner key={i} banner={banner} />
          ))}
          {final?.status === "pending_review" && (
            <a className={styles.reviewLink} href="/reviews">
              Open the reviewer page →
            </a>
          )}
          {final && final.status !== "abstained" && final.sources.length > 0 && (
            <ul className={styles.sourceList}>
              {final.sources.map((source, i) => (
                <li key={i}>{source}</li>
              ))}
            </ul>
          )}
        </>
      )}
    </div>
  );
}
