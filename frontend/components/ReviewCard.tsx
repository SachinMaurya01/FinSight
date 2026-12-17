"use client";

import { useState } from "react";
import { parseCitations } from "@/lib/citations";
import { validateNote } from "@/lib/validation";
import type { AskResponse, PendingReview } from "@/lib/types";
import styles from "@/styles/reviews.module.css";

interface Props {
  review: PendingReview;
  onDecide: (
    threadId: string,
    approved: boolean,
    note?: string,
  ) => Promise<
    | { ok: true; response: AskResponse }
    | { ok: false; gone?: boolean; message: string }
  >;
  onOpenThread: () => void;
}

type CardState =
  | { phase: "pending" }
  | { phase: "confirm"; decision: boolean }
  | { phase: "resolved"; response: AskResponse }
  | { phase: "error"; message: string };

/**
 * One pending HITL draft. Shows query, draft (with the disclaimer the
 * backend ships on every recommendation-like answer), sources, thread ID.
 * Decision is confirmed once, then POSTed as {approved, note}. 503 audit
 * failures keep the card pending; 404 refreshes the list.
 */
export default function ReviewCard({ review, onDecide, onOpenThread }: Props) {
  const [state, setState] = useState<CardState>({ phase: "pending" });
  const [note, setNote] = useState("");
  const [noteError, setNoteError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const startDecision = (approved: boolean) => {
    setNoteError(null);
    setState({ phase: "confirm", decision: approved });
  };

  const confirmDecision = async () => {
    if (state.phase !== "confirm") return;
    const noteError = validateNote(note);
    if (noteError) {
      setNoteError(noteError);
      return;
    }
    setBusy(true);
    const result = await onDecide(review.thread_id, state.decision, note || undefined);
    setBusy(false);
    if (result.ok) {
      setState({ phase: "resolved", response: result.response });
    } else if (result.gone) {
      setState({ phase: "pending" });
    } else {
      // Decision not applied (e.g. 503 audit failure): card stays pending.
      setState({ phase: "error", message: result.message });
    }
  };

  const draftSegments = parseCitations(review.answer ?? "");

  return (
    <article className={styles.card}>
      <header className={styles.cardHeader}>
        <span className={styles.threadId}>thread {review.thread_id.slice(0, 8)}…</span>
        {review.created_at ? (
          <span className={styles.createdAt}>{new Date(review.created_at * 1000).toLocaleString()}</span>
        ) : null}
      </header>
      <p className={styles.query}>
        <strong>Q:</strong> {review.query ?? "(query unavailable)"}
      </p>
      <div className={styles.draft}>
        {draftSegments.map((segment, i) =>
          segment.kind === "text" ? (
            <span key={i}>{segment.value}</span>
          ) : (
            <sup key={i} className={styles.draftCitation}>
              [{segment.index}]
            </sup>
          ),
        )}
        {!review.answer && <span className={styles.noDraft}>(draft unavailable)</span>}
      </div>
      {review.sources.length > 0 && (
        <ul className={styles.sources}>
          {review.sources.map((source, i) => (
            <li key={i}>{source}</li>
          ))}
        </ul>
      )}

      {state.phase === "pending" && (
        <div className={styles.actions}>
          <button className={styles.approve} onClick={() => startDecision(true)} disabled={busy}>
            Approve
          </button>
          <button className={styles.reject} onClick={() => startDecision(false)} disabled={busy}>
            Reject
          </button>
        </div>
      )}

      {state.phase === "confirm" && (
        <div className={styles.confirmBox}>
          <p>{state.decision ? "Approve" : "Reject"} this draft and resume its thread?</p>
          <textarea
            value={note}
            onChange={(e) => setNote(e.target.value)}
            placeholder="Optional note (≤ 2000 characters)"
            rows={2}
            maxLength={2000}
            aria-label="Review note"
          />
          {noteError && <div className={styles.noteError}>{noteError}</div>}
          <div className={styles.actions}>
            <button className={state.decision ? styles.approve : styles.reject} onClick={confirmDecision} disabled={busy}>
              {busy ? "Working…" : state.decision ? "Confirm approve" : "Confirm reject"}
            </button>
            <button className={styles.cancel} onClick={() => setState({ phase: "pending" })} disabled={busy}>
              Cancel
            </button>
          </div>
        </div>
      )}

      {state.phase === "error" && (
        <div className={styles.errorBanner} role="alert">
          {state.message}
          <div className={styles.actions}>
            <button className={styles.approve} onClick={() => startDecision(true)} disabled={busy}>
              Approve
            </button>
            <button className={styles.reject} onClick={() => startDecision(false)} disabled={busy}>
              Reject
            </button>
          </div>
        </div>
      )}

      {state.phase === "resolved" && (
        <div className={styles.resolved}>
          <div className={state.response.status === "degraded" ? styles.errorBanner : styles.approvedBanner}>
            {state.response.status === "degraded"
              ? "The resumed thread ended degraded; no answer was released."
              : state.response.status === "pending_review"
                ? "The thread paused for review again after this decision."
                : "Decision recorded. Resumed answer:"}
          </div>
          {state.response.answer && <div className={styles.finalAnswer}>{state.response.answer}</div>}
          <a href={`/?thread=${encodeURIComponent(review.thread_id)}`} className={styles.openThread}>
            Open this thread in chat →
          </a>
        </div>
      )}
    </article>
  );
}
