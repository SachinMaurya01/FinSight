"use client";

import { useCallback, useEffect, useState } from "react";
import ReviewCard from "./ReviewCard";
import { fetchPendingReviews, submitReview, AskHttpError } from "@/lib/api";
import type { PendingReview } from "@/lib/types";
import styles from "@/styles/reviews.module.css";

/**
 * Reviewer page: polls `GET /v1/reviews/pending` every 10s while the
 * tab is visible (the backend has no push channel). Approve/reject resumes
 * the paused graph thread. Compliance invariants: the UI offers no way to
 * bypass the gate, always renders the draft disclaimer, and surfaces failed
 * audit writes (503) instead of silently retrying.
 */
export default function ReviewsView() {
  const [pending, setPending] = useState<PendingReview[] | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      const data = await fetchPendingReviews();
      setPending(data.pending);
      setLoadError(null);
    } catch (error) {
      setLoadError(
        error instanceof AskHttpError ? `Could not load pending reviews (HTTP ${error.status}).` : "Could not load pending reviews.",
      );
    }
  }, []);

  useEffect(() => {
    refresh();
    const timer = setInterval(() => {
      if (document.visibilityState === "visible") refresh();
    }, 10_000);
    return () => clearInterval(timer);
  }, [refresh]);

  const decide = useCallback(
    async (threadId: string, approved: boolean, note?: string) => {
      try {
        return { ok: true as const, response: await submitReview(threadId, { approved, note }) };
      } catch (error) {
        if (error instanceof AskHttpError) {
          if (error.status === 404) {
            // No longer pending (someone decided meanwhile) → refresh list.
            refresh();
            return { ok: false as const, gone: true as const, message: "No longer pending — list refreshed." };
          }
          return {
            ok: false as const,
            gone: false as const,
            // 503 audit-write failure and others: decision NOT applied.
            message:
              error.status === 503
                ? "Audit write failed — decision not applied; the draft stays pending."
                : `Decision failed (HTTP ${error.status}).`,
          };
        }
        return { ok: false as const, gone: false as const, message: "Decision failed: backend unreachable." };
      }
    },
    [refresh],
  );

  return (
    <div className={styles.page}>
      <div className={styles.header}>
        <h1>Pending reviews</h1>
        <button className={styles.refresh} onClick={refresh}>
          Refresh
        </button>
      </div>
      {loadError && (
        <div className={styles.errorBanner} role="alert">
          {loadError}
        </div>
      )}
      {pending !== null && pending.length === 0 && (
        <div className={styles.empty}>
          No drafts are waiting for review. Recommendation-like drafts expire after 7 days (Redis TTL).
        </div>
      )}
      <ul className={styles.cards}>
        {(pending ?? []).map((review) => (
          <li key={review.thread_id}>
            <ReviewCard review={review} onDecide={decide} onOpenThread={refresh} />
          </li>
        ))}
      </ul>
    </div>
  );
}
