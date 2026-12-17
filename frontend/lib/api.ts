/**
 * Client data layer. All calls go through the Next.js Route Handler proxy
 * (`/api/...`), which injects the server-side X-API-Key.
 *
 * An optional dev-only key override travels as a request header and is held
 * in React state only — never written to localStorage or cookies.
 */

import { parseSseFrame, initialStreamState, reduceStreamEvent } from "./sse";
import type { StreamState } from "./sse";
import type { AskResponse, AskStatus, PendingReviewsResponse, ReadinessResponse, SseEvent } from "./types";
import type { AskParams } from "./validation";

export const OVERRIDE_KEY_HEADER = "x-finsight-key-override";

function headers(overrideKey?: string): HeadersInit {
  const h: Record<string, string> = {};
  if (overrideKey) h[OVERRIDE_KEY_HEADER] = overrideKey;
  return h;
}

export interface AskHandlers {
  onEvent: (state: StreamState) => void;
}

export class AskHttpError extends Error {
  status: number;
  retryAfterSeconds: number | null;
  detail: unknown;

  constructor(status: number, retryAfterSeconds: number | null, detail: unknown) {
    super(`ask failed with status ${status}`);
    this.name = "AskHttpError";
    this.status = status;
    this.retryAfterSeconds = retryAfterSeconds;
    this.detail = detail;
  }
}

/** Streaming ask: GET /api/v1/ask/stream (SSE), reduced through StreamState. */
export async function streamAsk(
  params: AskParams,
  handlers: AskHandlers,
  signal: AbortSignal,
  overrideKey?: string,
): Promise<void> {
  const search = new URLSearchParams();
  search.set("query", params.query);
  search.set("k", String(params.k));
  if (params.ticker) search.set("ticker", params.ticker);
  if (params.fiscal_year) search.set("fiscal_year", String(params.fiscal_year));
  if (params.thread_id) search.set("thread_id", params.thread_id);

  const response = await fetch(`/api/v1/ask/stream?${search.toString()}`, {
    method: "GET",
    headers: headers(overrideKey),
    signal,
  });

  if (!response.ok || !response.body) {
    const retryAfter = response.headers.get("retry-after");
    let detail: unknown = null;
    try {
      detail = await response.json();
    } catch {
      detail = null;
    }
    throw new AskHttpError(
      response.status,
      retryAfter ? Number(retryAfter) : null,
      detail,
    );
  }

  let state = initialStreamState;
  handlers.onEvent(state);
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  // Frames are separated by a blank line; parse only complete frames.
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let separator = buffer.indexOf("\n\n");
    while (separator !== -1) {
      const frame = buffer.slice(0, separator);
      buffer = buffer.slice(separator + 2);
      const event = parseSseFrame(frame);
      if (event) state = reduceStreamEvent(state, event as SseEvent);
      handlers.onEvent(state);
      separator = buffer.indexOf("\n\n");
    }
  }
}

/** Non-streaming fallback, used only if SSE fails to open. */
export async function askOnce(
  params: AskParams,
  signal: AbortSignal,
  overrideKey?: string,
): Promise<AskResponse> {
  const response = await fetch("/api/v1/ask", {
    method: "POST",
    headers: { "content-type": "application/json", ...headers(overrideKey) },
    body: JSON.stringify(params),
    signal,
  });
  if (!response.ok) {
    const retryAfter = response.headers.get("retry-after");
    let detail: unknown = null;
    try {
      detail = await response.json();
    } catch {
      detail = null;
    }
    throw new AskHttpError(
      response.status,
      retryAfter ? Number(retryAfter) : null,
      detail,
    );
  }
  return (await response.json()) as AskResponse;
}

export async function fetchPendingReviews(
  overrideKey?: string,
): Promise<PendingReviewsResponse> {
  const response = await fetch("/api/v1/reviews/pending", { headers: headers(overrideKey) });
  if (!response.ok) {
    throw new AskHttpError(response.status, null, null);
  }
  return (await response.json()) as PendingReviewsResponse;
}

export async function submitReview(
  threadId: string,
  body: { approved: boolean; note?: string },
  overrideKey?: string,
): Promise<AskResponse> {
  const response = await fetch(`/api/v1/reviews/${encodeURIComponent(threadId)}`, {
    method: "POST",
    headers: { "content-type": "application/json", ...headers(overrideKey) },
    body: JSON.stringify(body),
  });
  if (!response.ok) {
    let detail: unknown = null;
    try {
      detail = await response.json();
    } catch {
      detail = null;
    }
    throw new AskHttpError(response.status, null, detail);
  }
  return (await response.json()) as AskResponse;
}

/**
 * Readiness badge data. `/ready` is unversioned and unauthenticated; a 503
 * still carries the per-check payload, so read the body either way.
 */
export async function fetchReadiness(overrideKey?: string): Promise<ReadinessResponse> {
  const response = await fetch("/api/ready", { headers: headers(overrideKey) });
  try {
    return (await response.json()) as ReadinessResponse;
  } catch {
    return { status: "degraded", checks: {} };
  }
}

export type { AskStatus };
