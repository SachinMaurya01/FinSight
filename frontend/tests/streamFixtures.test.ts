import { describe, expect, it } from "vitest";
import { initialStreamState, parseSseFrame, reduceStreamEvent } from "@/lib/sse";
import type { StreamState } from "@/lib/sse";
import type { AskResponse } from "@/lib/types";
import { bannersFor } from "@/lib/status";

/**
 * Integration-level fixtures: recorded SSE streams (what
 * `src/api/routes.py` emits) are replayed through parse + reduce for every
 * terminal path: completed, abstained, pending_review, degraded, timeout.
 */

const COMPLETED_RESPONSE: AskResponse = {
  thread_id: "th-done",
  status: "completed",
  answer: "Net sales rose 9% to $383.3B [1].",
  sources: ["AAPL 10-K FY2023 | Item 8"],
  provider: "openai",
  tier: "medium",
  verification: { passed: true, failed_claims: [], verified_claims: [], reasons: [] },
  reason: null,
  caveat: null,
};

const ABSTAINED_RESPONSE: AskResponse = {
  ...COMPLETED_RESPONSE,
  thread_id: "th-abstain",
  status: "abstained",
  answer: "",
  sources: [],
  reason: "no_relevant_chunks",
  caveat: "No filing passages matched the question closely enough.",
};

const PENDING_RESPONSE: AskResponse = {
  ...COMPLETED_RESPONSE,
  thread_id: "th-pending",
  status: "pending_review",
  answer: "I recommend buying 100 shares. Not investment advice — pending reviewer approval.",
};

const DEGRADED_RESPONSE: AskResponse = {
  ...COMPLETED_RESPONSE,
  thread_id: "th-degraded",
  status: "degraded",
  answer: null,
  sources: [],
  reason: "DegradedResponseError: all providers failed",
};

const COMPLETED_STREAM = [
  'event: start\ndata: {"thread_id":"th-done"}',
  'event: node\ndata: {"node":"classify","update":{"tier":"medium"}}',
  'event: node\ndata: {"node":"retrieve","update":{"chunks":[{"ticker":"AAPL","filing_type":"10-K","fiscal_period":"FY2023","section":"Item 8","chunk_type":"text"}]}}',
  'event: token\ndata: {"node":"call_llm","token":"Net sales rose 9%"}',
  'event: token\ndata: {"node":"call_llm","token":" to $383.3B [1]."}',
  `event: done\ndata: ${JSON.stringify(COMPLETED_RESPONSE)}`,
];

const ABSTAINED_STREAM = [
  'event: start\ndata: {"thread_id":"th-abstain"}',
  'event: node\ndata: {"node":"retrieve","update":{}}',
  `event: done\ndata: ${JSON.stringify(ABSTAINED_RESPONSE)}`,
];

const PENDING_STREAM = [
  'event: start\ndata: {"thread_id":"th-pending"}',
  'event: token\ndata: {"node":"call_llm","token":"I recommend buy…"}',
  `event: pending_review\ndata: ${JSON.stringify(PENDING_RESPONSE)}`,
  `event: done\ndata: ${JSON.stringify(PENDING_RESPONSE)}`,
];

const TIMEOUT_STREAM = [
  'event: start\ndata: {"thread_id":"th-done"}',
  'event: token\ndata: {"node":"call_llm","token":"partial…"}',
  'event: error\ndata: {"status":"degraded","reason":"request timed out"}',
];

const DEGRADED_STREAM = [
  'event: start\ndata: {"thread_id":"th-degraded"}',
  `event: error\ndata: {"status":"degraded","reason":"DegradedResponseError: all providers failed"}`,
];

function replay(frames: string[]): StreamState {
  return frames.reduce(
    (state, frame) => {
      const event = parseSseFrame(frame);
      return event ? reduceStreamEvent(state, event) : state;
    },
    initialStreamState,
  );
}

describe("recorded SSE fixtures", () => {
  it("completed path: streamed tokens then authoritative final with citations", () => {
    const state = replay(COMPLETED_STREAM);
    expect(state.phase).toBe("done");
    expect(state.threadId).toBe("th-done");
    expect(state.text).toBe(COMPLETED_RESPONSE.answer);
    expect(state.visited).toEqual(["classify", "retrieve"]);
    expect(state.final?.citations?.[0]?.text).toBeUndefined; // citation text only when the delta ships
    expect(bannersFor(state.final!)).toEqual([]);
  });

  it("abstained path: no-answer card, empty sources by design", () => {
    const state = replay(ABSTAINED_STREAM);
    expect(state.final?.status).toBe("abstained");
    const banners = bannersFor(state.final!);
    expect(banners[0].kind).toBe("abstained");
    expect(state.final?.sources).toEqual([]);
  });

  it("pending_review path: draft replaces partial answer, gate banner shown", () => {
    // Intermediate state after the pending_review frame alone:
    let state = replay(PENDING_STREAM.slice(0, 3));
    expect(state.phase).toBe("pending_review");
    expect(state.text).toContain("Not investment advice");
    expect(bannersFor(state.pending!)[0].kind).toBe("pending_review");
    // The trailing done frame keeps the draft visible with final.status.
    state = replay(PENDING_STREAM);
    expect(state.phase).toBe("done");
    expect(state.final?.status).toBe("pending_review");
  });

  it("timeout path: degraded banner, no client-side retry", () => {
    const state = replay(TIMEOUT_STREAM);
    expect(state.phase).toBe("degraded");
    expect(state.error).toBe("request timed out");
    const banners = bannersFor(state.final ?? ({ ...COMPLETED_RESPONSE, status: "degraded", reason: state.error } as AskResponse));
    expect(banners[0].kind).toBe("degraded");
  });

  it("degraded path: provider-failure reason surfaces", () => {
    const state = replay(DEGRADED_STREAM);
    expect(state.phase).toBe("degraded");
    expect(state.error).toContain("DegradedResponseError");
  });
});
