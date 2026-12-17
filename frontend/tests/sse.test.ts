import { describe, expect, it } from "vitest";
import { initialStreamState, parseSseFrame, reduceStreamEvent } from "@/lib/sse";
import type { AskResponse } from "@/lib/types";

const completed: AskResponse = {
  thread_id: "t1",
  status: "completed",
  answer: "Final answer [1].",
  sources: ["AAPL 10-K FY2023 | Item 8"],
  citations: [
    {
      index: 1,
      ticker: "AAPL",
      cik: "320193",
      form_type: "10-K",
      fiscal_period: "FY2023",
      fiscal_year: 2023,
      section: "Item 8",
      accession: "acc",
      filed_at: "2023-11-03",
      chunk_index: 7,
      chunk_type: "text",
      text: "passage",
    },
  ],
  provider: "openai",
  tier: "medium",
  verification: { passed: true, failed_claims: [], verified_claims: [], reasons: [] },
  reason: null,
  caveat: null,
};

function askResponse(partial: Partial<AskResponse>): AskResponse {
  return { ...completed, ...partial };
}

describe("reduceStreamEvent", () => {
  it("start binds the thread and clears connecting", () => {
    const state = reduceStreamEvent(initialStreamState, { event: "start", data: { thread_id: "abc" } });
    expect(state.phase).toBe("streaming");
    expect(state.threadId).toBe("abc");
  });

  it("token appends to the buffer", () => {
    let state = initialStreamState;
    state = reduceStreamEvent(state, { event: "token", data: { node: "call_llm", token: "Hel" } });
    state = reduceStreamEvent(state, { event: "token", data: { node: "call_llm", token: "lo" } });
    expect(state.text).toBe("Hello");
    expect(state.phase).toBe("streaming");
  });

  it("node events build the visited rail and capture chunks", () => {
    let state = initialStreamState;
    state = reduceStreamEvent(state, { event: "node", data: { node: "retrieve", update: {} } });
    state = reduceStreamEvent(state, {
      event: "node",
      data: { node: "compress", update: { chunks: [{ ticker: "AAPL", section: "Item 8" }] } },
    });
    state = reduceStreamEvent(state, { event: "node", data: { node: "retrieve", update: {} } });
    expect(state.visited).toEqual(["retrieve", "compress"]);
    expect(state.chunks).toEqual([{ ticker: "AAPL", section: "Item 8" }]);
  });

  it("pending_review replaces the partial answer with the draft", () => {
    const draft = askResponse({ status: "pending_review", answer: "DRAFT — not investment advice" });
    let state = reduceStreamEvent(initialStreamState, { event: "token", data: { node: "call_llm", token: "par" } });
    state = reduceStreamEvent(state, { event: "pending_review", data: draft });
    expect(state.phase).toBe("pending_review");
    expect(state.text).toBe("DRAFT — not investment advice");
    expect(state.pending?.thread_id).toBe("t1");
  });

  it("error event marks degraded with the reason", () => {
    const state = reduceStreamEvent(initialStreamState, {
      event: "error",
      data: { status: "degraded", reason: "request timed out" },
    });
    expect(state.phase).toBe("degraded");
    expect(state.error).toBe("request timed out");
  });

  it("done replaces buffered text with the authoritative final answer", () => {
    let state = reduceStreamEvent(initialStreamState, { event: "token", data: { node: "call_llm", token: "partial" } });
    state = reduceStreamEvent(state, { event: "done", data: completed });
    expect(state.phase).toBe("done");
    expect(state.text).toBe("Final answer [1].");
    expect(state.final?.status).toBe("completed");
  });

  it("handles out-of-order done without pending_review", () => {
    const state = reduceStreamEvent(initialStreamState, { event: "done", data: completed });
    expect(state.phase).toBe("done");
    expect(state.final).toEqual(completed);
    expect(state.pending).toBeNull();
  });

  it("done with pending_review status also stores the pending draft", () => {
    const draft = askResponse({ status: "pending_review", answer: "draft" });
    const state = reduceStreamEvent(initialStreamState, { event: "done", data: draft });
    expect(state.final?.status).toBe("pending_review");
    expect(state.pending?.status).toBe("pending_review");
  });

  it("done carrying degraded status surfaces the reason", () => {
    const degraded = askResponse({ status: "degraded", answer: null, reason: "provider exhausted" });
    const state = reduceStreamEvent(initialStreamState, { event: "done", data: degraded });
    expect(state.phase).toBe("done");
    expect(state.error).toBe("provider exhausted");
  });
});

describe("parseSseFrame", () => {
  it("parses event + data lines", () => {
    const event = parseSseFrame('event: start\ndata: {"thread_id":"t9"}');
    expect(event).toEqual({ event: "start", data: { thread_id: "t9" } });
  });

  it("joins multi-line data", () => {
    const event = parseSseFrame('event: token\ndata: {"token":"a\\nb"}');
    expect(event && event.event).toBe("token");
  });

  it("returns null for unknown or empty frames", () => {
    expect(parseSseFrame("event: ping\ndata: {}")).toBeNull();
    expect(parseSseFrame("data: {}")).toBeNull();
    expect(parseSseFrame("event: token")).toBeNull();
  });
});
