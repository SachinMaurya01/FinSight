import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import ReviewCard from "@/components/ReviewCard";
import type { AskResponse, PendingReview } from "@/lib/types";

const review: PendingReview = {
  thread_id: "thread-abc123",
  query: "Should I buy AAPL now?",
  answer: "I recommend buying. Not investment advice — requires reviewer approval.",
  sources: ["AAPL 10-K FY2023 | Item 7"],
  reason: "recommendation",
  created_at: 1700000000,
};

const resumed: AskResponse = {
  thread_id: "thread-abc123",
  status: "completed",
  answer: "Final approved answer.",
  sources: [],
  provider: "openai",
  tier: "medium",
  verification: { passed: true, failed_claims: [], verified_claims: [], reasons: [] },
  reason: null,
  caveat: null,
};

function jsonResponse(status: number, body: unknown, headers: Record<string, string> = {}) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json", ...headers },
  });
}

describe("ReviewCard", () => {
  beforeEach(() => {
    vi.stubGlobal("fetch", vi.fn());
  });
  afterEach(() => {
    vi.unstubAllGlobals();
    cleanup();
  });

  it("approve POSTs {approved:true, note} to /v1/reviews/{thread_id} and renders the resumed answer", async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse(200, resumed));
    vi.stubGlobal("fetch", fetchMock);
    render(
      <ReviewCard
        review={review}
        onDecide={async (threadId, approved, note) => {
          const res = await fetch(`/api/v1/reviews/${threadId}`, {
            method: "POST",
            headers: { "content-type": "application/json" },
            body: JSON.stringify({ approved, note }),
          });
          if (!res.ok) return { ok: false, message: `HTTP ${res.status}` };
          return { ok: true, response: (await res.json()) as AskResponse };
        }}
        onOpenThread={() => {}}
      />,
    );

    await userEvent.click(screen.getByRole("button", { name: "Approve" }));
    await userEvent.click(screen.getByRole("button", { name: "Confirm approve" }));

    await waitFor(() => expect(screen.getByText("Final approved answer.")).toBeTruthy());
    expect(fetchMock).toHaveBeenCalledWith(
      "/api/v1/reviews/thread-abc123",
      expect.objectContaining({ method: "POST" }),
    );
    const body = JSON.parse((fetchMock.mock.calls[0] as unknown[])[1] ? String((fetchMock.mock.calls[0] as any[])[1].body) : "{}");
    expect(body).toEqual({ approved: true, note: undefined });
  });

  it("a 503 audit failure keeps the card pending and shows the error", async () => {
    render(
      <ReviewCard
        review={review}
        onDecide={async () => ({ ok: false, message: "Audit write failed — decision not applied; the draft stays pending." })}
        onOpenThread={() => {}}
      />,
    );
    await userEvent.click(screen.getByRole("button", { name: "Reject" }));
    await userEvent.click(screen.getByRole("button", { name: "Confirm reject" }));

    expect(await screen.findByRole("alert")).toBeTruthy();
    // The decision buttons are still offered: the draft stays pending.
    expect(screen.getByRole("button", { name: "Approve" })).toBeTruthy();
    expect(screen.queryByText(/Final approved/)).toBeNull();
  });

  it("reject shows the withheld message the backend returns", async () => {
    const withheld: AskResponse = { ...resumed, status: "completed", answer: "The answer was withheld after review." };
    render(
      <ReviewCard
        review={review}
        onDecide={async () => ({ ok: true, response: withheld })}
        onOpenThread={() => {}}
      />,
    );
    await userEvent.click(screen.getByRole("button", { name: "Reject" }));
    await userEvent.click(screen.getByRole("button", { name: "Confirm reject" }));
    expect(await screen.findByText("The answer was withheld after review.")).toBeTruthy();
  });
});
