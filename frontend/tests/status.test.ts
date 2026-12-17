import { describe, expect, it } from "vitest";
import { bannersFor } from "@/lib/status";
import type { AskResponse } from "@/lib/types";

function response(partial: Partial<AskResponse>): AskResponse {
  return {
    thread_id: "t",
    status: "completed",
    answer: "answer",
    sources: [],
    provider: null,
    tier: null,
    verification: { passed: true, failed_claims: [], verified_claims: [], reasons: [] },
    reason: null,
    caveat: null,
    ...partial,
  };
}

describe("bannersFor", () => {
  it("completed with passing verification has no banner", () => {
    expect(bannersFor(response({}))).toEqual([]);
  });

  it("completed with failed verification renders a warning with claims and caveat — never dropped", () => {
    const banners = bannersFor(
      response({
        caveat: "Verification failed: claims ungrounded.",
        verification: {
          passed: false,
          failed_claims: [{ claim: "Revenue was $1T", reason: "source mismatch" }],
          verified_claims: [],
          reasons: ["numeric"],
        },
      }),
    );
    expect(banners).toHaveLength(1);
    expect(banners[0].kind).toBe("verification");
    expect(banners[0].detail).toContain("Revenue was $1T");
    expect(banners[0].detail).toContain("source mismatch");
  });

  it("pending_review links to the reviewer gate", () => {
    const banners = bannersFor(response({ status: "pending_review" }));
    expect(banners[0].kind).toBe("pending_review");
  });

  it("abstained shows the backend reason with no citations implied", () => {
    const banners = bannersFor(response({ status: "abstained", reason: "no_relevant_chunks", caveat: "c" }));
    expect(banners[0].kind).toBe("abstained");
    expect(banners[0].detail).toContain("no_relevant_chunks");
  });

  it("degraded shows the reason and is alert-level", () => {
    const banners = bannersFor(response({ status: "degraded", reason: "request timed out" }));
    expect(banners[0].kind).toBe("degraded");
    expect(banners[0].detail).toContain("timed out");
  });
});
