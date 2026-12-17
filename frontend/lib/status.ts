import type { AskResponse } from "./types";

/**
 * Status rendering map. Every non-silent outcome gets a
 * distinct banner; verification warnings are never dropped.
 */
export type BannerKind =
  | "verification"
  | "pending_review"
  | "abstained"
  | "degraded"
  | "ok";

export interface Banner {
  kind: BannerKind;
  title: string;
  detail?: string;
}

export function bannersFor(response: AskResponse): Banner[] {
  const banners: Banner[] = [];
  if (response.status === "degraded") {
    banners.push({
      kind: "degraded",
      title: "Degraded answer",
      detail: response.reason ?? "The pipeline could not produce a grounded answer.",
    });
    return banners;
  }
  if (response.status === "abstained") {
    banners.push({
      kind: "abstained",
      title: "No answer provided",
      detail: [response.reason, response.caveat].filter(Boolean).join(" — ") || undefined,
    });
    return banners;
  }
  if (response.status === "pending_review") {
    banners.push({
      kind: "pending_review",
      title: "Paused for human review",
      detail:
        "This looks like an investment recommendation; a reviewer must approve it before the final answer is released.",
    });
    return banners;
  }
  // completed
  if (response.verification && response.verification.passed === false) {
    banners.push({
      kind: "verification",
      title: "Verification warning",
      detail: [
        response.caveat,
        ...response.verification.failed_claims.map(
          (c) => `${c.claim}${c.reason ? ` (${c.reason})` : ""}`,
        ),
      ]
        .filter(Boolean)
        .join(" | "),
    });
  }
  return banners;
}
