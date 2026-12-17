/**
 * Types mirrored from `src/api/schemas.py`.
 * Keep in sync with the Pydantic models; the backend delta adds `citations`.
 */

export type AskStatus = "completed" | "pending_review" | "abstained" | "degraded";

export interface FailedClaim {
  claim: string;
  reason?: string;
}

export interface Verification {
  passed: boolean;
  failed_claims: FailedClaim[];
  verified_claims: string[];
  reasons: string[];
}

/** Expanded citation; `text` is populated once the backend delta ships. */
export interface Citation {
  index: number;
  ticker: string | null;
  cik: string | null;
  form_type: string | null;
  fiscal_period: string | null;
  fiscal_year: number | null;
  section: string | null;
  accession: string | null;
  filed_at: string | null;
  chunk_index: number | null;
  chunk_type: "text" | "table" | string;
  unit_scale?: string | null;
  text: string | null;
}

export interface AskResponse {
  thread_id: string;
  status: AskStatus;
  answer: string | null;
  sources: string[];
  /** Additive field; optional until the backend ships it. */
  citations?: Citation[];
  provider: string | null;
  tier: string | null;
  verification?: Verification | null;
  reason: string | null;
  caveat: string | null;
}

export interface PendingReview {
  thread_id: string;
  query: string | null;
  answer: string | null;
  sources: string[];
  reason: string | null;
  created_at?: number | null;
}

export interface PendingReviewsResponse {
  pending: PendingReview[];
}

export interface ReadinessCheck {
  ok: boolean;
  detail?: string | null;
}

export interface ReadinessResponse {
  status: "ok" | "degraded";
  checks: Record<string, ReadinessCheck>;
}

export type SseEvent =
  | { event: "start"; data: { thread_id: string } }
  | { event: "node"; data: { node: string; update: unknown } }
  | { event: "token"; data: { node: string; token: string } }
  | { event: "pending_review"; data: AskResponse }
  | { event: "error"; data: { status: "degraded"; reason: string } }
  | { event: "done"; data: AskResponse };

/** Pipeline order for the progress rail. */
export const NODE_ORDER = [
  "classify",
  "parse_query",
  "retrieve",
  "compress",
  "call_llm",
  "verify_citations",
  "human_review_gate",
  "finalize",
] as const;

/**
 * Metadata-only chunk capture from `node` SSE update payloads (interim
 * fallback). The UI never invents passage text, so no content field is kept.
 */
export interface ChunkMeta {
  ticker?: string | null;
  cik?: string | number | null;
  filing_type?: string | null;
  form_type?: string | null;
  fiscal_period?: string | null;
  fiscal_year?: number | null;
  section?: string | null;
  accession?: string | null;
  filed_at?: string | null;
  chunk_index?: number | null;
  chunk_type?: string | null;
  unit_scale?: string | null;
}
