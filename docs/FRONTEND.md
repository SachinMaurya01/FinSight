# FinSight Frontend Specification (P2 — Product Surface)

Status: **spec** — implementation lives in `frontend/` and is a follow-up task.

Scope: the four P2 product-surface features from `FinSight-prd.md`:

1. **Chat** — ask questions against the 10-K corpus.
2. **Streaming** — token-by-token answers over the existing SSE endpoint.
3. **Clickable citations** — inline `[n]` markers open a panel showing the source passage.
4. **Reviewer page** — approve or reject pending HITL drafts.

This is a UI layer over the existing FastAPI service. **No new backend stage is added or
removed**; the only backend delta is additive (§6) and exists to make citation expansion
possible, as the PRD requires.

---

## 1. Stack

| Choice | Value | Why |
|---|---|---|
| Framework | Next.js (App Router) + TypeScript + React | First-class streaming rendering, controlled client state for citation chips and reviewer tables |
| Location | `frontend/` (separate app; backend stays Python) | Keeps the Python pipeline untouched |
| Styling | Plain CSS Modules (no UI kit) | KISS; nothing to vend |
| Data | Native `fetch` + `EventSource` (or a small SSE wrapper) | No extra client libraries |
| State | Local component state; no global store | Single-user tool; threads are per-session |

Dependency note (AGENTS.md §2.3): Node.js + Next.js is a new stack for this repo, approved
by the project owner. Backend dependencies are unchanged.

## 2. Architecture and the API-key rule

The browser **never** receives the FinSight API key. All calls go through a thin Next.js
Route Handler proxy (`frontend/app/api/[...path]/route.ts`) that:

- forwards the request to `FINSIGHT_BASE_URL` (server-side env var),
- injects `X-API-Key` from the server-only `FINSIGHT_API_KEY` env var,
- streams SSE responses through byte-for-byte (`text/event-stream` is not buffered).

The `done`/`pending_review` SSE payloads carry the resumed `AskResponse`; both are proxied
unmodified. For local development an optional in-memory key override may be typed into the
UI; it is held in React state only and is never written to `localStorage` or cookies.

```
Browser ── fetch /api/v1/ask ──► Next.js Route Handler ── X-API-Key ──► FastAPI /v1/ask
        ◄── SSE /api/v1/ask/stream ── proxied stream ◄── /v1/ask/stream
```

Environment (placeholders only; `.env` is git-ignored):

```
# frontend/.env.example
FINSIGHT_BASE_URL=http://localhost:8000   # server-side
FINSIGHT_API_KEY=your-key-here            # server-side, never NEXT_PUBLIC_*
```

## 3. Pages

### 3.1 Chat — `/`

Single page, three regions:

| Region | Behavior |
|---|---|
| Thread sidebar | Local list of thread IDs seen this session (in-memory). Selecting a thread re-attaches `thread_id` on the next ask so the checkpointer resumes context. History itself is rendered from this session's messages only — the backend is the source of truth, not the browser. |
| Answer pane | User + assistant messages. Assistant messages render streaming tokens, then final status-specific banners and citation chips (§5). |
| Composer | Query textarea (3–1000 chars, enforced client-side and surfaced from 422s), optional filters: `ticker` (matches `^[A-Z.\-]{1,10}$`), `fiscal_year` (2000–2100), `k` (1–20, default 5). Enter submits; Shift+Enter newline. |

On submit the client calls `GET /api/v1/ask/stream` with the query-string params the
backend expects (`query`, `k`, `ticker`, `fiscal_year`, `thread_id`). Non-streaming
`POST /v1/ask` is used only as a fallback if SSE fails to open.

### 3.2 Reviewer — `/reviews`

The HITL gate surface.

| Element | Behavior |
|---|---|
| Pending list | Polls `GET /v1/reviews/pending` every 10 s while the tab is visible (polling only — the backend has no push channel for reviews). Each card shows query, draft answer, sources, thread ID, and the fixed "not investment advice" disclaimer template that ships with every recommendation-like draft. |
| Decision | Approve / Reject buttons plus an optional note. Confirms once, then `POST /v1/reviews/{thread_id}` with `{approved: boolean, note?: string}`. |
| Result | The response is the resumed `AskResponse`. Approve → show the final answer inline on the card (and jump to that thread in chat). Reject → show the withheld message the backend returns. |
| Failure modes | 503 (audit write failed) → error banner, decision **not** applied, card stays pending. 404 (no longer pending) → refresh list. Empty state explains that pending drafts expire after 7 days (Redis TTL). |

Compliance invariants carried over from the backend (AGENTS.md §3.2): the UI must not
offer any way to bypass the gate, must always render the disclaimer on drafts, and must
surface failed audit writes rather than silently retrying.

## 4. Streaming contract

Events are exactly what `src/api/routes.py` emits:

| Event | Payload | UI behavior |
|---|---|---|
| `start` | `{thread_id}` | Bind the message to the thread; clear "connecting" state |
| `node` | `{node, update}` | Progress rail: classify → parse_query → retrieve → compress → call_llm → verify_citations → human_review_gate → finalize. Also opportunistically captures `chunks` from update payloads for the interim citation fallback (§5) |
| `token` | `{node, token}` | Append to the streaming answer buffer (buffered via `requestAnimationFrame`) |
| `pending_review` | full `AskResponse` | Replace the partial answer with the draft + disclaimer; show "paused for human review" banner with a link to `/reviews` |
| `error` | `{status: "degraded", reason}` | Show degraded banner with the reason; mark message failed; allow re-ask |
| `done` | full `AskResponse` | Replace the buffered text with the final answer (server output is authoritative), render citations and status banners |

Handling rules:

- Cancel: `AbortController`; the in-flight request is aborted when the user navigates or re-asks.
- Timeout: the server ends the stream with `error` after `REQUEST_TIMEOUT_SECONDS` (default 60 s) — render it as the degraded banner, do not attempt client-side retry storms.
- 429: the proxy surfaces `Retry-After`; the composer shows a cooldown instead of auto-retrying.
- No hidden reconnects: a dropped stream is surfaced as a degraded message; the user re-asks explicitly (the backend has no resume/token-offset support).

## 5. Clickable citations

- The answer text contains inline markers like `[1]`. The renderer parses them into
  superscript chips (`<button>` elements, not raw HTML — LLM output is **never** passed to
  `dangerouslySetInnerHTML`).
- Clicking a chip opens a side drawer showing the cited passage plus its metadata:
  ticker, CIK, form, fiscal period/year, section (Item 1A / 7 / 7A / 8), accession,
  `chunk_index`, chunk type (text/table), and the passage text itself. Clicking a cited
  chip can also highlight all other markers of the same source.

**Backend delta (additive, flagged per AGENTS.md §2.2):** the API currently returns
`sources` as deduplicated *labels only* (e.g. `"AAPL 10-K FY2023 | Item 8"`) — there is no
passage text and no index→source mapping, so the PRD's "expand the source passage" cannot
be satisfied with the current response. The spec therefore adds:

- `AskResponse.citations: list[Citation]` where `Citation = {index, ticker, cik, form_type, fiscal_period, fiscal_year, section, accession, filed_at, chunk_index, chunk_type, unit_scale, text}` — built in `finalize` from the already-retrieved `state["chunks"]` (no new retrieval work, no pipeline change, purely an additional response field).
- Interim UI fallback until that ships: a metadata-only source card built from the label + chunks captured from `node` SSE events, with an explicit "full passage unavailable" notice. The UI never invents passage text.
- Numbering caveat: citation numbers are the LLM's `[n]` markers; the drawer maps them to the citation list by index and falls back to the sorted source list when mapping is ambiguous. This mapping fidelity is a known P2 limitation, noted rather than hidden.

## 6. Status rendering

`AskResponse.status` → UI:

| Status | UI |
|---|---|
| `completed` | Answer + citations; if `verification.passed=false`, render the warning banner with `caveat` and any failed claims — never silently drop it (AGENTS.md §4.6) |
| `pending_review` | Draft + disclaimer + link to `/reviews` |
| `abstained` | "No answer" card with the backend `reason`/`caveat`; no citations are shown (sources are empty by design) |
| `degraded` | Degraded banner with `reason`; re-ask affordance |

Health: a small badge polls `GET /ready` (unversioned, no auth) and shows Postgres/Redis/LLM-provider readiness; `/metrics` is intentionally not surfaced in the UI (ops concern, network-restricted).

## 7. Types (mirror of `src/api/schemas.py`)

```ts
type AskStatus = "completed" | "pending_review" | "abstained" | "degraded";

interface Verification {
  passed: boolean;
  failed_claims: { claim: string; reason?: string }[];
  verified_claims: string[];
  reasons: string[];
}

interface Citation {
  index: number;
  ticker: string; cik: string; form_type: string;
  fiscal_period: string; fiscal_year: number;
  section: string; accession: string; filed_at: string;
  chunk_index: number; chunk_type: "text" | "table";
  unit_scale?: string | null;
  text: string;   // populated once the §5 backend delta ships
}

interface AskResponse {
  thread_id: string;
  status: AskStatus;
  answer: string;
  sources: string[];
  citations?: Citation[];          // additive; optional until backend ships it
  provider: string | null;
  tier: string | null;
  verification: Verification;
  reason: string | null;
  caveat: string | null;
}

interface PendingReview {
  thread_id: string;
  query: string;
  answer: string;       // draft with disclaimer
  sources: string[];
  created_at?: string;
}

type SseEvent =
  | { event: "start"; data: { thread_id: string } }
  | { event: "node"; data: { node: string; update: unknown } }
  | { event: "token"; data: { node: string; token: string } }
  | { event: "pending_review"; data: AskResponse }
  | { event: "error"; data: { status: "degraded"; reason: string } }
  | { event: "done"; data: AskResponse };
```

## 8. Security checklist (applies to all components)

- API key is server-side only (§2); never in `NEXT_PUBLIC_*`, `localStorage`, or logs.
- LLM output rendered as plain text with parsed citation chips; no HTML injection path; no `dangerouslySetInnerHTML`.
- All query params validated client-side *and* re-validated by the backend (422 is surfaced, not swallowed).
- Composer input and reviewer notes are plain strings, length-capped (note ≤ 2000 chars).
- No markdown autolinking of answer text (prevents spoofed `http` links inside filings-derived text).
- Structured console logging only; no logging of answers flagged as recommendation-like beyond thread ID and status.

## 9. Testing

| Level | What |
|---|---|
| Unit | Citation parser (`[1]`, `[1][2]`, malformed markers), SSE event reducer (all 6 event types, out-of-order `done` without `pending_review`), status-banner mapping, request-param validation |
| Component | ChatMessage chips open drawer; ReviewCard approve/reject calls the right endpoint with `{approved, note}`; 503 keeps the card pending |
| Integration (mock backend) | SSE fixtures replay a recorded stream (completed, abstained, pending_review, degraded, timeout paths) |
| E2E smoke | Local stack: ask → streamed tokens → citations clickable → pending draft appears on `/reviews` → approve → final answer rendered |

## 10. Non-goals (P2)

Multi-user auth beyond the single proxied key, multi-tenant isolation, message persistence
across devices, observability dashboards (Phase 2), mobile-native layouts beyond responsive
CSS, and any change to retrieval/verification/HITL pipeline behavior.

## 11. Acceptance criteria (maps to PRD P2)

1. A question asked in the chat UI streams tokens live over SSE and finishes with the same final `AskResponse` the CLI/curl path produces.
2. Every `completed` answer renders inline citation chips; clicking one opens the source panel with filing metadata (passage text once the §5 backend delta ships).
3. Recommendation-like queries pause in chat with the disclaimer and a link to `/reviews`; the reviewer page lists the draft, approve/reject resumes the graph, and the resumed answer is rendered.
4. Abstentions, degraded results, 429s, 5xx audit failures, and stream timeouts each have a distinct, non-silent UI state.
5. The API key never appears in the browser bundle, network tab, or storage.
