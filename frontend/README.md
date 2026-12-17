# FinSight Frontend

P2 product surface per `docs/FRONTEND.md`: chat over the 10-K corpus, token-by-token
streaming, clickable citations, and the HITL reviewer page. A UI layer only — no
backend pipeline stage is added or removed (the sole backend delta is the additive
`AskResponse.citations` field).

## Run

```bash
cp .env.example .env      # placeholders; .env is git-ignored
npm install
npm run dev               # http://localhost:3000 (backend on :8000)
```

Environment (server-side only, never `NEXT_PUBLIC_*`):

- `FINSIGHT_BASE_URL` — FastAPI base URL.
- `FINSIGHT_API_KEY` — injected as `X-API-Key` by the Route Handler proxy; the
  browser never sees it.

## Verify

```bash
npm test          # vitest: citation parser, SSE reducer + fixtures, validation, banners, ReviewCard
npm run build     # typecheck + production build
```

## Layout

- `app/page.tsx` — chat (`/`): thread sidebar, answer pane, composer.
- `app/reviews/page.tsx` — reviewer (`/reviews`): 10s polling of pending drafts,
  approve/reject with optional note, 503/404 handling.
- `app/api/[...path]/route.ts` — proxy: forwards to `FINSIGHT_BASE_URL`, injects
  the key server-side, streams SSE byte-for-byte.
- `lib/` — types (mirror of `src/api/schemas.py`), SSE parser/reducer, citation
  parser, validation, status banners, API client.
- `components/` — ChatView, ThreadSidebar, Composer, ChatMessage, ProgressRail,
  StatusBanner, CitationDrawer, HealthBadge, ReviewsView, ReviewCard.
