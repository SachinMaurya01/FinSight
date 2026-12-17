/**
 * Client-side validation mirroring the backend's FastAPI constraints
 * (src/api/routes.py). The backend re-validates and returns 422s; the UI
 * surfaces those rather than swallowing them.
 */

export const QUERY_MIN = 3;
export const QUERY_MAX = 1000;
export const TICKER_PATTERN = /^[A-Z.\-]{1,10}$/;
export const YEAR_MIN = 2000;
export const YEAR_MAX = 2100;
export const K_MIN = 1;
export const K_MAX = 20;
export const NOTE_MAX = 2000;

export interface AskParams {
  query: string;
  k: number;
  ticker?: string;
  fiscal_year?: number;
  thread_id?: string;
}

export function validateQuery(query: string): string | null {
  const trimmed = query.trim();
  if (trimmed.length < QUERY_MIN) return `Question must be at least ${QUERY_MIN} characters.`;
  if (query.length > QUERY_MAX) return `Question must be at most ${QUERY_MAX} characters.`;
  return null;
}

export function validateTicker(ticker: string): string | null {
  if (!ticker) return null;
  if (!TICKER_PATTERN.test(ticker)) return "Ticker must be 1-10 characters (A-Z, dot or dash).";
  return null;
}

function normalizedTicker(ticker: string): string {
  return ticker.trim().toUpperCase();
}

export function validateFiscalYear(year: string): string | null {
  if (!year) return null;
  const value = Number(year);
  if (!Number.isInteger(value) || value < YEAR_MIN || value > YEAR_MAX) {
    return `Fiscal year must be between ${YEAR_MIN} and ${YEAR_MAX}.`;
  }
  return null;
}

export function validateK(k: string): string | null {
  if (!k) return null;
  const value = Number(k);
  if (!Number.isInteger(value) || value < K_MIN || value > K_MAX) {
    return `Sources (k) must be between ${K_MIN} and ${K_MAX}.`;
  }
  return null;
}

export function validateNote(note: string): string | null {
  if (note.length > NOTE_MAX) return `Note must be at most ${NOTE_MAX} characters.`;
  return null;
}

export interface ValidationResult {
  ok: boolean;
  error?: string;
  params?: AskParams;
}

/** Validate the full composer input; returns backend-ready query params. */
export function validateAskInput(input: {
  query: string;
  k: string;
  ticker: string;
  fiscalYear: string;
  threadId?: string;
}): ValidationResult {
  const ticker = normalizedTicker(input.ticker);
  const error =
    validateQuery(input.query) ??
    validateK(input.k) ??
    validateTicker(ticker) ??
    validateFiscalYear(input.fiscalYear);
  if (error) return { ok: false, error };

  const params: AskParams = {
    query: input.query.trim(),
    k: input.k ? Number(input.k) : 5,
  };
  if (ticker) params.ticker = ticker;
  if (input.fiscalYear) params.fiscal_year = Number(input.fiscalYear);
  if (input.threadId) params.thread_id = input.threadId;
  return { ok: true, params };
}
