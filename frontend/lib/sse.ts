import type { AskResponse, SseEvent } from "./types";

export type StreamPhase =
  | "connecting"
  | "streaming"
  | "pending_review"
  | "done"
  | "degraded";

/**
 * Pure reducer over SSE events. A separate pure state makes
 * every event type unit-testable and keeps fetch plumbing side-effect only.
 */
export interface StreamState {
  phase: StreamPhase;
  threadId: string | null;
  /** Buffered streaming answer text. */
  text: string;
  /** Last node seen; drives the progress rail highlight. */
  node: string | null;
  /** Nodes visited in pipeline order. */
  visited: string[];
  /** Metadata captured opportunistically from `node` updates (fallback). */
  chunks: Record<string, unknown>[];
  /** Full AskResponse from `pending_review` (draft + disclaimer). */
  pending: AskResponse | null;
  /** Degraded reason from the `error` event. */
  error: string | null;
  /** Final server-authoritative AskResponse from `done`. */
  final: AskResponse | null;
}

export const initialStreamState: StreamState = {
  phase: "connecting",
  threadId: null,
  text: "",
  node: null,
  visited: [],
  chunks: [],
  pending: null,
  error: null,
  final: null,
};

function captureChunks(update: unknown): Record<string, unknown>[] {
  if (update && typeof update === "object" && Array.isArray((update as { chunks?: unknown }).chunks)) {
    return (update as { chunks: Record<string, unknown>[] }).chunks.filter(
      (c): c is Record<string, unknown> => !!c && typeof c === "object",
    );
  }
  return [];
}

export function reduceStreamEvent(state: StreamState, event: SseEvent): StreamState {
  switch (event.event) {
    case "start":
      return { ...state, phase: "streaming", threadId: event.data.thread_id };
    case "node": {
      const chunks = captureChunks(event.data.update);
      return {
        ...state,
        node: event.data.node,
        visited: state.visited.includes(event.data.node)
          ? state.visited
          : [...state.visited, event.data.node],
        chunks: chunks.length ? [...state.chunks, ...chunks] : state.chunks,
      };
    }
    case "token":
      return { ...state, phase: "streaming", text: state.text + event.data.token };
    case "pending_review":
      // Draft + disclaimer replace the partial answer (server authoritative).
      return {
        ...state,
        phase: "pending_review",
        pending: event.data,
        text: event.data.answer ?? "",
        threadId: event.data.thread_id,
      };
    case "error":
      return { ...state, phase: "degraded", error: event.data.reason };
    case "done":
      // Server output is authoritative: replace buffered text with the final answer.
      return {
        ...state,
        phase: "done",
        final: event.data,
        pending: event.data.status === "pending_review" ? event.data : state.pending,
        text: event.data.answer ?? "",
        threadId: event.data.thread_id,
        error: event.data.status === "degraded" ? (event.data.reason ?? state.error) : state.error,
      };
    default: {
      const exhaustive: never = event;
      void exhaustive;
      return state;
    }
  }
}

/** Only the six events `src/api/routes.py` emits are recognized. */
const KNOWN_EVENTS = new Set(["start", "node", "token", "pending_review", "error", "done"]);

/**
 * Parse one SSE frame (`event:` + `data:` lines) into a typed event.
 * Unknown event types are ignored (returns null) rather than guessed.
 */
export function parseSseFrame(frame: string): SseEvent | null {
  let eventName: string | null = null;
  let dataLines: string[] = [];
  for (const line of frame.split("\n")) {
    if (line.startsWith("event:")) {
      eventName = line.slice("event:".length).trim();
    } else if (line.startsWith("data:")) {
      dataLines.push(line.slice("data:".length).trimStart());
    }
  }
  if (!eventName || !KNOWN_EVENTS.has(eventName) || dataLines.length === 0) return null;
  try {
    const data = JSON.parse(dataLines.join("\n"));
    return { event: eventName, data } as SseEvent;
  } catch {
    return null;
  }
}
