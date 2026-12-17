/**
 * Inline `[n]` citation parser.
 *
 * LLM output is rendered as plain text with parsed superscript chips — never
 * passed to dangerouslySetInnerHTML, and no markdown autolinking.
 */

export type Segment =
  | { kind: "text"; value: string }
  | { kind: "citation"; index: number; raw: string };

const CITATION = /\[(\d{1,2})\]/g;

/**
 * Split answer text into text segments and citation markers.
 * `[1]` and `[1][2]` become chips; malformed markers like `[abc]`, `[1x]` or
 * `[]` stay as plain text.
 */
export function parseCitations(text: string): Segment[] {
  const segments: Segment[] = [];
  let last = 0;
  for (const match of text.matchAll(CITATION)) {
    const start = match.index ?? 0;
    if (start > last) segments.push({ kind: "text", value: text.slice(last, start) });
    segments.push({ kind: "citation", index: Number(match[1]), raw: match[0] });
    last = start + match[0].length;
  }
  if (last < text.length) segments.push({ kind: "text", value: text.slice(last) });
  return segments;
}

/** All citation indexes present in a text, in first-appearance order. */
export function citationIndexes(text: string): number[] {
  const seen: number[] = [];
  for (const match of text.matchAll(CITATION)) {
    const index = Number(match[1]);
    if (!seen.includes(index)) seen.push(index);
  }
  return seen;
}
