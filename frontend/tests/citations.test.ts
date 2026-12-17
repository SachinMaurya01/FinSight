import { describe, expect, it } from "vitest";
import { citationIndexes, parseCitations } from "@/lib/citations";

describe("parseCitations", () => {
  it("parses a single marker", () => {
    const segments = parseCitations("Revenue rose 9% [1].");
    expect(segments).toEqual([
      { kind: "text", value: "Revenue rose 9% " },
      { kind: "citation", index: 1, raw: "[1]" },
      { kind: "text", value: "." },
    ]);
  });

  it("parses adjacent markers like [1][2]", () => {
    const segments = parseCitations("See [1][2] for detail.");
    expect(segments.filter((s) => s.kind === "citation")).toEqual([
      { kind: "citation", index: 1, raw: "[1]" },
      { kind: "citation", index: 2, raw: "[2]" },
    ]);
  });

  it("keeps malformed markers as plain text", () => {
    for (const malformed of ["[abc]", "[1x]", "[]", "[ 1]", "[123]", "[-1]"]) {
      const segments = parseCitations(`text ${malformed} more`);
      expect(segments.every((s) => s.kind === "text")).toBe(true);
    }
  });

  it("parses two-digit markers up to the k cap", () => {
    expect(parseCitations("[20]").filter((s) => s.kind === "citation")).toEqual([
      { kind: "citation", index: 20, raw: "[20]" },
    ]);
  });

  it("handles text with no markers", () => {
    expect(parseCitations("plain answer")).toEqual([{ kind: "text", value: "plain answer" }]);
  });

  it("handles empty text", () => {
    expect(parseCitations("")).toEqual([]);
  });

  it("parses a marker at the very start", () => {
    const segments = parseCitations("[2] begins the answer.");
    expect(segments[0]).toEqual({ kind: "citation", index: 2, raw: "[2]" });
  });
});

describe("citationIndexes", () => {
  it("returns first-appearance order without duplicates", () => {
    expect(citationIndexes("a [3] b [1] c [3] [12]")).toEqual([3, 1, 12]);
  });
});
