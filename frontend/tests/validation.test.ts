import { describe, expect, it } from "vitest";
import {
  validateAskInput,
  validateFiscalYear,
  validateK,
  validateNote,
  validateQuery,
  validateTicker,
} from "@/lib/validation";

describe("validateQuery", () => {
  it("rejects queries shorter than 3 chars", () => {
    expect(validateQuery("ab")).toMatch(/at least 3/);
    expect(validateQuery("abc")).toBeNull();
  });
  it("rejects queries over 1000 chars", () => {
    expect(validateQuery("x".repeat(1001))).toMatch(/at most 1000/);
    expect(validateQuery("x".repeat(1000))).toBeNull();
  });
});

describe("validateTicker", () => {
  it("accepts uppercase tickers with dot/dash", () => {
    expect(validateTicker("AAPL")).toBeNull();
    expect(validateTicker("BRK.B")).toBeNull();
    expect(validateTicker("BF-B")).toBeNull();
  });
  it("rejects lowercase, symbols, and overlong values", () => {
    expect(validateTicker("aapl")).toMatch(/1-10/);
    expect(validateTicker("AAPL$")).toMatch(/1-10/);
    expect(validateTicker("TOOLONGTICKER")).toMatch(/1-10/);
    expect(validateTicker("")).toBeNull(); // optional
  });
});

describe("validateFiscalYear", () => {
  it("accepts 2000-2100", () => {
    expect(validateFiscalYear("2023")).toBeNull();
    expect(validateFiscalYear("")).toBeNull();
  });
  it("rejects out-of-range and non-integers", () => {
    expect(validateFiscalYear("1999")).toMatch(/2000/);
    expect(validateFiscalYear("2101")).toMatch(/2100/);
    expect(validateFiscalYear("20.5")).toMatch(/2000/);
  });
});

describe("validateK", () => {
  it("accepts 1..20 and empty (defaults to 5)", () => {
    expect(validateK("1")).toBeNull();
    expect(validateK("20")).toBeNull();
    expect(validateK("")).toBeNull();
  });
  it("rejects 0, 21, and non-integers", () => {
    expect(validateK("0")).toMatch(/1 and 20/);
    expect(validateK("21")).toMatch(/1 and 20/);
    expect(validateK("1.5")).toMatch(/1 and 20/);
  });
});

describe("validateNote", () => {
  it("caps notes at 2000 chars", () => {
    expect(validateNote("x".repeat(2000))).toBeNull();
    expect(validateNote("x".repeat(2001))).toMatch(/2000/);
  });
});

describe("validateAskInput", () => {
  it("builds backend-ready params with defaults", () => {
    const result = validateAskInput({ query: "  What was net sales? ", k: "", ticker: "", fiscalYear: "" });
    expect(result.ok).toBe(true);
    expect(result.params).toEqual({ query: "What was net sales?", k: 5 });
  });

  it("includes optional filters and thread id", () => {
    const result = validateAskInput({
      query: "What was net sales?",
      k: "7",
      ticker: "aapl",
      fiscalYear: "2023",
      threadId: "thread-1",
    });
    expect(result.ok).toBe(true);
    expect(result.params).toEqual({
      query: "What was net sales?",
      k: 7,
      ticker: "AAPL",
      fiscal_year: 2023,
      thread_id: "thread-1",
    });
  });

  it("fails on the first invalid field", () => {
    const result = validateAskInput({ query: "no", k: "99", ticker: "!!", fiscalYear: "3000" });
    expect(result.ok).toBe(false);
    expect(result.error).toMatch(/at least 3/);
    expect(validateAskInput({ query: "valid query", k: "99", ticker: "!!", fiscalYear: "3000" }).error).toMatch(
      /1 and 20/,
    );
  });
});
