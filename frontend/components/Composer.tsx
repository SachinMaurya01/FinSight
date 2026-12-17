"use client";

import { useState } from "react";
import { K_MAX, K_MIN, NOTE_MAX, QUERY_MAX } from "@/lib/validation";
import styles from "@/styles/chat.module.css";

interface Props {
  onSubmit: (input: { query: string; k: string; ticker: string; fiscalYear: string }) => void;
  disabled: boolean;
  cooldownSeconds: number;
  error: string | null;
  activeThread: string | null;
}

/**
 * Composer: 3–1000 char query, optional ticker/fiscal_year/k filters.
 * Enter submits; Shift+Enter is a newline. 429 cooldowns disable submit with
 * a visible countdown instead of auto-retrying.
 */
export default function ChatComposer({ onSubmit, disabled, cooldownSeconds, error, activeThread }: Props) {
  const [query, setQuery] = useState("");
  const [ticker, setTicker] = useState("");
  const [fiscalYear, setFiscalYear] = useState("");
  const [k, setK] = useState("5");

  const cooling = cooldownSeconds > 0;
  const canSubmit = !disabled && !cooling && query.trim().length >= 3;

  const submit = () => {
    if (!canSubmit) return;
    onSubmit({ query, k, ticker, fiscalYear });
    setQuery("");
  };

  const onKeyDown = (event: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      submit();
    }
  };

  return (
    <div className={styles.composer}>
      {error && (
        <div className={styles.composerError} role="alert">
          {error}
        </div>
      )}
      {cooling && (
        <div className={styles.cooldown} role="status">
          Rate limited — retrying blocked for {cooldownSeconds}s.
        </div>
      )}
      <textarea
        value={query}
        onChange={(e) => setQuery(e.target.value.slice(0, QUERY_MAX))}
        onKeyDown={onKeyDown}
        placeholder="e.g. What risk factors mention supply chain constraints for AAPL?"
        rows={3}
        maxLength={QUERY_MAX}
        aria-label="Question"
      />
      <div className={styles.filters}>
        <label className={styles.filter}>
          ticker
          <input
            value={ticker}
            onChange={(e) => setTicker(e.target.value.toUpperCase())}
            placeholder="AAPL"
            size={8}
          />
        </label>
        <label className={styles.filter}>
          fiscal_year
          <input
            value={fiscalYear}
            onChange={(e) => setFiscalYear(e.target.value.replace(/[^0-9]/g, ""))}
            placeholder="2023"
            size={6}
          />
        </label>
        <label className={styles.filter}>
          k
          <input
            value={k}
            onChange={(e) => setK(e.target.value.replace(/[^0-9]/g, ""))}
            placeholder="5"
            size={4}
            min={K_MIN}
            max={K_MAX}
          />
        </label>
        <span className={styles.threadTag}>{activeThread ? `thread: ${activeThread.slice(0, 8)}…` : "new thread"}</span>
        <button className={styles.askButton} onClick={submit} disabled={!canSubmit}>
          Ask
        </button>
      </div>
      <span className={styles.charCount}>
        {query.length}/{QUERY_MAX}
      </span>
      <span className={styles.noteHint}>Reviewer notes are capped at {NOTE_MAX} characters on /reviews.</span>
    </div>
  );
}
