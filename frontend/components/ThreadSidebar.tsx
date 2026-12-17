"use client";

import styles from "@/styles/chat.module.css";

interface Props {
  threads: string[];
  activeThread: string | null;
  onSelect: (threadId: string | null) => void;
  overrideKey: string;
  onOverrideKeyChange: (value: string) => void;
}

/**
 * Session-local thread list. Threads are in-memory only; the backend
 * checkpointer remains the source of truth for history.
 */
export default function ThreadSidebar({
  threads,
  activeThread,
  onSelect,
  overrideKey,
  onOverrideKeyChange,
}: Props) {
  return (
    <aside className={styles.sidebar}>
      <button className={styles.newThread} onClick={() => onSelect(null)}>
        + New thread
      </button>
      <ul className={styles.threadList}>
        {threads.length === 0 && <li className={styles.noThreads}>No threads yet this session.</li>}
        {threads.map((thread) => (
          <li key={thread}>
            <button
              className={`${styles.threadButton} ${thread === activeThread ? styles.activeThread : ""}`}
              onClick={() => onSelect(thread)}
              title={`Re-attach thread ${thread}`}
            >
              {thread.slice(0, 8)}…
            </button>
          </li>
        ))}
      </ul>
      <details className={styles.devKey}>
        <summary>Dev: key override</summary>
        <input
          type="password"
          value={overrideKey}
          onChange={(e) => onOverrideKeyChange(e.target.value)}
          placeholder="in-memory only"
          aria-label="API key override (in-memory only)"
        />
        <p className={styles.devHint}>
          Held in React state only — never persisted or sent anywhere except this session&apos;s
          requests.
        </p>
      </details>
    </aside>
  );
}
