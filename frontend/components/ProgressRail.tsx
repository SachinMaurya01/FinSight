"use client";

import { NODE_ORDER } from "@/lib/types";
import styles from "@/styles/chat.module.css";

interface Props {
  visited: string[];
  current: string | null;
}

/**
 * Progress rail over the pipeline stages: classify → parse_query →
 * retrieve → compress → call_llm → verify_citations → human_review_gate →
 * finalize. Unknown node names are appended after the known order.
 */
export default function ProgressRail({ visited, current }: Props) {
  const stages = [...NODE_ORDER, ...visited.filter((n) => !(NODE_ORDER as readonly string[]).includes(n))];
  return (
    <ol className={styles.rail} aria-label="pipeline progress">
      {stages.map((stage) => {
        const done = visited.includes(stage) && stage !== current;
        const active = stage === current;
        return (
          <li
            key={stage}
            className={`${styles.railStage} ${done ? styles.railDone : ""} ${active ? styles.railActive : ""}`}
          >
            {stage}
          </li>
        );
      })}
    </ol>
  );
}
