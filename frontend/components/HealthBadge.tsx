"use client";

import { useEffect, useState } from "react";
import { fetchReadiness } from "@/lib/api";
import type { ReadinessResponse } from "@/lib/types";
import styles from "@/styles/health.module.css";

const POLL_MS = 30_000;

/** Small readiness badge: Postgres / Redis / LLM provider. */
export default function HealthBadge() {
  const [ready, setReady] = useState<ReadinessResponse | null>(null);

  useEffect(() => {
    let cancelled = false;
    const poll = () => {
      fetchReadiness()
        .then((r) => {
          if (!cancelled) setReady(r);
        })
        .catch(() => {
          if (!cancelled) setReady({ status: "degraded", checks: {} });
        });
    };
    poll();
    const timer = setInterval(poll, POLL_MS);
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, []);

  const checks = ready?.checks ?? {};
  const label = (name: string) => {
    const check = checks[name];
    if (!check) return "unknown";
    return check.ok ? "ok" : "fail";
  };

  return (
    <div className={styles.badge} aria-label="backend readiness">
      {["postgres", "redis", "llm_provider"].map((name) => (
        <span key={name} className={styles.dot}>
          <span
            className={`${styles.pill} ${
              label(name) === "ok" ? styles.ok : label(name) === "fail" ? styles.fail : styles.unknown
            }`}
            aria-hidden
          />
          {name === "llm_provider" ? "llm" : name}
        </span>
      ))}
    </div>
  );
}
