"use client";

import type { Banner } from "@/lib/status";
import styles from "@/styles/chat.module.css";

const KIND_CLASS: Record<Banner["kind"], string> = {
  verification: styles.verificationBanner,
  pending_review: styles.pendingBanner,
  abstained: styles.abstainedBanner,
  degraded: styles.degradedBanner,
  ok: styles.verificationBanner,
};

/**
 * Distinct, non-silent banners for every outcome: verification
 * warnings are rendered with their caveats, never dropped.
 */
export default function StatusBanner({ banner }: { banner: Banner }) {
  return (
    <div className={`${styles.bannerBase} ${KIND_CLASS[banner.kind]}`} role={banner.kind === "degraded" ? "alert" : "status"}>
      <strong>{banner.title}.</strong> {banner.detail}
    </div>
  );
}
