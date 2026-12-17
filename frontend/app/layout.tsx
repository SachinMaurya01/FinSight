import type { Metadata } from "next";
import Link from "next/link";
import "./globals.css";
import HealthBadge from "@/components/HealthBadge";
import styles from "@/styles/header.module.css";

export const metadata: Metadata = {
  title: "FinSight",
  description: "Grounded answers over SEC 10-K filings with HITL review.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <header className={styles.header}>
          <Link href="/" className={styles.brand}>
            FinSight
          </Link>
          <nav className={styles.nav}>
            <Link href="/">Chat</Link>
            <Link href="/reviews">Reviewer</Link>
          </nav>
          <HealthBadge />
        </header>
        <main className={styles.main}>{children}</main>
      </body>
    </html>
  );
}
