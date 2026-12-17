"use client";

import type { Citation, ChunkMeta } from "@/lib/types";
import styles from "@/styles/chat.module.css";

export interface CitationSelection {
  messageId: number;
  index: number;
}

interface Props {
  selection: CitationSelection;
  message: { stream?: StreamLike } | null;
  onClose: () => void;
}

interface StreamLike {
  final?: { citations?: Citation[]; sources: string[] } | null;
  pending?: { citations?: Citation[]; sources: string[] } | null;
  chunks: ChunkMeta[];
}

/**
 * Side drawer behind a clicked `[n]` chip. Shows the cited passage plus
 * filing metadata when the backend delta shipped; otherwise a metadata-only
 * fallback card with an explicit "full passage unavailable" notice — the UI
 * never invents passage text.
 */
export default function CitationDrawer({ selection, message, onClose }: Props) {
  const { index } = selection;
  const stream = message?.stream;
  const citations = stream?.final?.citations ?? stream?.pending?.citations;
  const sources = stream?.final?.sources ?? stream?.pending?.sources ?? [];

  const citation = citations?.find((c) => c.index === index) ?? null;
  // Numbering caveat: fall back to the sorted source list when the
  // model's [n] marker does not map onto the citation list.
  const fallbackLabel =
    !citation && sources.length > 0 && index <= sources.length ? sources[index - 1] : null;
  const fallbackChunk =
    !citation && !fallbackLabel && stream && index <= stream.chunks.length
      ? stream.chunks[index - 1]
      : null;

  const meta = citation ?? fallbackChunk ?? null;
  const passage = citation?.text ?? null;

  return (
    <aside className={styles.drawer} aria-label={`Source ${index}`}>
      <div className={styles.drawerHeader}>
        <strong>Source [{index}]</strong>
        <button className={styles.drawerClose} onClick={onClose} aria-label="Close source panel">
          ✕
        </button>
      </div>

      {!citation && (
        <div className={`${styles.bannerBase} ${styles.pendingBanner}`}>
          Full passage unavailable — showing metadata only. Citation numbers are the model&apos;s
          [n] markers; mapping to sources can be ambiguous (known P2 limitation).
        </div>
      )}

      {meta ? (
        <dl className={styles.metaList}>
          <Meta label="Ticker" value={meta.ticker} />
          <Meta label="CIK" value={meta.cik} />
          <Meta label="Form" value={meta.form_type} />
          <Meta label="Fiscal period" value={meta.fiscal_period} />
          <Meta label="Fiscal year" value={meta.fiscal_year} />
          <Meta label="Section" value={meta.section} />
          <Meta label="Accession" value={meta.accession} />
          <Meta label="Filed" value={meta.filed_at} />
          <Meta label="Chunk" value={meta.chunk_index} />
          <Meta label="Chunk type" value={meta.chunk_type} />
          <Meta label="Unit scale" value={meta.unit_scale} />
        </dl>
      ) : (
        <p className={styles.drawerEmpty}>
          No source metadata found for marker [{index}] in this answer.
        </p>
      )}

      {passage ? (
        <blockquote className={styles.passage}>{passage}</blockquote>
      ) : (
        meta && (
          <div className={styles.noPassage}>Full passage unavailable (backend citation expansion pending).</div>
        )
      )}
    </aside>
  );
}

function str(value: unknown): string | null {
  return typeof value === "string" && value ? value : null;
}

function Meta({ label, value }: { label: string; value: unknown }) {
  if (value === null || value === undefined || value === "") return null;
  return (
    <div className={styles.metaRow}>
      <dt>{label}</dt>
      <dd>{String(value)}</dd>
    </div>
  );
}
