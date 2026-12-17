"""Tests for the additive citation expansion (FRONTEND.md §5 backend delta)."""

from __future__ import annotations

from typing import Any

from src.api.schemas import Citation
from src.graph.nodes import finalize_node


def _chunk(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    row: dict[str, Any] = {
        "content": "Net sales rose 9% to $394.3 billion.",
        "ticker": "AAPL",
        "cik": 320193,
        "filing_type": "10-K",
        "form_type": "10-K",
        "fiscal_period": "FY2023",
        "fiscal_year": 2023,
        "section": "Item 8",
        "accession": "0000320193-23-000106",
        "filed_at": "2023-11-03",
        "chunk_index": 7,
        "chunk_type": "text",
        "unit_scale": None,
    }
    row.update(overrides or {})
    return row


def test_finalize_builds_citations_from_retrieved_chunks() -> None:
    chunks = [_chunk(), _chunk({"chunk_type": "table", "unit_scale": "millions", "chunk_index": 3})]
    state: dict[str, Any] = {
        "query": "What was net sales?",
        "answer": "Net sales rose 9% [1]. Revenue per segment: [2]",
        "chunks": chunks,
        "verification": {"passed": True},
    }

    out = finalize_node(state)

    citations = out["citations"]
    assert len(citations) == 2
    first = citations[0]
    assert first["index"] == 1
    assert first["cik"] == "320193"  # coerced to str to match the schema
    assert first["text"] == chunks[0]["content"]
    assert first["accession"] == "0000320193-23-000106"
    second = citations[1]
    assert second["index"] == 2
    assert second["chunk_type"] == "table"
    assert second["unit_scale"] == "millions"
    assert out["sources"]


def test_finalize_citations_empty_without_chunks() -> None:
    state: dict[str, Any] = {"query": "q", "answer": "a"}
    out = finalize_node(state)
    assert out["citations"] == []


def test_citation_schema_accepts_finalize_shape() -> None:
    out = finalize_node({"answer": "x", "chunks": [_chunk()]})
    citation = Citation.model_validate(out["citations"][0])
    assert citation.index == 1
    assert citation.chunk_type == "text"
    assert citation.text and "Net sales" in citation.text
