"""Filtering and export of saved results (JSON and CSV)."""

from __future__ import annotations

import csv
import io

from healthtrack.storage import SavedResult

MAX_QUERY_LENGTH = 100
CSV_COLUMNS = ("id", "created_at", "symptoms", "rank", "condition", "confidence", "episode")
# A spreadsheet treats a cell starting with one of these as a formula (OWASP: CSV injection).
FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def clean_query(raw: str | None) -> str:
    """Trim, lower-case and cap the filter text."""
    return " ".join((raw or "").split()).lower()[:MAX_QUERY_LENGTH]


def filter_results(results: list[SavedResult], query: str) -> list[SavedResult]:
    """Results whose symptoms or predicted conditions contain `query` (case-insensitive)."""
    query = clean_query(query)
    if not query:
        return results
    return [
        r for r in results
        if any(query in text.lower() for text in [*r.symptoms, *(p.condition for p in r.predictions), r.episode or ""])
    ]


def to_records(results: list[SavedResult]) -> list[dict]:
    """Plain dicts for the JSON export."""
    return [
        {
            "id": r.id,
            "created_at": r.created_at,
            "symptoms": r.symptoms,
            "episode": r.episode,
            "model_version": r.model_version,
            "predictions": [
                {"rank": rank, "condition": p.condition, "confidence": round(p.confidence, 4)}
                for rank, p in enumerate(r.predictions, start=1)
            ],
        }
        for r in results
    ]


def csv_safe(value: object) -> object:
    """Neutralise text a spreadsheet would run as a formula by prefixing a single quote."""
    if isinstance(value, str) and value.startswith(FORMULA_PREFIXES):
        return "'" + value
    return value


def to_csv(results: list[SavedResult]) -> str:
    """One row per (saved result, predicted condition), so the file opens cleanly in a spreadsheet."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(CSV_COLUMNS)
    for r in results:
        for rank, p in enumerate(r.predictions, start=1):
            row = (r.id, r.created_at, "; ".join(r.symptoms), rank, p.condition, f"{p.confidence:.4f}", r.episode or "")
            writer.writerow([csv_safe(cell) for cell in row])
    return buffer.getvalue()
