"""SQLite persistence for saved results. All queries are parameterised.

Every row belongs to an anonymous `owner` (a random id kept in the user's signed
session cookie), and every read, delete and export is filtered by it, so one
browser can never see or remove another's rows, even by guessing ids.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from healthtrack.ml.model import Prediction

SCHEMA = """
CREATE TABLE IF NOT EXISTS saved_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    symptoms TEXT NOT NULL,      -- JSON list of strings
    predictions TEXT NOT NULL,   -- JSON list of {condition, confidence}
    owner TEXT,                  -- anonymous session id; NULL on rows saved before owners existed
    episode TEXT,                -- optional diary episode name chosen by the user
    model_version TEXT           -- which trained model produced the scores; NULL on older rows
)
"""


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class SavedResult:
    id: int
    created_at: str
    symptoms: list[str]
    predictions: list[Prediction]
    episode: str | None = None
    model_version: str | None = None


@dataclass(frozen=True)
class EpisodeSummary:
    name: str
    entries: int
    first: str
    last: str


class ResultStore:
    def __init__(self, db_path: str | Path, clock: Callable[[], datetime] = _utc_now):
        # A file path is required: ":memory:" would create a separate empty DB per connection.
        self.db_path = str(db_path)
        self._clock = clock
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn, conn:
            conn.execute(SCHEMA)
            self._migrate(conn)

    @staticmethod
    def _migrate(conn: sqlite3.Connection) -> None:
        """Add the owner column to a database created before owners existed.

        Existing rows keep their data but get owner NULL, which no session can match, so
        they are never shown to anyone and disappear when they pass the retention period.
        """
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(saved_results)")}
        if "owner" not in columns:
            conn.execute("ALTER TABLE saved_results ADD COLUMN owner TEXT")
        if "episode" not in columns:
            conn.execute("ALTER TABLE saved_results ADD COLUMN episode TEXT")
        if "model_version" not in columns:
            conn.execute("ALTER TABLE saved_results ADD COLUMN model_version TEXT")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_saved_results_owner ON saved_results (owner)")

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def save(
        self, owner: str, symptoms: list[str], predictions: list[Prediction], episode: str | None = None,
        model_version: str | None = None,
    ) -> int:
        payload = json.dumps([{"condition": p.condition, "confidence": p.confidence} for p in predictions])
        created = self._clock().isoformat(timespec="seconds")
        with closing(self._connect()) as conn, conn:
            cursor = conn.execute(
                "INSERT INTO saved_results (created_at, symptoms, predictions, owner, episode, model_version) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (created, json.dumps(symptoms), payload, owner, episode, model_version),
            )
            return int(cursor.lastrowid)

    def list(self, owner: str, episode: str | None = None) -> list[SavedResult]:
        """The owner's results, newest first; with `episode`, only that episode (case-insensitive)."""
        query, args = "SELECT * FROM saved_results WHERE owner = ?", [owner]
        if episode is not None:
            query += " AND LOWER(episode) = LOWER(?)"
            args.append(episode)
        with closing(self._connect()) as conn:
            rows = conn.execute(query + " ORDER BY id DESC", args).fetchall()
        return [self._to_result(row) for row in rows]

    def episodes(self, owner: str) -> list[EpisodeSummary]:
        """The owner's named episodes, most recently used first (names compared case-insensitively)."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT MIN(episode) AS name, COUNT(*) AS entries, MIN(created_at) AS first, MAX(created_at) AS last "
                "FROM saved_results WHERE owner = ? AND episode IS NOT NULL GROUP BY LOWER(episode) ORDER BY last DESC",
                (owner,),
            ).fetchall()
        return [EpisodeSummary(r["name"], r["entries"], r["first"], r["last"]) for r in rows]

    def get(self, owner: str, result_id: int) -> SavedResult | None:
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM saved_results WHERE id = ? AND owner = ?", (result_id, owner)
            ).fetchone()
        return self._to_result(row) if row else None

    def delete(self, owner: str, result_id: int) -> bool:
        with closing(self._connect()) as conn, conn:
            return conn.execute(
                "DELETE FROM saved_results WHERE id = ? AND owner = ?", (result_id, owner)
            ).rowcount > 0

    def delete_all(self, owner: str) -> int:
        """Remove every row of one owner; returns how many were deleted."""
        with closing(self._connect()) as conn, conn:
            return conn.execute("DELETE FROM saved_results WHERE owner = ?", (owner,)).rowcount

    def purge_expired(self, retention_days: int) -> int:
        """Delete rows (of every owner, including pre-owner rows) older than `retention_days`."""
        cutoff = (self._clock() - timedelta(days=retention_days)).isoformat(timespec="seconds")
        with closing(self._connect()) as conn, conn:
            # created_at is always written in the same UTC ISO format, so text order is time order.
            return conn.execute("DELETE FROM saved_results WHERE created_at < ?", (cutoff,)).rowcount

    @staticmethod
    def _to_result(row: sqlite3.Row) -> SavedResult:
        return SavedResult(
            id=row["id"],
            created_at=row["created_at"],
            symptoms=json.loads(row["symptoms"]),
            predictions=[Prediction(p["condition"], p["confidence"]) for p in json.loads(row["predictions"])],
            episode=row["episode"],
            model_version=row["model_version"],
        )
