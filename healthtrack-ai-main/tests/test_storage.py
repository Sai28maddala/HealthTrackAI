import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from healthtrack.ml.model import Prediction
from healthtrack.privacy import owner_id, retention_days
from healthtrack.storage import ResultStore

PREDS = [Prediction("Influenza", 0.9), Prediction("Common Cold", 0.07)]
A, B = "owner-a", "owner-b"


class Clock:
    def __init__(self):
        self.now = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def store(tmp_path, clock):
    return ResultStore(tmp_path / "nested" / "test.db", clock)


def test_empty_store_lists_nothing(store):
    assert store.list(A) == []


def test_save_and_list_round_trip(store):
    new_id = store.save(A, ["fever", "cough"], PREDS)
    [saved] = store.list(A)
    assert saved.id == new_id
    assert saved.symptoms == ["fever", "cough"]
    assert saved.predictions == PREDS
    assert saved.created_at == "2026-12-01T12:00:00+00:00"


def test_list_is_newest_first(store):
    first = store.save(A, ["fever"], PREDS)
    second = store.save(A, ["cough"], PREDS)
    assert [r.id for r in store.list(A)] == [second, first]


def test_delete_removes_only_target(store):
    keep = store.save(A, ["fever"], PREDS)
    drop = store.save(A, ["cough"], PREDS)
    assert store.delete(A, drop) is True
    assert [r.id for r in store.list(A)] == [keep]


def test_delete_unknown_id_returns_false(store):
    assert store.delete(A, 999) is False


def test_sql_injection_text_is_stored_as_plain_data(store):
    evil = "x'); DROP TABLE saved_results;--"
    store.save(A, [evil], PREDS)
    assert store.list(A)[0].symptoms == [evil]
    with sqlite3.connect(store.db_path) as conn:  # table still exists
        assert conn.execute("SELECT COUNT(*) FROM saved_results").fetchone()[0] == 1


def test_owner_value_is_parameterised_too(store):
    store.save(A, ["fever"], PREDS)
    assert store.list("x' OR '1'='1") == []


# ---------- ownership ----------
def test_one_owner_cannot_read_or_delete_anothers_rows_even_by_id(store):
    mine = store.save(A, ["fever"], PREDS)
    assert store.list(B) == []
    assert store.get(B, mine) is None
    assert store.delete(B, mine) is False
    assert store.get(A, mine).symptoms == ["fever"]  # still there


def test_delete_all_removes_only_that_owners_rows(store):
    store.save(A, ["fever"], PREDS)
    store.save(A, ["cough"], PREDS)
    keep = store.save(B, ["headache"], PREDS)
    assert store.delete_all(A) == 2
    assert store.list(A) == []
    assert [r.id for r in store.list(B)] == [keep]
    assert store.delete_all(A) == 0


def test_get_returns_one_result_or_none(store):
    new_id = store.save(A, ["fever"], PREDS)
    assert store.get(A, new_id).symptoms == ["fever"]
    assert store.get(A, new_id + 1) is None


# ---------- expiry ----------
def test_purge_removes_rows_older_than_retention_for_everyone(store, clock):
    old_a = store.save(A, ["fever"], PREDS)
    old_b = store.save(B, ["cough"], PREDS)
    clock.now += timedelta(days=29)
    fresh = store.save(A, ["headache"], PREDS)
    clock.now += timedelta(days=2)  # first two are now 31 days old, the third is 2 days old
    assert store.purge_expired(30) == 2
    assert [r.id for r in store.list(A)] == [fresh]
    assert store.get(B, old_b) is None and store.get(A, old_a) is None


def test_purge_keeps_rows_exactly_at_the_boundary(store, clock):
    store.save(A, ["fever"], PREDS)
    clock.now += timedelta(days=30)
    assert store.purge_expired(30) == 0


# ---------- migration of a database created before owners existed ----------
def _old_database(path):
    with sqlite3.connect(path) as conn:
        conn.execute(
            "CREATE TABLE saved_results (id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, "
            "symptoms TEXT NOT NULL, predictions TEXT NOT NULL)"
        )
        conn.execute(
            "INSERT INTO saved_results (created_at, symptoms, predictions) VALUES (?, ?, ?)",
            ("2026-11-29T10:00:00+00:00", '["fever"]', '[{"condition": "Influenza", "confidence": 0.9}]'),
        )


def test_migration_adds_owner_column_without_losing_rows(tmp_path, clock):
    path = tmp_path / "old.db"
    _old_database(path)
    store = ResultStore(path, clock)
    with sqlite3.connect(path) as conn:
        assert "owner" in {row[1] for row in conn.execute("PRAGMA table_info(saved_results)")}
        assert conn.execute("SELECT COUNT(*) FROM saved_results").fetchone()[0] == 1
    assert store.list(A) == [] and store.list("") == []  # nobody can see the old shared rows


def test_migration_is_idempotent_and_old_rows_still_expire(tmp_path, clock):
    path = tmp_path / "old.db"
    _old_database(path)
    ResultStore(path, clock)
    store = ResultStore(path, clock)  # opening twice must not fail
    new_id = store.save(A, ["cough"], PREDS)
    clock.now += timedelta(days=40)
    assert store.purge_expired(30) == 2
    assert store.get(A, new_id) is None


# ---------- privacy helpers ----------
def test_owner_id_is_random_stable_per_session_and_not_user_derived():
    s1, s2 = {}, {}
    first = owner_id(s1)
    assert owner_id(s1) == first
    assert owner_id(s2) != first and len(first) >= 16


@pytest.mark.parametrize("raw, expected", [(30, 30), ("7", 7)])
def test_retention_days_accepts_whole_numbers(raw, expected):
    assert retention_days(raw) == expected


@pytest.mark.parametrize("raw", [0, -5, "abc", None, "1.5"])
def test_retention_days_rejects_bad_values(raw):
    with pytest.raises(ValueError):
        retention_days(raw)


# ---------- diary episodes ----------
def test_episode_round_trips_and_defaults_to_none(store):
    a = store.save(A, ["fever"], PREDS, "Flu week")
    b = store.save(A, ["cough"], PREDS)
    assert store.get(A, a).episode == "Flu week" and store.get(A, b).episode is None


def test_list_can_be_limited_to_one_episode_case_insensitively(store):
    store.save(A, ["fever"], PREDS, "Flu week")
    store.save(A, ["cough"], PREDS, "flu WEEK")
    store.save(A, ["headache"], PREDS, "Migraine")
    store.save(A, ["rash"], PREDS)
    assert len(store.list(A, "FLU week")) == 2
    assert len(store.list(A)) == 4  # no filter lists everything


def test_episodes_are_grouped_per_owner_and_most_recent_first(store, clock):
    store.save(A, ["fever"], PREDS, "Flu")
    clock.now += timedelta(days=1)
    store.save(A, ["cough"], PREDS, "flu")
    clock.now += timedelta(days=1)
    store.save(A, ["headache"], PREDS, "Migraine")
    store.save(B, ["rash"], PREDS, "Rash")
    summaries = store.episodes(A)
    assert [(e.name, e.entries) for e in summaries] == [("Migraine", 1), ("Flu", 2)]
    assert summaries[1].first < summaries[1].last
    assert [e.name for e in store.episodes(B)] == ["Rash"]


def test_one_owner_cannot_read_anothers_episode(store):
    store.save(A, ["fever"], PREDS, "Private")
    assert store.list(B, "Private") == [] and store.episodes(B) == []


def test_migration_adds_the_episode_column_to_a_database_that_only_has_owners(tmp_path, clock):
    path = tmp_path / "owners_only.db"
    with sqlite3.connect(path) as conn:
        conn.execute(
            "CREATE TABLE saved_results (id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, "
            "symptoms TEXT NOT NULL, predictions TEXT NOT NULL, owner TEXT)"
        )
        conn.execute("INSERT INTO saved_results (created_at, symptoms, predictions, owner) VALUES (?, ?, ?, ?)",
                     ("2026-12-01T10:00:00+00:00", '["fever"]', '[{"condition": "Influenza", "confidence": 0.9}]', A))
    store = ResultStore(path, clock)
    assert store.list(A)[0].episode is None  # the old row survives
    assert store.save(A, ["cough"], PREDS, "New") and [e.name for e in store.episodes(A)] == ["New"]


def test_expiry_and_delete_all_cover_episodes(store, clock):
    store.save(A, ["fever"], PREDS, "Flu")
    clock.now += timedelta(days=31)
    assert store.purge_expired(30) == 1 and store.episodes(A) == []
    store.save(A, ["fever"], PREDS, "Flu")
    assert store.delete_all(A) == 1 and store.episodes(A) == []
