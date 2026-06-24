"""SQLite persistence layer.

A single file-backed database keeps the tutor's long-term memory durable across
sessions and process restarts — which is the whole point of Track 1 (MemoryAgent).
"""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path

DB_PATH = os.getenv(
    "TUTOR_DB", str(Path(__file__).resolve().parent.parent / "tutor.db")
)


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    conn = get_conn()
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS learners (
            id          TEXT PRIMARY KEY,
            created_at  REAL NOT NULL
        );

        CREATE TABLE IF NOT EXISTS memory_cards (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            learner_id   TEXT NOT NULL,
            kind         TEXT NOT NULL,   -- goal | preference | mastered | misconception | fact
            content      TEXT NOT NULL,
            embedding    TEXT NOT NULL,   -- JSON-encoded list[float]
            strength     REAL NOT NULL,   -- decays with time, boosted on recall
            created_at   REAL NOT NULL,
            last_used_at REAL NOT NULL,
            superseded   INTEGER NOT NULL DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS messages (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            learner_id  TEXT NOT NULL,
            role        TEXT NOT NULL,
            content     TEXT NOT NULL,
            created_at  REAL NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_cards_learner ON memory_cards(learner_id);
        CREATE INDEX IF NOT EXISTS idx_msgs_learner  ON messages(learner_id);
        """
    )
    conn.commit()
    conn.close()
