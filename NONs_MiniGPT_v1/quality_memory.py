"""Persistent local feedback memory for NON'S MiniGPT.

Ratings are append-only events stored in SQLite, independent from model checkpoints.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path


class QualityMemory:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self):
        connection = sqlite3.connect(self.path, timeout=15)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self):
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at REAL NOT NULL,
                    prompt TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    rating INTEGER NOT NULL CHECK (rating IN (-1, 1)),
                    checkpoint TEXT NOT NULL DEFAULT '',
                    generation_settings TEXT NOT NULL DEFAULT '{}'
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_feedback_prompt ON feedback(prompt)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_feedback_created ON feedback(created_at)"
            )

    def add_feedback(self, prompt: str, answer: str, rating: int,
                     checkpoint: str = "", generation_settings: dict | None = None) -> int:
        prompt, answer = prompt.strip(), answer.strip()
        if not prompt or not answer:
            raise ValueError("Для оценки нужны непустые вопрос и ответ.")
        if rating not in {-1, 1}:
            raise ValueError("Оценка должна быть -1 (плохо) или 1 (хорошо).")
        settings_json = json.dumps(generation_settings or {}, ensure_ascii=False, sort_keys=True)
        with self._connect() as connection:
            cursor = connection.execute(
                """INSERT INTO feedback
                   (created_at, prompt, answer, rating, checkpoint, generation_settings)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (time.time(), prompt, answer, rating, checkpoint, settings_json),
            )
            return int(cursor.lastrowid)

    def count(self) -> int:
        with self._connect() as connection:
            row = connection.execute("SELECT COUNT(*) AS n FROM feedback").fetchone()
            return int(row["n"])

    def recent(self, limit: int = 100):
        with self._connect() as connection:
            rows = connection.execute(
                """SELECT id, created_at, prompt, answer, rating, checkpoint,
                          generation_settings
                   FROM feedback ORDER BY id DESC LIMIT ?""",
                (max(1, int(limit)),),
            ).fetchall()
        return [dict(row) for row in rows]
