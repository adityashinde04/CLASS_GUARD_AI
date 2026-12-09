"""SQLite storage for monitoring sessions and face observations.

Only numbers, timestamps and states are stored. No frames, face crops or
biometric templates are written to disk, and track IDs are temporary counters.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterator, List, Optional

from config import ALERT, DATABASE_PATH, DROWSY, UNCERTAIN
from src.detections import PHONE_SOURCE


SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    camera_source TEXT,
    model_status TEXT,
    mirage_status TEXT,
    frames_processed INTEGER DEFAULT 0,
    fps REAL DEFAULT 0,
    total_observations INTEGER DEFAULT 0,
    alert_observations INTEGER DEFAULT 0,
    drowsy_observations INTEGER DEFAULT 0,
    uncertain_observations INTEGER DEFAULT 0,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS observations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    observed_at TEXT NOT NULL,
    track_id INTEGER NOT NULL,
    state TEXT NOT NULL,
    ear_left REAL,
    ear_right REAL,
    ear REAL,
    closure_seconds REAL,
    drowsiness_score REAL,
    faces_visible INTEGER,
    mirage_scene TEXT
);

CREATE INDEX IF NOT EXISTS idx_observations_session
    ON observations(session_id);
CREATE INDEX IF NOT EXISTS idx_observations_time
    ON observations(observed_at);

CREATE TABLE IF NOT EXISTS detected_objects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    observed_at TEXT NOT NULL,
    source TEXT NOT NULL,
    label TEXT NOT NULL,
    score REAL,
    x1 REAL,
    y1 REAL,
    x2 REAL,
    y2 REAL
);

CREATE INDEX IF NOT EXISTS idx_objects_session
    ON detected_objects(session_id);
CREATE INDEX IF NOT EXISTS idx_objects_source
    ON detected_objects(source);
"""


class ClassroomDatabase:
    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path or DATABASE_PATH)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(str(self.path), timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")

        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize(self) -> None:
        with self.connect() as connection:
            connection.executescript(SCHEMA)

    # -------------------------------------------------------------- sessions

    def start_session(
        self,
        camera_source: str = "Webcam",
        model_status: str = "",
        mirage_status: str = "",
    ) -> int:
        with self.connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO sessions (
                    started_at, camera_source, model_status, mirage_status
                ) VALUES (?, ?, ?, ?)
                """,
                (
                    datetime.now().isoformat(timespec="seconds"),
                    camera_source,
                    model_status,
                    mirage_status,
                ),
            )
            return int(cursor.lastrowid)

    def finish_session(
        self,
        session_id: int,
        frames_processed: int = 0,
        fps: float = 0.0,
        mirage_status: str = "",
        notes: str = "",
    ) -> None:
        totals = self.state_totals(session_id)

        with self.connect() as connection:
            connection.execute(
                """
                UPDATE sessions SET
                    ended_at = ?,
                    frames_processed = ?,
                    fps = ?,
                    mirage_status = COALESCE(NULLIF(?, ''), mirage_status),
                    total_observations = ?,
                    alert_observations = ?,
                    drowsy_observations = ?,
                    uncertain_observations = ?,
                    notes = ?
                WHERE id = ?
                """,
                (
                    datetime.now().isoformat(timespec="seconds"),
                    int(frames_processed),
                    float(fps),
                    mirage_status,
                    totals["total"],
                    totals[ALERT],
                    totals[DROWSY],
                    totals[UNCERTAIN],
                    notes,
                    int(session_id),
                ),
            )

    def get_session(self, session_id: int) -> Optional[dict]:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM sessions WHERE id = ?", (int(session_id),)
            ).fetchone()

        return dict(row) if row else None

    def get_sessions(self, limit: Optional[int] = 100) -> List[dict]:
        query = "SELECT * FROM sessions ORDER BY id DESC"
        params: tuple = ()

        if limit is not None:
            query += " LIMIT ?"
            params = (int(limit),)

        with self.connect() as connection:
            rows = connection.execute(query, params).fetchall()

        return [dict(row) for row in rows]

    # ---------------------------------------------------------- observations

    def log_observation(
        self,
        session_id: int,
        track_id: int,
        state: str,
        ear_left: Optional[float] = None,
        ear_right: Optional[float] = None,
        ear: Optional[float] = None,
        closure_seconds: float = 0.0,
        drowsiness_score: float = 0.0,
        faces_visible: int = 0,
        mirage_scene: str = "",
        observed_at: Optional[str] = None,
    ) -> int:
        with self.connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO observations (
                    session_id, observed_at, track_id, state,
                    ear_left, ear_right, ear, closure_seconds,
                    drowsiness_score, faces_visible, mirage_scene
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(session_id),
                    observed_at or datetime.now().isoformat(timespec="seconds"),
                    int(track_id),
                    state,
                    _optional_float(ear_left),
                    _optional_float(ear_right),
                    _optional_float(ear),
                    float(closure_seconds or 0.0),
                    float(drowsiness_score or 0.0),
                    int(faces_visible),
                    mirage_scene,
                ),
            )

            return int(cursor.lastrowid)

    def get_observations(
        self,
        session_id: Optional[int] = None,
        limit: Optional[int] = None,
    ) -> List[dict]:
        query = "SELECT * FROM observations"
        params: List[object] = []

        if session_id is not None:
            query += " WHERE session_id = ?"
            params.append(int(session_id))

        query += " ORDER BY id DESC"

        if limit is not None:
            query += " LIMIT ?"
            params.append(int(limit))

        with self.connect() as connection:
            rows = connection.execute(query, tuple(params)).fetchall()

        return [dict(row) for row in rows]

    def state_totals(self, session_id: Optional[int] = None) -> Dict[str, int]:
        query = "SELECT state, COUNT(*) AS count FROM observations"
        params: tuple = ()

        if session_id is not None:
            query += " WHERE session_id = ?"
            params = (int(session_id),)

        query += " GROUP BY state"

        totals = {ALERT: 0, DROWSY: 0, UNCERTAIN: 0}

        with self.connect() as connection:
            for row in connection.execute(query, params).fetchall():
                totals[row["state"]] = int(row["count"])

        totals["total"] = sum(
            totals.get(state, 0) for state in (ALERT, DROWSY, UNCERTAIN)
        )

        return totals

    # ------------------------------------------------------------- objects

    def log_objects(
        self,
        session_id: int,
        objects,
        observed_at: Optional[str] = None,
    ) -> int:
        """Store detected boxes (phones and Mirage objects). Returns rows written."""

        objects = list(objects or [])

        if not objects:
            return 0

        stamp = observed_at or datetime.now().isoformat(timespec="seconds")
        rows = []

        for item in objects:
            if isinstance(item, dict):
                rows.append(
                    (
                        int(session_id),
                        stamp,
                        str(item.get("source") or ""),
                        str(item.get("label") or ""),
                        None if item.get("score") is None else float(item["score"]),
                        None if item.get("x1") is None else float(item["x1"]),
                        None if item.get("y1") is None else float(item["y1"]),
                        None if item.get("x2") is None else float(item["x2"]),
                        None if item.get("y2") is None else float(item["y2"]),
                    )
                )
                continue

            row = item.as_row()
            rows.append(
                (
                    int(session_id),
                    stamp,
                    row["source"],
                    row["label"],
                    float(row["score"]),
                    float(row["x1"]),
                    float(row["y1"]),
                    float(row["x2"]),
                    float(row["y2"]),
                )
            )

        with self.connect() as connection:
            connection.executemany(
                """
                INSERT INTO detected_objects (
                    session_id, observed_at, source, label, score,
                    x1, y1, x2, y2
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

        return len(rows)

    def get_objects(
        self,
        session_id: Optional[int] = None,
        source: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[dict]:
        query = "SELECT * FROM detected_objects"
        clauses: List[str] = []
        params: List[object] = []

        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(int(session_id))

        if source is not None:
            clauses.append("source = ?")
            params.append(source)

        if clauses:
            query += " WHERE " + " AND ".join(clauses)

        query += " ORDER BY id DESC"

        if limit is not None:
            query += " LIMIT ?"
            params.append(int(limit))

        with self.connect() as connection:
            rows = connection.execute(query, tuple(params)).fetchall()

        return [dict(row) for row in rows]

    def object_totals(self, session_id: Optional[int] = None) -> Dict[str, int]:
        query = "SELECT label, COUNT(*) AS count FROM detected_objects"
        params: tuple = ()

        if session_id is not None:
            query += " WHERE session_id = ?"
            params = (int(session_id),)

        query += " GROUP BY label"

        totals: Dict[str, int] = {}

        with self.connect() as connection:
            for row in connection.execute(query, params).fetchall():
                totals[str(row["label"])] = int(row["count"])

        return totals

    def phone_events(
        self, session_id: Optional[int] = None, limit: Optional[int] = None
    ) -> List[dict]:
        return self.get_objects(session_id=session_id, source=PHONE_SOURCE, limit=limit)

    def clear_all(self) -> None:
        with self.connect() as connection:
            connection.execute("DELETE FROM detected_objects")
            connection.execute("DELETE FROM observations")
            connection.execute("DELETE FROM sessions")


def _optional_float(value: Optional[float]) -> Optional[float]:
    return None if value is None else float(value)
