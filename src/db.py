"""Detection history storage for SQLite (default) and PostgreSQL."""

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Iterator, List, Optional

from src.config import CONFIG, DATABASE_PATH


SQLITE_SCHEMA = """
    CREATE TABLE IF NOT EXISTS detections (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT,
        source_type TEXT,
        source_name TEXT,
        total_detections INTEGER,
        avg_confidence REAL,
        output_path TEXT
    )
"""

POSTGRES_SCHEMA = """
    CREATE TABLE IF NOT EXISTS detections (
        id BIGSERIAL PRIMARY KEY,
        created_at TIMESTAMP,
        source_type TEXT,
        source_name TEXT,
        total_detections INTEGER,
        avg_confidence DOUBLE PRECISION,
        output_path TEXT
    )
"""

HISTORY_COLUMNS = """
    id,
    created_at,
    source_type,
    source_name,
    total_detections,
    avg_confidence,
    output_path
"""


class Database:

    def __init__(
        self,
        db_type: Optional[str] = None,
        db_url: Optional[str] = None,
        db_path: Optional[Path] = None,
    ):

        self.db_type = (
            db_type or CONFIG["database"].get("type", "sqlite")
        ).lower()

        self.db_url = (
            db_url
            if db_url is not None
            else CONFIG["database"].get("url", "")
        )

        self.db_path = Path(db_path or DATABASE_PATH or "detections.db")

        if self.db_type == "sqlite":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        elif self.db_type == "postgres":
            if not self.db_url:
                raise ValueError(
                    "PostgreSQL URL is missing. Set database.url in configs/app.yaml."
                )

            try:
                import psycopg2  # noqa: F401
            except ImportError as error:
                raise ImportError(
                    "Install psycopg2-binary to use PostgreSQL."
                ) from error

        else:
            raise ValueError("Database type must be 'sqlite' or 'postgres'.")

        self.initialize()

    @property
    def placeholder(self) -> str:
        return "?" if self.db_type == "sqlite" else "%s"

    @contextmanager
    def connect(self) -> Iterator[object]:
        """Open a connection, commit on success and always close it."""

        if self.db_type == "sqlite":
            connection = sqlite3.connect(str(self.db_path), timeout=30)
            connection.row_factory = sqlite3.Row
        else:
            import psycopg2
            from psycopg2.extras import RealDictCursor

            connection = psycopg2.connect(
                self.db_url,
                cursor_factory=RealDictCursor,
            )

        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize(self) -> None:

        schema = (
            SQLITE_SCHEMA
            if self.db_type == "sqlite"
            else POSTGRES_SCHEMA
        )

        with self.connect() as connection:
            cursor = connection.cursor()
            cursor.execute(schema)
            cursor.close()

    def add_detection(
        self,
        source_type: str,
        source_name: str,
        total_detections: int,
        avg_confidence: float,
        output_path: str = "",
    ) -> int:
        """Insert one detection session and return its id."""

        created_at = datetime.now()

        if self.db_type == "sqlite":
            created_at = created_at.isoformat(timespec="seconds")

        placeholders = ", ".join([self.placeholder] * 6)

        with self.connect() as connection:
            cursor = connection.cursor()

            cursor.execute(
                f"""
                INSERT INTO detections (
                    created_at,
                    source_type,
                    source_name,
                    total_detections,
                    avg_confidence,
                    output_path
                )
                VALUES ({placeholders})
                RETURNING id
                """
                if self.db_type == "postgres"
                else f"""
                INSERT INTO detections (
                    created_at,
                    source_type,
                    source_name,
                    total_detections,
                    avg_confidence,
                    output_path
                )
                VALUES ({placeholders})
                """,
                (
                    created_at,
                    source_type,
                    source_name,
                    int(total_detections),
                    float(avg_confidence),
                    str(output_path),
                ),
            )

            if self.db_type == "postgres":
                row = cursor.fetchone()
                row_id = row["id"] if row else 0
            else:
                row_id = cursor.lastrowid or 0

            cursor.close()

        return int(row_id)

    def get_history(
        self,
        limit: Optional[int] = None,
        source_type: Optional[str] = None,
    ) -> List[dict]:
        """Return detection sessions, newest first."""

        query = f"SELECT {HISTORY_COLUMNS} FROM detections"
        params: list = []

        if source_type:
            query += f" WHERE source_type = {self.placeholder}"
            params.append(source_type)

        query += " ORDER BY id DESC"

        if limit is not None:
            query += f" LIMIT {self.placeholder}"
            params.append(int(limit))

        with self.connect() as connection:
            cursor = connection.cursor()
            cursor.execute(query, tuple(params))
            rows = cursor.fetchall()
            cursor.close()

            return [dict(row) for row in rows]

    def clear_history(self) -> None:

        with self.connect() as connection:
            cursor = connection.cursor()
            cursor.execute("DELETE FROM detections")
            cursor.close()


@lru_cache(maxsize=1)
def get_database() -> Database:
    """Shared database instance used by the UI pages."""

    return Database()


def save_detection(
    source_type: str,
    source_name: str,
    total_detections: int,
    avg_confidence: float,
    output_path: str = "",
) -> int:
    """Save a detection session using the shared database."""

    return get_database().add_detection(
        source_type,
        source_name,
        total_detections,
        avg_confidence,
        output_path,
    )
