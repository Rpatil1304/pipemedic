"""PostgreSQL connection helper using psycopg (v3)."""

from contextlib import contextmanager
from typing import Iterator

import psycopg
from psycopg.rows import dict_row

from src.config import get_settings


@contextmanager
def get_connection(autocommit: bool = False) -> Iterator[psycopg.Connection]:
    """Yield an open PostgreSQL connection configured with dict_row."""
    settings = get_settings()
    conn = psycopg.connect(
        settings.database_url,
        autocommit=autocommit,
        row_factory=dict_row,
    )
    try:
        yield conn
    finally:
        conn.close()


def check_db_connection() -> dict[str, str]:
    """Run a lightweight query to verify PostgreSQL connectivity."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    version() AS postgres_version,
                    current_database() AS current_database,
                    current_user AS current_user
                """
            )
            row = cur.fetchone()
    return {
        "status": "connected",
        "postgres_version": str(row["postgres_version"]),
        "database": str(row["current_database"]),
        "user": str(row["current_user"]),
    }


if __name__ == "__main__":
    try:
        info = check_db_connection()
        print("PostgreSQL connection successful:")
        for key, value in info.items():
            print(f"  {key}: {value}")
    except Exception as exc:
        print(f"PostgreSQL connection failed: {exc}")
        raise SystemExit(1)
