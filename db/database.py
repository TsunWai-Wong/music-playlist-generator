import os
from dotenv import load_dotenv
import psycopg
from psycopg import Connection
from psycopg.rows import dict_row

load_dotenv()


class Database:
    """Thin context-manager wrapper around a PostgreSQL connection.

    Used as a context manager to obtain a live connection whose cursors
    return rows as dictionaries::

        db = Database()
        with db as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT MAX(article_index) AS max_index FROM raw.songs")
                row = cur.fetchone()
        max_index = row["max_index"]

    On a clean exit the transaction is committed; if the ``with`` block raises,
    it is rolled back. Either way the connection is closed, so the same
    ``Database`` instance can be reused across multiple ``with`` blocks.

    Connection details are taken from ``DATABASE_URL`` when set, otherwise from
    the standard libpq environment variables (``PGHOST``, ``PGPORT``,
    ``PGDATABASE``, ``PGUSER``, ``PGPASSWORD``) and their defaults.
    """

    def __init__(self, conninfo: str | None = None) -> None:
        self._conninfo = (
            conninfo if conninfo is not None else os.environ.get("DATABASE_URL", "")
        )
        self._connection: Connection | None = None

    def connect(self) -> Connection:
        """Return an open connection, opening a new one if needed."""
        if self._connection is None or self._connection.closed:
            self._connection = psycopg.connect(self._conninfo, row_factory=dict_row)
        return self._connection

    def __enter__(self) -> Connection:
        return self.connect()

    def __exit__(self, exc_type, exc, tb) -> bool:
        if self._connection is None:
            return False
        try:
            if exc_type is None:
                self._connection.commit()
            else:
                self._connection.rollback()
        finally:
            self._connection.close()
            self._connection = None
        return False
