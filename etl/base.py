from abc import ABC, abstractmethod

from db.database import Database


class ETLStage(ABC):
    """Base class for pipeline stages, providing the ``etl_runs`` batch lifecycle.

    A stage (fetch, transform, ...) opens a batch when it starts, stamps the
    generated ``batch_id`` on every row it writes, and closes the batch as
    ``completed`` or ``failed``. Subclasses set :attr:`stage` and implement
    :meth:`run`.
    """

    stage: str  # e.g. "fetch" / "transform"; recorded on the etl_runs row

    def __init__(self) -> None:
        self.db_connection = Database()

    @abstractmethod
    def run(self) -> int:
        """Execute the stage and return the number of records processed."""

    def _start_batch(self) -> int:
        """Open a new ``etl_runs`` row and return its generated ``batch_id``.

        The integer id is stamped on every row inserted during this run so a
        batch can be traced back to (and rolled forward from) its run record.
        """
        with self.db_connection as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO etl_runs (status, stage) VALUES ('running', %s) "
                    "RETURNING batch_id",
                    (self.stage,),
                )
                return cur.fetchone()["batch_id"]

    def _finish_batch(self, batch_id: int, status: str) -> None:
        """Mark an ``etl_runs`` batch finished with the given ``status``."""
        with self.db_connection as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE etl_runs SET status = %s, finished_at = now() "
                    "WHERE batch_id = %s",
                    (status, batch_id),
                )
