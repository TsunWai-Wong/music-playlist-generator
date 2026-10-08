"""Read-only inventory of the pop-can database: counts only, never lyric text.

Run from the repository root (``pop_can`` is imported as a package, so use ``-m``)::

    uv run python -m scripts.audit_database

The whole session is a read-only transaction and every statement is a
``SELECT`` returning aggregates or ``etl_runs`` bookkeeping columns, so the
command cannot change a row and cannot print song text.

Exit codes: 0 when every expected table exists, 1 when it connected but a table
is missing, 2 when it could not connect.
"""

import argparse
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

import psycopg
from psycopg import Cursor, sql
from psycopg.conninfo import make_conninfo
from psycopg.rows import DictRow, dict_row

from pop_can.db.database import Database
from pop_can.monitoring.logging import redact_text

EXIT_READY = 0
EXIT_NOT_READY = 1
EXIT_UNAVAILABLE = 2

DEFAULT_RUN_LIMIT = 5
DEFAULT_CONNECT_TIMEOUT = 5

EXPECTED_TABLES = (
    "etl_runs",
    "raw.songs",
    "raw.chinese_chart_issues",
    "raw.chinese_chart_items",
    "curated.songs",
    "curated.artists",
    "curated.roles",
    "curated.songs_artists_roles",
    "curated.chinese_chart_issues",
    "curated.chinese_chart_items",
    "curated.song_embeddings",
)
SONG_FIELDS = (
    "song_name",
    "publish_time",
    "description_text",
    "lyric",
    "article_id_903",
    "song_id_903",
)
TEXT_FIELDS = ("song_name", "description_text", "lyric")
SINGER_TABLES = ("curated.songs_artists_roles", "curated.roles")


@dataclass(frozen=True)
class FieldCounts:
    """Missing-value counts for one ``curated.songs`` column.

    Attributes:
        name: The column name.
        nulls: Rows where the column is NULL.
        blanks: Rows where a text column is empty or whitespace, or ``None``
            for a column that is not text.
    """

    name: str
    nulls: int
    blanks: int | None


@dataclass(frozen=True)
class SongStats:
    """Aggregate facts about ``curated.songs``.

    Attributes:
        total: Number of songs.
        embeddable: Songs with a non-blank description or lyric, the only
            ones the embedder can vectorise.
        fields: Missing-value counts per important column.
    """

    total: int
    embeddable: int
    fields: tuple[FieldCounts, ...]


@dataclass(frozen=True)
class ModelCoverage:
    """How many songs have a vector under one embedding model.

    Attributes:
        model_name: The embedding model's name.
        songs: Distinct songs with a vector from that model.
    """

    model_name: str
    songs: int


@dataclass(frozen=True)
class EtlRun:
    """One ``etl_runs`` row.

    Attributes:
        batch_id: The run's batch id.
        stage: ``fetch``, ``transform`` or ``embed``.
        status: ``running``, ``completed`` or ``failed``.
        finished_at: When the run was closed, or ``None`` if it never was.
    """

    batch_id: int
    stage: str | None
    status: str | None
    finished_at: datetime | None


@dataclass(frozen=True)
class Inventory:
    """Everything the audit learned. A section is ``None`` when skipped.

    Attributes:
        row_counts: Row count per table that exists.
        missing_tables: Expected tables that do not exist.
        songs: Facts about ``curated.songs``.
        singer_count: Distinct artists credited with the ``singer`` role.
        embedding_models: Vector coverage per embedding model.
        recent_runs: The latest ETL runs, newest first.
    """

    row_counts: dict[str, int]
    missing_tables: tuple[str, ...]
    songs: SongStats | None
    singer_count: int | None
    embedding_models: tuple[ModelCoverage, ...] | None
    recent_runs: tuple[EtlRun, ...] | None


def fetch_row(cur: Cursor[DictRow]) -> DictRow:
    """Return the single row of an aggregate query.

    Args:
        cur: A cursor that has just executed an aggregate ``SELECT``.

    Returns:
        The row.

    Raises:
        RuntimeError: If the query returned no row.
    """
    row = cur.fetchone()
    if row is None:
        raise RuntimeError("aggregate query returned no row")
    return row


def table_exists(cur: Cursor[DictRow], table: str) -> bool:
    """Report whether a table exists, without touching its rows.

    Args:
        cur: An open cursor.
        table: The table name, schema-qualified unless it is in ``public``.

    Returns:
        ``True`` if the table exists.
    """
    cur.execute("SELECT to_regclass(%s) IS NOT NULL AS present", (table,))
    return bool(fetch_row(cur)["present"])


def count_rows(cur: Cursor[DictRow], table: str) -> int:
    """Count the rows of a table.

    Args:
        cur: An open cursor.
        table: An existing table, schema-qualified unless it is in ``public``.

    Returns:
        The row count.
    """
    identifier = sql.Identifier(*table.split("."))
    cur.execute(sql.SQL("SELECT count(*) AS n FROM {}").format(identifier))
    return int(fetch_row(cur)["n"])


def fetch_song_stats(cur: Cursor[DictRow]) -> SongStats:
    """Count songs, embeddable songs and missing values per important column.

    Song text is only ever inside ``count(*) FILTER (WHERE ...)``, so no lyric
    or description can be returned.

    Args:
        cur: An open cursor.

    Returns:
        The aggregate facts about ``curated.songs``.
    """
    selections: list[sql.Composable] = [
        sql.SQL("count(*) AS total"),
        sql.SQL(
            "count(*) FILTER (WHERE btrim(coalesce(description_text, '')) <> '' "
            "OR btrim(coalesce(lyric, '')) <> '') AS embeddable"
        ),
    ]
    for name in SONG_FIELDS:
        column = sql.Identifier(name)
        selections.append(
            sql.SQL("count(*) FILTER (WHERE {} IS NULL) AS {}").format(
                column, sql.Identifier(f"{name}_nulls")
            )
        )
        if name in TEXT_FIELDS:
            selections.append(
                sql.SQL("count(*) FILTER (WHERE btrim({}) = '') AS {}").format(
                    column, sql.Identifier(f"{name}_blanks")
                )
            )
    cur.execute(
        sql.SQL("SELECT {} FROM curated.songs").format(sql.SQL(", ").join(selections))
    )
    row = fetch_row(cur)
    fields = tuple(
        FieldCounts(
            name=name,
            nulls=int(row[f"{name}_nulls"]),
            blanks=int(row[f"{name}_blanks"]) if name in TEXT_FIELDS else None,
        )
        for name in SONG_FIELDS
    )
    return SongStats(
        total=int(row["total"]), embeddable=int(row["embeddable"]), fields=fields
    )


def fetch_singer_count(cur: Cursor[DictRow]) -> int:
    """Count distinct artists credited with the ``singer`` role.

    Args:
        cur: An open cursor.

    Returns:
        The number of distinct singers.
    """
    cur.execute(
        "SELECT count(DISTINCT sar.artist_id) AS n "
        "FROM curated.songs_artists_roles sar "
        "JOIN curated.roles r ON r.id = sar.role_id "
        "WHERE r.role_name = 'singer'"
    )
    return int(fetch_row(cur)["n"])


def fetch_embedding_models(cur: Cursor[DictRow]) -> tuple[ModelCoverage, ...]:
    """Count the songs that have a vector, per embedding model.

    Args:
        cur: An open cursor.

    Returns:
        One entry per model, ordered by name.
    """
    cur.execute(
        "SELECT model_name, count(DISTINCT song_id) AS songs "
        "FROM curated.song_embeddings GROUP BY model_name ORDER BY model_name"
    )
    return tuple(
        ModelCoverage(model_name=row["model_name"], songs=int(row["songs"]))
        for row in cur.fetchall()
    )


def fetch_recent_runs(cur: Cursor[DictRow], limit: int) -> tuple[EtlRun, ...]:
    """Return the newest ETL runs.

    Args:
        cur: An open cursor.
        limit: The most runs to return.

    Returns:
        Runs ordered by ``batch_id``, newest first.
    """
    cur.execute(
        "SELECT batch_id, stage, status, finished_at "
        "FROM etl_runs ORDER BY batch_id DESC LIMIT %s",
        (limit,),
    )
    return tuple(
        EtlRun(
            batch_id=row["batch_id"],
            stage=row["stage"],
            status=row["status"],
            finished_at=row["finished_at"],
        )
        for row in cur.fetchall()
    )


def collect_inventory(cur: Cursor[DictRow], run_limit: int) -> Inventory:
    """Gather the whole inventory, skipping sections whose tables are missing.

    Args:
        cur: A cursor on a read-only session.
        run_limit: How many recent ETL runs to include.

    Returns:
        The inventory.
    """
    existing = {table for table in EXPECTED_TABLES if table_exists(cur, table)}
    return Inventory(
        row_counts={t: count_rows(cur, t) for t in EXPECTED_TABLES if t in existing},
        missing_tables=tuple(t for t in EXPECTED_TABLES if t not in existing),
        songs=fetch_song_stats(cur) if "curated.songs" in existing else None,
        singer_count=(
            fetch_singer_count(cur) if set(SINGER_TABLES) <= existing else None
        ),
        embedding_models=(
            fetch_embedding_models(cur)
            if "curated.song_embeddings" in existing
            else None
        ),
        recent_runs=(
            fetch_recent_runs(cur, run_limit) if "etl_runs" in existing else None
        ),
    )


def percent(part: int, whole: int) -> str:
    """Format ``part`` as a percentage of ``whole``.

    Args:
        part: The numerator.
        whole: The denominator.

    Returns:
        A string like ``12.5%``, or ``n/a`` when ``whole`` is zero.
    """
    return "n/a" if whole == 0 else f"{100 * part / whole:.1f}%"


def render_report(inventory: Inventory) -> str:
    """Format the inventory as a plain-text report.

    Args:
        inventory: The collected inventory.

    Returns:
        The report, without a trailing newline.
    """
    lines = ["Database inventory (read-only, counts only)", "", "Tables"]
    for table in EXPECTED_TABLES:
        count = inventory.row_counts.get(table)
        shown = "MISSING" if count is None else f"{count:,}"
        lines.append(f"  {table:<30}{shown:>10}")

    lines += ["", "curated.songs: missing values"]
    songs = inventory.songs
    if songs is None:
        lines.append("  skipped: curated.songs is missing")
    else:
        lines.append(
            f"  {songs.total:,} songs, {songs.embeddable:,} with text to embed"
        )
        lines.append(f"  {'field':<20}{'null':>8}{'blank':>8}")
        for field in songs.fields:
            blanks = "-" if field.blanks is None else f"{field.blanks:,}"
            lines.append(f"  {field.name:<20}{field.nulls:>8,}{blanks:>8}")

    lines += ["", "Singers"]
    if inventory.singer_count is None:
        lines.append("  skipped: needs " + " and ".join(SINGER_TABLES))
    else:
        lines.append(
            f"  {inventory.singer_count:,} distinct artists with role 'singer'"
        )

    lines += ["", "Embedding coverage"]
    if inventory.embedding_models is None:
        lines.append("  skipped: curated.song_embeddings is missing")
    elif not inventory.embedding_models:
        lines.append("  no embeddings stored")
    for model in inventory.embedding_models or ():
        share = f"{model.songs:,} songs"
        if songs is not None:
            share += (
                f" ({percent(model.songs, songs.total)} of all songs,"
                f" {percent(model.songs, songs.embeddable)} of those with text)"
            )
        lines.append(f"  {model.model_name}: {share}")
    lines.append("  Counts vectors present; it cannot tell whether one is out of date.")

    lines += ["", "Latest ETL runs"]
    if inventory.recent_runs is None:
        lines.append("  skipped: etl_runs is missing")
    elif not inventory.recent_runs:
        lines.append("  no runs recorded")
    for run in inventory.recent_runs or ():
        finished = (
            "not finished"
            if run.finished_at is None
            else f"finished {run.finished_at:%Y-%m-%d %H:%M:%S%z}"
        )
        lines.append(f"  #{run.batch_id} {run.stage} {run.status}, {finished}")
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the command line.

    Args:
        argv: Arguments without the program name; ``None`` reads ``sys.argv``.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description="Read-only inventory of the pop-can database (counts only)."
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=DEFAULT_RUN_LIMIT,
        help="how many recent ETL runs to list (default: %(default)s)",
    )
    parser.add_argument(
        "--connect-timeout",
        type=int,
        default=DEFAULT_CONNECT_TIMEOUT,
        help="seconds to wait for the database (default: %(default)s)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Print the database inventory.

    Args:
        argv: Arguments without the program name; ``None`` reads ``sys.argv``.

    Returns:
        The process exit code: 0 ready, 1 a table is missing, 2 unreachable.
    """
    args = parse_args(argv)
    conninfo = make_conninfo(
        os.environ.get("DATABASE_URL", ""), connect_timeout=args.connect_timeout
    )
    try:
        with Database(conninfo) as conn:
            conn.read_only = True
            with conn.cursor(row_factory=dict_row) as cur:
                inventory = collect_inventory(cur, args.runs)
    except psycopg.OperationalError as exc:
        first_line = (str(exc).strip().splitlines() or [type(exc).__name__])[0]
        reason = redact_text(first_line)
        print(f"error: cannot connect to the database: {reason}", file=sys.stderr)
        print(
            "hint: start it with `docker compose up -d db`, "
            "or check DATABASE_URL (or the PG* variables).",
            file=sys.stderr,
        )
        return EXIT_UNAVAILABLE
    print(render_report(inventory))
    return EXIT_NOT_READY if inventory.missing_tables else EXIT_READY


if __name__ == "__main__":
    sys.exit(main())
