"""Create the ``raw`` and ``curated`` schema tables.

Each function issues a single ``CREATE TABLE IF NOT EXISTS`` against a fresh
:class:`Database` connection, which commits on a clean exit. The schemas are
ensured first so the tables have somewhere to live. Run :func:`init_db` to
create them all in dependency order (e.g. ``chinese_chart_items`` references
``chinese_chart_issues``; ``curated.songs_artists_roles`` references
``curated.songs``, ``curated.artists`` and ``curated.roles``).
"""

from pop_can.db.database import Database


def create_raw_schema() -> None:
    """Ensure the ``raw`` schema exists before any table is created."""
    with Database() as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE SCHEMA IF NOT EXISTS raw")


def create_songs_table() -> None:
    """Create ``raw.songs`` (one row per scraped song article)."""
    with Database() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS raw.songs (
                    id                SERIAL PRIMARY KEY,
                    song_name         VARCHAR,
                    publish_time      TIMESTAMPTZ,
                    singer            VARCHAR[],
                    composer          VARCHAR[],
                    arranger          VARCHAR[],
                    lyricist          VARCHAR[],
                    producer          VARCHAR[],
                    description_text  TEXT,
                    lyric             TEXT,
                    image_url         VARCHAR,
                    youtube_id        VARCHAR,
                    article_id_903    INTEGER UNIQUE,
                    song_id_903       INTEGER UNIQUE,
                    ingested_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
                    batch_id          INTEGER
                )
                """
            )


def create_chinese_chart_issues_table() -> None:
    """Create ``raw.chinese_chart_issues`` (one row per chart issue / week)."""
    with Database() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS raw.chinese_chart_issues (
                    id                    SERIAL PRIMARY KEY,
                    article_id            INTEGER UNIQUE,
                    chart_week_id_903     INTEGER UNIQUE,
                    title                 TEXT NOT NULL,
                    publish_time          TIMESTAMPTZ,
                    last_update_datetime  TIMESTAMPTZ,
                    ingested_at           TIMESTAMPTZ NOT NULL DEFAULT now(),
                    batch_id              INTEGER
                )
                """
            )


def create_chinese_chart_items_table() -> None:
    """Create ``raw.chinese_chart_items`` (one row per song in an issue).

    References ``raw.chinese_chart_issues``, so create that first (see
    :func:`init_db`).
    """
    with Database() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS raw.chinese_chart_items (
                    id                SERIAL PRIMARY KEY,
                    issue_id          INTEGER NOT NULL REFERENCES raw.chinese_chart_issues(id),
                    rank              INTEGER NOT NULL,
                    last_week_rank    INTEGER,
                    song_id_903       INTEGER,
                    song_name         VARCHAR,
                    audio_url         TEXT,
                    ingested_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
                    batch_id          INTEGER
                )
                """
            )


def create_etl_runs_table() -> None:
    """Create ``etl_runs`` (one row per scrape run; source of ``batch_id``).

    Lives in the default ``public`` schema, not ``raw``. ``batch_id`` is the
    SERIAL the scraper stamps onto every row it ingests in a run.
    """
    with Database() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS etl_runs (
                    batch_id     SERIAL PRIMARY KEY,
                    stage        VARCHAR,  -- 'fetch', 'transform' or 'embed'
                    status       VARCHAR,
                    finished_at  TIMESTAMPTZ
                )
                """
            )


def create_vector_extension() -> None:
    """Enable pgvector, which supplies the ``vector`` column type.

    Needs an image that ships the extension: the compose file pins
    ``pgvector/pgvector:pg18-trixie``, since the stock ``postgres`` image does
    not carry it. Create this before any table declaring a ``VECTOR`` column.
    """
    with Database() as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")


def create_curated_schema() -> None:
    """Ensure the ``curated`` schema exists before any curated table is created."""
    with Database() as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE SCHEMA IF NOT EXISTS curated")


def create_curated_songs_table() -> None:
    """Create ``curated.songs`` (one cleaned row per song; artists normalised out)."""
    with Database() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS curated.songs (
                    id                SERIAL PRIMARY KEY,
                    song_name         VARCHAR,
                    publish_time      TIMESTAMPTZ,
                    description_text  TEXT,
                    lyric             TEXT,
                    image_url         VARCHAR,
                    youtube_id        VARCHAR,
                    article_id_903    INTEGER UNIQUE,
                    song_id_903       INTEGER UNIQUE,
                    ingested_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
                    batch_id          INTEGER
                )
                """
            )


def create_curated_artists_table() -> None:
    """Create ``curated.artists`` (one row per distinct artist name).

    ``name`` is unique so the song/artist arrays collapse onto shared rows.
    """
    with Database() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS curated.artists (
                    id    SERIAL PRIMARY KEY,
                    name  VARCHAR NOT NULL UNIQUE
                )
                """
            )


def create_curated_roles_table() -> None:
    """Create ``curated.roles`` (one row per credit role) and seed the known set.

    ``role_name`` is unique; the known roles are seeded so their ids are stable
    from the start, and the transform upserts any new role it meets.
    """
    with Database() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS curated.roles (
                    id         SERIAL PRIMARY KEY,
                    role_name  VARCHAR NOT NULL UNIQUE
                )
                """
            )
            cur.execute(
                """
                INSERT INTO curated.roles (role_name)
                VALUES ('singer'), ('composer'), ('arranger'), ('lyricist'),
                       ('producer'), ('featuring'), ('rap_lyricist')
                ON CONFLICT (role_name) DO NOTHING
                """
            )


def create_curated_songs_artists_roles_table() -> None:
    """Create ``curated.songs_artists_roles`` (song <-> artist bridge per role).

    Each row links a song to an artist in a given role (via ``role_id``) at
    position ``work_group_index`` within that role. References
    ``curated.songs``, ``curated.artists`` and ``curated.roles``, so create
    those first.
    """
    with Database() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS curated.songs_artists_roles (
                    id                SERIAL PRIMARY KEY,
                    song_id           INTEGER NOT NULL REFERENCES curated.songs(id),
                    artist_id         INTEGER NOT NULL REFERENCES curated.artists(id),
                    role_id           INTEGER NOT NULL REFERENCES curated.roles(id),
                    work_group_index  INTEGER,
                    UNIQUE (song_id, artist_id, role_id)
                )
                """
            )


def create_curated_chinese_chart_issues_table() -> None:
    """Create ``curated.chinese_chart_issues`` (one row per chart issue / week).

    ``year`` and ``week`` are split out of the raw issue (from its title /
    publish date); the opaque ``chart_week_id_903`` is kept too for lineage.
    """
    with Database() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS curated.chinese_chart_issues (
                    id                    SERIAL PRIMARY KEY,
                    article_id            INTEGER UNIQUE,
                    chart_week_id_903     INTEGER UNIQUE,
                    year                  INTEGER,
                    week                  INTEGER,
                    title                 TEXT NOT NULL,
                    publish_time          TIMESTAMPTZ,
                    last_update_datetime  TIMESTAMPTZ,
                    ingested_at           TIMESTAMPTZ NOT NULL DEFAULT now(),
                    batch_id              INTEGER
                )
                """
            )


def create_curated_chinese_chart_items_table() -> None:
    """Create ``curated.chinese_chart_items`` (one row per song in an issue).

    References ``curated.chinese_chart_issues``, so create that first. Unlike
    the raw table there is no ``song_name`` — that lives on ``curated.songs``,
    reachable via ``song_id_903``.
    """
    with Database() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS curated.chinese_chart_items (
                    id                SERIAL PRIMARY KEY,
                    issue_id          INTEGER NOT NULL REFERENCES curated.chinese_chart_issues(id),
                    rank              INTEGER NOT NULL,
                    last_week_rank    INTEGER,
                    song_id_903       INTEGER,
                    audio_url         TEXT,
                    ingested_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
                    batch_id          INTEGER
                )
                """
            )


def create_song_embeddings_table() -> None:
    """Create ``curated.song_embeddings`` (one vector per song per model).

    Deliberately not a column on ``curated.songs``: the transform re-upserts
    every song row on each run, and an embedding is expensive to recompute, so
    it stays off that write path. Keying on ``(song_id, model_name)`` lets a
    replacement model be built and compared before cutting over.

    ``source_sha`` is the digest of the exact text that was embedded, so a
    re-run can skip songs whose lyric and description are unchanged.
    ``hubness`` is the song's mean similarity to its nearest songs, which the
    embed stage refreshes after it embeds; it is added to a table that already
    exists. References ``curated.songs``, so create that first (see
    :func:`init_db`).
    """
    with Database() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS curated.song_embeddings (
                    song_id     INTEGER NOT NULL REFERENCES curated.songs(id) ON DELETE CASCADE,
                    model_name  VARCHAR NOT NULL,
                    embedding   VECTOR(768) NOT NULL,
                    source_sha  BYTEA NOT NULL,
                    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
                    batch_id    INTEGER,
                    hubness     REAL,
                    PRIMARY KEY (song_id, model_name)
                )
                """
            )
            cur.execute(
                "ALTER TABLE curated.song_embeddings "
                "ADD COLUMN IF NOT EXISTS hubness REAL"
            )


def create_song_embeddings_3072_table() -> None:
    """Create ``curated.song_embeddings_3072``: vectors of 3072 numbers.

    ``curated.song_embeddings`` holds 768 numbers per vector, so a model whose own
    length is 3072 (Gemini Embedding 2) needs a column of its own. The columns,
    the key and the meaning of ``source_sha`` and ``hubness`` are the same.

    There is no index: pgvector cannot index a ``vector`` column of more than
    2,000 numbers, and an exact scan over a few thousand songs is fast. References
    ``curated.songs``, so create that first (see :func:`init_db`).
    """
    with Database() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS curated.song_embeddings_3072 (
                    song_id     INTEGER NOT NULL REFERENCES curated.songs(id) ON DELETE CASCADE,
                    model_name  VARCHAR NOT NULL,
                    embedding   VECTOR(3072) NOT NULL,
                    source_sha  BYTEA NOT NULL,
                    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
                    batch_id    INTEGER,
                    hubness     REAL,
                    PRIMARY KEY (song_id, model_name)
                )
                """
            )


def init_db() -> None:
    """Create the schemas and all tables in dependency order."""
    create_etl_runs_table()

    create_raw_schema()
    create_songs_table()
    create_chinese_chart_issues_table()
    create_chinese_chart_items_table()

    create_vector_extension()
    create_curated_schema()
    create_curated_songs_table()
    create_curated_artists_table()
    create_curated_roles_table()
    create_curated_songs_artists_roles_table()
    create_curated_chinese_chart_issues_table()
    create_curated_chinese_chart_items_table()
    create_song_embeddings_table()
    create_song_embeddings_3072_table()


if __name__ == "__main__":
    init_db()
