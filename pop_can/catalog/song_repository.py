"""Read songs and artists from the curated catalog as typed objects.

The repository is the only place that knows the catalog's table layout. Callers
(the workflow today, a model-facing tool later) ask for a song by id and get a
``Song`` back, never a cursor or a SQL string, so nothing outside this module
needs database access::

    repository = SongRepository(Database())
    song = repository.get_song(4212)
    print(song.title, song.singers)

A song id that is not in the catalog raises ``SongNotFoundError`` rather than
returning an empty song, so a missing song cannot be mistaken for a real one.

An artist name typed by a person is turned into the artist's id with
``find_artist_id``. The match is exact, so a name that is not in the catalog
gives ``None`` rather than a guess.

``get_embedding`` reads the vector stored for a song under one embedding model.
A song that exists but has none gives ``None``, which is not an error: a song
with no lyric or description is never embedded.
"""

from datetime import datetime

from psycopg.rows import dict_row
from pydantic import BaseModel, ConfigDict

from pop_can.config import NonBlankStr
from pop_can.db.database import Database

GET_SONG_SQL = """
SELECT s.id AS song_id,
       s.song_name AS title,
       s.publish_time,
       s.description_text AS description,
       s.lyric,
       s.image_url,
       s.youtube_id,
       COALESCE(
           (SELECT jsonb_agg(
                       jsonb_build_object(
                           'role', r.role_name,
                           'artist_id', a.id,
                           'name', a.name
                       )
                       ORDER BY sar.role_id, sar.work_group_index, sar.id
                   )
            FROM curated.songs_artists_roles sar
            JOIN curated.artists a ON a.id = sar.artist_id
            JOIN curated.roles r ON r.id = sar.role_id
            WHERE sar.song_id = s.id),
           '[]'::jsonb
       ) AS credits
FROM curated.songs s
WHERE s.id = %(song_id)s
"""

FIND_ARTIST_ID_SQL = """
SELECT id FROM curated.artists WHERE name = %(name)s
"""

GET_EMBEDDING_SQL = """
SELECT e.embedding::real[] AS embedding
FROM curated.songs s
LEFT JOIN curated.song_embeddings e
       ON e.song_id = s.id AND e.model_name = %(model_name)s
WHERE s.id = %(song_id)s
"""


class SongNotFoundError(LookupError):
    """Raised when the catalog has no song with the requested id.

    Attributes:
        song_id: The id that was looked up.
    """

    def __init__(self, song_id: int) -> None:
        """Remember the missing id and describe it.

        Args:
            song_id: The id that was looked up.
        """
        super().__init__(f"No song with id {song_id}.")
        self.song_id = song_id


class CatalogModel(BaseModel):
    """Base for catalog data: immutable, and unknown fields are errors.

    Rows are mapped straight onto these models, so a column that is renamed or
    added in the query fails loudly instead of being silently dropped.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")


class Credit(CatalogModel):
    """One artist's part in a song.

    Attributes:
        role: What the artist did, for example ``"singer"`` or ``"lyricist"``.
            The set of roles is open: the ETL adds any role it meets.
        artist_id: The artist's id in the curated catalog.
        name: The artist's name.
    """

    role: NonBlankStr
    artist_id: int
    name: NonBlankStr


class Song(CatalogModel):
    """Everything the catalog holds about one song.

    The lyric and description are kept in full, so a ``Song`` is for code that
    needs them; text sent to a model or shown in a list should be shortened
    first.

    Attributes:
        song_id: The song's id in the curated catalog.
        title: The song's title.
        publish_time: When the song was published, if known.
        description: Editorial description of the song; ``None`` if the catalog
            has none.
        lyric: The full lyrics; ``None`` if the catalog has none.
        image_url: Cover image, if any.
        youtube_id: YouTube video id, if any.
        credits: Every artist credit, ordered by role and then by position
            within the role. An artist with two roles appears once per role.
    """

    song_id: int
    title: NonBlankStr
    publish_time: datetime | None = None
    description: str | None = None
    lyric: str | None = None
    image_url: str | None = None
    youtube_id: str | None = None
    credits: list[Credit]

    @property
    def singers(self) -> list[str]:
        """Names of the singers, in credit order and each listed once."""
        return [credit.name for credit in self.credits if credit.role == "singer"]


class SongRepository:
    """Looks songs and artists up in the curated catalog.

    Every query runs in a read-only transaction, so the repository cannot
    change the database.
    """

    def __init__(self, database: Database) -> None:
        """Store the database to read from.

        Args:
            database: Where the curated catalog lives. A connection is opened
                for each lookup, not when the repository is created.
        """
        self._database = database

    def get_song(self, song_id: int) -> Song:
        """Fetch one song with its credits.

        Args:
            song_id: The song's id in the curated catalog.

        Returns:
            The song.

        Raises:
            SongNotFoundError: If the catalog has no song with that id.
        """
        with self._database as conn:
            conn.read_only = True
            with conn.cursor() as cur:
                cur.execute(GET_SONG_SQL, {"song_id": song_id})
                row = cur.fetchone()
        if row is None:
            raise SongNotFoundError(song_id)
        return Song.model_validate(row)

    def find_artist_id(self, name: str) -> int | None:
        """Find the id of the artist with exactly this name.

        Only the whitespace around ``name`` is ignored. Case and the spacing
        inside the name must match the catalog, so ``"kolor"`` does not find
        ``"KOLOR"``. The catalog keeps artist names unique, so at most one
        artist can match.

        Args:
            name: The artist's name as a person typed it.

        Returns:
            The artist's id, or ``None`` if the name is blank or no artist has
            it. The caller decides what a miss means; nothing is guessed.
        """
        trimmed = name.strip()
        if not trimmed:
            return None
        with self._database as conn:
            conn.read_only = True
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute(FIND_ARTIST_ID_SQL, {"name": trimmed})
                row = cur.fetchone()
        return None if row is None else int(row["id"])

    def get_embedding(self, song_id: int, model_name: str) -> list[float] | None:
        """Fetch the vector stored for one song under one embedding model.

        Args:
            song_id: The song's id in the curated catalog.
            model_name: The embedding model the vector must come from. Vectors
                of different models are not comparable.

        Returns:
            The vector, or ``None`` if the song exists but has no vector for
            that model.

        Raises:
            SongNotFoundError: If the catalog has no song with that id.
        """
        with self._database as conn:
            conn.read_only = True
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute(
                    GET_EMBEDDING_SQL, {"song_id": song_id, "model_name": model_name}
                )
                row = cur.fetchone()
        if row is None:
            raise SongNotFoundError(song_id)
        return row["embedding"]
