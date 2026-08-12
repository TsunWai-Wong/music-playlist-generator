"""Assemble one search document per song from the curated tables.

Kept apart from TextSearch so the index builder stays purely about
Elasticsearch: build_index() takes plain dicts and never learns the schema.
"""

from pop_can.db.database import Database


# A song carries ~6 credits on average and as many as 19, so the join has to
# collapse back to one row per song before indexing: handing the raw join to
# bulk() would write the same _id once per credit and keep only whichever row
# happened to land last, silently dropping the rest. LEFT JOIN throughout so a
# song with no credits is still indexed rather than disappearing.
SONG_DOCUMENT_SQL = """
SELECT
    s.id,
    s.song_name,
    s.lyric,
    s.description_text,
    s.publish_time,
    s.youtube_id,
    s.image_url,
    COALESCE(array_agg(DISTINCT a.name) FILTER (WHERE r.role_name = 'singer'), '{}') AS singers,
    COALESCE(array_agg(DISTINCT a.name) FILTER (WHERE r.role_name = 'composer'), '{}') AS composers,
    COALESCE(array_agg(DISTINCT a.name) FILTER (WHERE r.role_name = 'lyricist'), '{}') AS lyricists,
    COALESCE(array_agg(DISTINCT a.name) FILTER (WHERE r.role_name = 'arranger'), '{}') AS arrangers,
    COALESCE(array_agg(DISTINCT a.name) FILTER (WHERE r.role_name = 'producer'), '{}') AS producers,
    COALESCE(array_agg(DISTINCT a.name) FILTER (WHERE r.role_name = 'featuring'), '{}') AS featuring,
    COALESCE(array_agg(DISTINCT a.name) FILTER (WHERE r.role_name = 'rap_lyricist'), '{}') AS rap_lyricists
FROM curated.songs s
LEFT JOIN curated.songs_artists_roles sar ON sar.song_id = s.id
LEFT JOIN curated.artists a ON a.id = sar.artist_id
LEFT JOIN curated.roles r ON r.id = sar.role_id
GROUP BY s.id
"""


def fetch_song_documents(db: Database) -> list[dict]:
    """Return one dict per song, shaped for the search index.

    Rows are materialised inside the ``with`` block deliberately: Database
    closes the connection on exit, so a lazily-consumed cursor handed to
    bulk() would end up reading from a closed connection.
    """
    with db as conn:
        with conn.cursor() as cur:
            cur.execute(SONG_DOCUMENT_SQL)
            return cur.fetchall()
