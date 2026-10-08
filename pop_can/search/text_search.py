from collections.abc import Mapping
from datetime import datetime
from typing import Any

from tqdm import tqdm

from elasticsearch import Elasticsearch
from elasticsearch.helpers import bulk

from pop_can.db.database import Database
from pop_can.monitoring import get_tracer, set_documents
from pop_can.playlist.models import (
    LyricPassage,
    PassageSource,
    RetrievalSignals,
    SongCandidate,
    SongSummary,
)
from pop_can.search.documents import fetch_song_documents


tracer = get_tracer(__name__)

INDEX_SETTINGS = {
    "number_of_shards": 1,
    "number_of_replicas": 0,
}

# Chinese text needs the cjk analyzer. The default standard analyzer breaks
# Cantonese into single characters, so nearly any query matches nearly any
# song; cjk emits overlapping bigrams instead, which is what makes a multi-
# character phrase discriminate between songs.
INDEX_MAPPINGS = {
    "properties": {
        "id": {"type": "keyword"},
        "song_name": {"type": "text", "analyzer": "cjk"},
        "lyric": {"type": "text", "analyzer": "cjk"},
        "description_text": {"type": "text", "analyzer": "cjk"},
        "singers": {"type": "keyword"},
        "composers": {"type": "keyword"},
        "lyricists": {"type": "keyword"},
        "arrangers": {"type": "keyword"},
        "producers": {"type": "keyword"},
        "featuring": {"type": "keyword"},
        "rap_lyricists": {"type": "keyword"},
        "publish_time": {"type": "date"},
        # Display-only: kept in _source for callers, never searched over.
        "youtube_id": {"type": "keyword", "index": False},
        "image_url": {"type": "keyword", "index": False},
    }
}


HIGHLIGHT_START = "␟"
HIGHLIGHT_END = "␞"


def build_highlight(max_passages: int, max_length: int) -> dict[str, Any]:
    """Build the highlight block that asks for the matching parts of a song.

    The matches are wrapped in markers that cannot occur in lyrics, so
    ``clean_passage`` can remove exactly what was asked for. Fragments are
    sized to ``max_length``, but Elasticsearch may overshoot that a little;
    ``clean_passage`` enforces the limit.

    Args:
        max_passages: Most fragments to ask for from each of lyric and
            description.
        max_length: Target length of a fragment, in characters.

    Returns:
        The ``highlight`` part of a search request.
    """
    fragments = {"fragment_size": max_length, "number_of_fragments": max_passages}
    return {
        "pre_tags": [HIGHLIGHT_START],
        "post_tags": [HIGHLIGHT_END],
        # The query searches the lyric and title, so the description is only
        # highlighted if matches are allowed in a field the query did not name.
        "require_field_match": False,
        "fields": {"lyric": fragments, "description_text": fragments},
    }


def build_artist_clauses(
    preferred_singers: list[str] | None,
    preferred_boost: float | None,
    avoided_singers: list[str] | None,
) -> dict[str, Any]:
    """Build the bool clauses that favour and exclude singers.

    Singers are matched by the exact name stored in the index, case included.
    Names are only trimmed, and blank ones dropped, so a name that differs from
    the catalog's spelling matches nothing.

    Preferred singers never narrow the results: a song by anyone else still
    matches, and a song by a preferred singer just scores higher. Avoided
    singers do narrow them: a song with any of them is left out.

    Args:
        preferred_singers: Singers to favour; ``None`` or empty for none.
        preferred_boost: Score added to a song by a preferred singer. Required
            when there are preferred singers, and ignored otherwise.
        avoided_singers: Singers whose songs are left out; ``None`` or empty
            for none.

    Returns:
        Clauses to merge into the ``bool`` query next to ``must``: ``should``
        for preferred singers and ``must_not`` for avoided ones. Only the ones
        that apply are present, so it is empty when there is nothing to do.

    Raises:
        ValueError: If there are preferred singers but no ``preferred_boost``.
    """
    preferred = _clean_names(preferred_singers)
    avoided = _clean_names(avoided_singers)

    clauses: dict[str, Any] = {}
    if preferred:
        if preferred_boost is None:
            raise ValueError("preferred_boost is required with preferred_singers.")
        clauses["should"] = {"terms": {"singers": preferred, "boost": preferred_boost}}
    if avoided:
        clauses["must_not"] = {"terms": {"singers": avoided}}
    return clauses


def _clean_names(names: list[str] | None) -> list[str]:
    """Trim each name and drop the blank ones.

    Args:
        names: Artist names, or ``None``.

    Returns:
        The trimmed, non-blank names in their original order.
    """
    return [name.strip() for name in names or [] if name.strip()]


def clean_passage(text: str, max_length: int) -> str:
    """Turn a highlighted fragment into short, plain, single-line text.

    Elasticsearch can return fragments longer than asked for, with the match
    near the end. Cutting such a fragment from its start would throw the match
    away, so a fragment that is too long keeps the stretch that ends with its
    first match instead.

    Args:
        text: A fragment from Elasticsearch, with highlight markers and
            line breaks.
        max_length: Most characters the passage may have.

    Returns:
        The text without markers, with every run of whitespace replaced by one
        space. If it is longer than ``max_length`` it is cut at the end, and
        at the start if that is needed to keep its first match, and ends in
        ``…``, so the result never exceeds ``max_length``. Empty if nothing
        remains.
    """
    marked = " ".join(text.split())
    plain = marked.replace(HIGHLIGHT_START, "").replace(HIGHLIGHT_END, "")
    if len(plain) <= max_length:
        return plain

    room = max_length - 1
    through_first_match, found, _ = marked.partition(HIGHLIGHT_END)
    first_match_end = (
        len(through_first_match.replace(HIGHLIGHT_START, "")) if found else 0
    )
    start = max(0, first_match_end - room)
    return plain[start : start + room].strip() + "…"


def passages_from_hit(
    hit: Mapping[str, Any], max_passages: int, max_length: int
) -> list[LyricPassage]:
    """Collect the passages that show why a hit matched.

    Highlighted lyric fragments come first, then highlighted description
    fragments. Blank fragments and repeats (a chorus is highlighted each time
    it recurs) are dropped. If nothing was highlighted, which is what happens
    when only the title matched, the start of the description is used instead.

    Args:
        hit: A hit from the search response.
        max_passages: Most passages to return.
        max_length: Most characters in each passage.

    Returns:
        Up to ``max_passages`` passages with ids ``p1``, ``p2``, ..., none
        longer than ``max_length``; empty if there is nothing to show.
    """
    highlight = hit.get("highlight") or {}
    fragments = [
        (PassageSource.LYRIC, fragment) for fragment in highlight.get("lyric", [])
    ] + [
        (PassageSource.DESCRIPTION, fragment)
        for fragment in highlight.get("description_text", [])
    ]

    passages: dict[str, PassageSource] = {}
    for source, fragment in fragments:
        text = clean_passage(fragment, max_length)
        if text:
            passages.setdefault(text, source)

    if not passages:
        description = clean_passage(
            hit["_source"].get("description_text") or "", max_length
        )
        if description:
            passages[description] = PassageSource.DESCRIPTION

    return [
        LyricPassage(passage_id=f"p{number}", source=source, text=text)
        for number, (text, source) in enumerate(
            list(passages.items())[:max_passages], start=1
        )
    ]


def candidate_from_hit(
    hit: Mapping[str, Any], rank: int, max_passages: int, max_passage_length: int
) -> SongCandidate:
    """Turn one Elasticsearch hit into a typed candidate.

    Fields are read by name, so anything else in the hit's ``_source`` (the
    lyric included) is never copied into the candidate.

    Args:
        hit: A hit from the search response, with its ``_score`` and ``_source``.
        rank: The hit's 1-based position in the results; 1 is best.
        max_passages: Most evidence passages to keep.
        max_passage_length: Most characters in each passage.

    Returns:
        A candidate carrying the song's summary, its full-text signals and its
        evidence passages.

    Raises:
        pydantic.ValidationError: If the hit has no usable song id or title.
        ValueError: If ``publish_time`` is not an ISO date.
    """
    source = hit["_source"]
    publish_time = source.get("publish_time")
    return SongCandidate(
        song=SongSummary(
            song_id=source.get("id"),
            title=source.get("song_name"),
            singers=source.get("singers") or [],
            release_year=datetime.fromisoformat(publish_time).year
            if publish_time
            else None,
            image_url=source.get("image_url"),
            youtube_id=source.get("youtube_id"),
        ),
        signals=RetrievalSignals(text_score=hit["_score"], text_rank=rank),
        passages=passages_from_hit(hit, max_passages, max_passage_length),
    )


class TextSearch:
    es_client: Elasticsearch
    index_name: str

    def __init__(
        self,
        es_url: str = "http://localhost:9200",
        index_name: str = "lyrics",
    ) -> None:
        self.es_client = Elasticsearch(es_url)
        self.index_name = index_name

    def build_index(self, db: Database) -> None:
        """Read every song from the database and bulk-index it.

        The index is created first if it does not exist yet. Documents come
        from ``fetch_song_documents``, which collapses the song/artist/role
        join back to one row per song.

        Idempotent: documents are indexed with their id as the ES _id, so
        re-running overwrites existing documents instead of duplicating them.
        The mappings only apply to a freshly created index, so changing them
        means deleting the index first.
        """
        rows = fetch_song_documents(db)

        if not self.es_client.indices.exists(index=self.index_name):
            self.es_client.indices.create(
                index=self.index_name,
                settings=INDEX_SETTINGS,
                mappings=INDEX_MAPPINGS,
            )

        actions = (
            {"_index": self.index_name, "_id": str(row["id"]), "_source": row}
            for row in rows
        )
        bulk(self.es_client, tqdm(actions, total=len(rows)))
        # Bulk-indexed documents only become searchable at the next refresh
        # (1s by default), so without this an immediate search after building
        # sees a partially populated index.
        self.es_client.indices.refresh(index=self.index_name)

    def search(
        self,
        query: str,
        num_results: int,
        max_passages: int,
        max_passage_length: int,
        preferred_singers: list[str] | None = None,
        preferred_boost: float | None = None,
        avoided_singers: list[str] | None = None,
    ) -> list[SongCandidate]:
        """Full-text search over titles and lyrics, best matches first.

        Each candidate keeps the Elasticsearch score and its rank, so later
        stages can rank on how the song was found. Lyrics are not requested
        from Elasticsearch and so are never returned; a candidate carries a
        few short passages from the part of the song that matched instead.

        Singers are matched by their exact catalog name (see
        ``build_artist_clauses``). Preferred singers only raise the score of
        their songs, so songs by other singers can still be returned, and the
        ``text_score`` of a preferred singer's song includes that boost.
        Avoided singers remove their songs from the results.

        Args:
            query: What the songs should be about.
            num_results: Most songs to return.
            max_passages: Most evidence passages for each song.
            max_passage_length: Most characters in each passage.
            preferred_singers: Singers whose songs should rank higher.
            preferred_boost: Score added to a song by a preferred singer;
                required when ``preferred_singers`` is given.
            avoided_singers: Singers whose songs must not be returned.

        Returns:
            One candidate per hit, in the order Elasticsearch ranked them.

        Raises:
            ValueError: If ``preferred_singers`` is given without
                ``preferred_boost``.
        """
        hits = self._traced_hits(
            query,
            num_results,
            source_excludes=["lyric"],
            highlight=build_highlight(max_passages, max_passage_length),
            preferred_singers=preferred_singers,
            preferred_boost=preferred_boost,
            avoided_singers=avoided_singers,
        )
        return [
            candidate_from_hit(hit, rank, max_passages, max_passage_length)
            for rank, hit in enumerate(hits, start=1)
        ]

    def text_search(self, query: str, num_results: int = 5) -> list[dict]:
        """Full-text search returning whole documents, best matches first.

        Kept for ``HybridSearch`` and ``SearchTools``, which still work on
        documents and read the lyric from them. Unlike ``search`` it returns
        every field, lyrics included, and drops the scores. New code should call
        ``search``.
        """
        hits = self._traced_hits(
            query, num_results, source_excludes=[], highlight=None
        )
        return [hit["_source"] for hit in hits]

    def get_by_ids(self, ids: list[int]) -> list[dict]:
        """Fetch whole songs by id, in the order they were asked for.

        The index is keyed by song id, so this is a direct lookup rather than
        a search — it is how a shortlist of candidates becomes full lyrics.
        Ids that do not exist are simply absent from the result.
        """
        if not ids:
            return []

        with tracer.start_as_current_span(
            "get_by_ids", openinference_span_kind="retriever"
        ) as span:
            span.set_input(", ".join(str(song_id) for song_id in ids))
            response = self.es_client.mget(
                index=self.index_name, ids=[str(song_id) for song_id in ids]
            )
            documents = [doc["_source"] for doc in response["docs"] if doc["found"]]
            set_documents(span, documents)
            return documents

    def _traced_hits(
        self,
        query: str,
        num_results: int,
        source_excludes: list[str],
        highlight: dict[str, Any] | None,
        preferred_singers: list[str] | None = None,
        preferred_boost: float | None = None,
        avoided_singers: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Run the search inside a retriever span and return the raw hits.

        Args:
            query: What the songs should be about.
            num_results: Most hits to return.
            source_excludes: Fields Elasticsearch should leave out of each
                hit's ``_source``.
            highlight: The ``highlight`` part of the request, or ``None`` to
                ask for no highlighting.
            preferred_singers: Singers whose songs should rank higher.
            preferred_boost: Score added to a song by a preferred singer.
            avoided_singers: Singers whose songs must not be returned.

        Returns:
            The hits, with their ``_score``, ``_source`` and any ``highlight``.
        """
        with tracer.start_as_current_span(
            "text_search", openinference_span_kind="retriever"
        ) as span:
            span.set_input(query)
            span.set_attribute("retriever.num_results", num_results)
            hits = self._query_elasticsearch(
                query,
                num_results,
                source_excludes,
                highlight,
                preferred_singers,
                preferred_boost,
                avoided_singers,
            )
            set_documents(
                span,
                [hit["_source"] for hit in hits],
                scores=[hit["_score"] for hit in hits],
            )
            return hits

    def _query_elasticsearch(
        self,
        query: str,
        num_results: int,
        source_excludes: list[str],
        highlight: dict[str, Any] | None,
        preferred_singers: list[str] | None = None,
        preferred_boost: float | None = None,
        avoided_singers: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Send the full-text query to Elasticsearch.

        Args:
            query: What the songs should be about.
            num_results: Most hits to return.
            source_excludes: Fields to leave out of each hit's ``_source``.
            highlight: The ``highlight`` part of the request, or ``None`` to
                leave it out.
            preferred_singers: Singers whose songs should rank higher.
            preferred_boost: Score added to a song by a preferred singer.
            avoided_singers: Singers whose songs must not be returned.

        Returns:
            The raw hits, best match first.
        """
        search_query = {
            "size": num_results,
            "_source": {"excludes": source_excludes},
            "query": {
                "bool": {
                    "must": {
                        "multi_match": {
                            "query": query,
                            "fields": ["lyric^4", "song_name"],
                            "type": "best_fields"
                        }
                    },
                    **build_artist_clauses(
                        preferred_singers, preferred_boost, avoided_singers
                    ),
                }
            }
        }
        if highlight is not None:
            search_query["highlight"] = highlight
        response = self.es_client.search(
            index=self.index_name,
            body=search_query,
        )
        return response["hits"]["hits"]
    

