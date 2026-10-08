from collections.abc import Mapping
from datetime import datetime
from typing import Any

from tqdm import tqdm

from elasticsearch import Elasticsearch
from elasticsearch.helpers import bulk

from pop_can.db.database import Database
from pop_can.monitoring import get_tracer, set_documents
from pop_can.playlist.models import RetrievalSignals, SongCandidate, SongSummary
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


def candidate_from_hit(hit: Mapping[str, Any], rank: int) -> SongCandidate:
    """Turn one Elasticsearch hit into a typed candidate.

    Fields are read by name, so anything else in the hit's ``_source`` (the
    lyric included) is never copied into the candidate.

    Args:
        hit: A hit from the search response, with its ``_score`` and ``_source``.
        rank: The hit's 1-based position in the results; 1 is best.

    Returns:
        A candidate carrying the song's summary and its full-text signals.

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

    def search(self, query: str, num_results: int) -> list[SongCandidate]:
        """Full-text search over titles and lyrics, best matches first.

        Each candidate keeps the Elasticsearch score and its rank, so later
        stages can rank on how the song was found. Lyrics are not requested
        from Elasticsearch and so are never returned.

        Args:
            query: What the songs should be about.
            num_results: Most songs to return.

        Returns:
            One candidate per hit, in the order Elasticsearch ranked them.
        """
        hits = self._traced_hits(query, num_results, source_excludes=["lyric"])
        return [
            candidate_from_hit(hit, rank) for rank, hit in enumerate(hits, start=1)
        ]

    def text_search(self, query: str, num_results: int = 5) -> list[dict]:
        """Full-text search returning whole documents, best matches first.

        Kept for ``HybridSearch`` and ``SearchTools``, which still work on
        documents and read the lyric from them. Unlike ``search`` it returns
        every field, lyrics included, and drops the scores. New code should call
        ``search``.
        """
        hits = self._traced_hits(query, num_results, source_excludes=[])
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
        self, query: str, num_results: int, source_excludes: list[str]
    ) -> list[dict[str, Any]]:
        """Run the search inside a retriever span and return the raw hits.

        Args:
            query: What the songs should be about.
            num_results: Most hits to return.
            source_excludes: Fields Elasticsearch should leave out of each
                hit's ``_source``.

        Returns:
            The hits, with their ``_score`` and ``_source``.
        """
        with tracer.start_as_current_span(
            "text_search", openinference_span_kind="retriever"
        ) as span:
            span.set_input(query)
            span.set_attribute("retriever.num_results", num_results)
            hits = self._query_elasticsearch(query, num_results, source_excludes)
            set_documents(
                span,
                [hit["_source"] for hit in hits],
                scores=[hit["_score"] for hit in hits],
            )
            return hits

    def _query_elasticsearch(
        self, query: str, num_results: int, source_excludes: list[str]
    ) -> list[dict[str, Any]]:
        """Send the full-text query to Elasticsearch.

        Args:
            query: What the songs should be about.
            num_results: Most hits to return.
            source_excludes: Fields to leave out of each hit's ``_source``.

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
                }
            }
        }
        response = self.es_client.search(
            index=self.index_name,
            body=search_query,
        )
        return response["hits"]["hits"]
    

