from tqdm import tqdm

from elasticsearch import Elasticsearch
from elasticsearch.helpers import bulk

from pop_can.db.database import Database
from pop_can.monitoring import get_tracer, set_documents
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

    def text_search(self, query: str, num_results: int = 5) -> list[dict]:
        """Full-text search over titles and lyrics, best matches first."""
        with tracer.start_as_current_span(
            "text_search", openinference_span_kind="retriever"
        ) as span:
            span.set_input(query)
            span.set_attribute("retriever.num_results", num_results)
            hits = self._text_search(query, num_results)
            set_documents(
                span,
                [hit["_source"] for hit in hits],
                scores=[hit["_score"] for hit in hits],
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

    def _text_search(self, query: str, num_results: int) -> list[dict]:
        search_query = {
            "size": num_results,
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
    

