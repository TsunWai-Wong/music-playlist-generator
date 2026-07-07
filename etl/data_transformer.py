from etl import transform_charts, transform_songs
from etl.base import ETLStage


class DataTransformer(ETLStage):
    stage = "transform"

    def run(self) -> int:
        """Transform every raw row not yet curated and load it.

        Opens an ``etl_runs`` batch, then moves the songs and chart issues that
        exist in ``raw`` but not yet in ``curated`` through the
        ``transform_songs`` / ``transform_charts`` helpers, stamped with the
        batch id. Incremental: rows already curated are skipped (matched on
        ``article_id_903`` for songs, ``article_id`` for issues), so re-running
        only picks up what the fetch stage added since. The batch is marked
        completed on success or failed if a transform raises. Returns the
        number of records transformed.
        """
        batch_id = self._start_batch()
        transformed = 0
        try:
            for song in self._get_untransformed_songs():
                transform_songs.insert_song_to_curated(
                    self.db_connection,
                    transform_songs.transform_song(song),
                    batch_id,
                )
                transformed += 1

            for issue in self._get_untransformed_issues():
                items = self._get_issue_items(issue["id"])
                transform_charts.insert_issue_to_curated(
                    self.db_connection,
                    transform_charts.transform_issue(issue),
                    items,
                    batch_id,
                )
                transformed += 1
        except Exception:
            self._finish_batch(batch_id, "failed")
            raise
        self._finish_batch(batch_id, "completed")
        return transformed

    def _get_untransformed_songs(self) -> list[dict]:
        """Return ``raw.songs`` rows with no ``curated.songs`` counterpart.

        Matched on ``article_id_903``; ordered by it so transforms happen in
        article order.
        """
        with self.db_connection as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT r.*
                    FROM raw.songs r
                    WHERE NOT EXISTS (
                        SELECT 1 FROM curated.songs c
                        WHERE c.article_id_903 = r.article_id_903
                    )
                    ORDER BY r.article_id_903
                    """
                )
                return cur.fetchall()

    def _get_untransformed_issues(self) -> list[dict]:
        """Return ``raw.chinese_chart_issues`` rows not yet curated.

        Matched on ``article_id``; ordered by it so transforms happen in
        article order.
        """
        with self.db_connection as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT r.*
                    FROM raw.chinese_chart_issues r
                    WHERE NOT EXISTS (
                        SELECT 1 FROM curated.chinese_chart_issues c
                        WHERE c.article_id = r.article_id
                    )
                    ORDER BY r.article_id
                    """
                )
                return cur.fetchall()

    def _get_issue_items(self, raw_issue_id: int) -> list[dict]:
        """Return the ``raw.chinese_chart_items`` rows for one raw issue, by rank.

        ``song_name`` is not selected: the curated items table doesn't carry it
        (it lives on ``curated.songs``).
        """
        with self.db_connection as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT rank, last_week_rank, song_id_903, audio_url
                    FROM raw.chinese_chart_items
                    WHERE issue_id = %s
                    ORDER BY rank
                    """,
                    (raw_issue_id,),
                )
                return cur.fetchall()
