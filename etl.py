import argparse
import sys

from dotenv import load_dotenv

from pop_can.etl.etl_logging import setup_logging


def main() -> int:
    load_dotenv()
    setup_logging()

    parser = argparse.ArgumentParser(description="pop-can ETL pipeline")
    parser.add_argument(
        "command",
        nargs="?",
        default="all",
        choices=["init", "fetch", "transform", "embed", "all"],
        help=(
            "init: create schemas/tables; fetch: scrape new articles into raw; "
            "transform: curate raw rows; embed: vectorise curated songs and "
            "refresh their hubness; "
            "all: fetch then transform (default)"
        ),
    )
    parser.add_argument(
        "--embedder",
        choices=["local", "gemini"],
        default="gemini",
        help=(
            "which model the embed command uses: gemini (default) is the Gemini "
            "model of EMBEDDING_MODEL into curated.song_embeddings_3072, the table "
            "the search reads; local is EmbeddingGemma into curated.song_embeddings"
        ),
    )
    args = parser.parse_args()

    if args.command == "init":
        from pop_can.db.db_init import init_db

        init_db()
    elif args.command == "fetch":
        from pop_can.etl.data_fetcher import DataFetcher

        DataFetcher().run()
    elif args.command == "transform":
        from pop_can.etl.data_transformer import DataTransformer

        DataTransformer().run()
    elif args.command == "embed":
        return embed(args.embedder)
    else:
        from pop_can.etl.pipeline import ETLPipeline

        ETLPipeline().run()
    return 0


def embed(embedder: str) -> int:
    """Run the embed stage with the chosen model.

    Args:
        embedder: ``local`` for the local model, ``gemini`` for the Gemini API.

    Returns:
        The exit code: 0 when every song has a vector, 1 when the Gemini API's rate
        limit or the key's credits stopped the run (songs already stored are kept,
        so running the command again carries on), 2 when the Gemini key or model is
        not set.
    """
    from pop_can.config import Settings
    from pop_can.etl.song_embedder import SongEmbedder, build_gemini_song_embedder
    from pop_can.search.gemini_embedder import QuotaExhausted

    settings = Settings()
    if embedder == "local":
        SongEmbedder(hubness_neighbours=settings.hubness_neighbours).run()
        return 0
    try:
        stage = build_gemini_song_embedder(settings)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    try:
        stage.run()
    except QuotaExhausted as error:
        print(
            f"Stopped: {error}\n"
            "The songs embedded so far are stored. Run the command again after the "
            "limit resets or the credits are added, or with another GEMINI_API_KEY, "
            "to carry on.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
