import argparse

from dotenv import load_dotenv

from pop_can.etl.etl_logging import setup_logging


def main() -> None:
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
        from pop_can.config import Settings
        from pop_can.etl.song_embedder import SongEmbedder

        SongEmbedder(hubness_neighbours=Settings().hubness_neighbours).run()
    else:
        from pop_can.etl.pipeline import ETLPipeline

        ETLPipeline().run()


if __name__ == "__main__":
    main()
