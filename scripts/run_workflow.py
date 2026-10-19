"""Run the playlist workflow once from the command line and print the playlist.

It builds the request the way the form will (``normalize_form_input``), turns on
tracing, and runs the real workflow, so it needs everything that
``scripts.check_services`` checks plus the decider named by ``DECIDER_URL``.

Example, with the services started first::

    docker compose up -d db elasticsearch
    docker compose --profile tracing up -d phoenix
    strands-decider serve StrandsAgents/strands-decider-2B-qwen3.5-v1-2610 --device mlx
    uv run python -m scripts.check_services
    uv run python -m scripts.run_workflow --theme "放下過去重新開始" \\
        --song-count 2 --mood 希望,平靜 --scenario 深夜

Each decider call can take well over half a minute on a local decider, so keep
``--song-count`` small to try it. The trace appears in Phoenix (the URL in
``PHOENIX_COLLECTOR_ENDPOINT``, project ``lyrics-rag``) and carries the request
id the command prints. Phoenix is optional: without it the playlist is still
made and the spans are dropped.

Exit codes: 0 for a playlist, 1 when the workflow failed, 2 when the settings or
the request are invalid.
"""

import argparse
import sys
from collections.abc import Sequence

from pydantic import ValidationError

from pop_can.config import Settings
from pop_can.monitoring import bind_request_id, setup_tracing
from pop_can.monitoring.tracing import PROJECT_NAME
from pop_can.playlist import PlaylistFormInput, normalize_form_input
from pop_can.playlist.stages import WorkflowFailed
from pop_can.playlist.workflow import PlaylistWorkflow
from scripts.check_services import describe_settings_error


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the command line into the fields of the playlist form.

    Args:
        argv: Arguments without the program name; ``None`` reads ``sys.argv``.

    Returns:
        The parsed arguments, named like the fields of ``PlaylistFormInput``.
    """
    parser = argparse.ArgumentParser(
        description="Run the playlist workflow once and print the playlist."
    )
    parser.add_argument("--theme", required=True, help="what the songs are about")
    parser.add_argument(
        "--song-count", type=int, required=True, help="how many songs to ask for"
    )
    parser.add_argument("--mood", help="moods, separated by commas")
    parser.add_argument("--scenario", help="the listening situation")
    parser.add_argument("--preferred-artists", help="artists to favour, commas")
    parser.add_argument("--avoid-artists", help="artists to leave out, commas")
    parser.add_argument("--avoid-terms", help="genres or words to avoid, commas")
    parser.add_argument(
        "--variability",
        type=int,
        help="slider position, counted from 1 (Familiar to Surprise me)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the workflow for the request on the command line.

    Args:
        argv: Arguments without the program name; ``None`` reads ``sys.argv``.

    Returns:
        The process exit code: 0 for a playlist, 1 when the workflow failed and
        2 when the settings or the request are invalid.
    """
    args = parse_args(argv)
    try:
        settings = Settings()
        request = normalize_form_input(
            PlaylistFormInput.model_validate(vars(args)), settings
        )
    except ValidationError as error:
        print(describe_settings_error(error), file=sys.stderr)
        return 2

    setup_tracing()
    print(f"Traces: {settings.phoenix_collector_endpoint} (project {PROJECT_NAME})")
    workflow = PlaylistWorkflow.from_settings(settings)
    with bind_request_id() as request_id:
        print(f"Request id: {request_id}")
        try:
            playlist = workflow.run(request)
        except WorkflowFailed as failure:
            print(f"Workflow failed ({failure.code.value}): {failure}", file=sys.stderr)
            return 1

    print(f"\n{playlist.title}\n{playlist.description}")
    if playlist.standards_lowered:
        print("(The standard was lowered to find enough songs.)")
    for number, track in enumerate(playlist.tracks, start=1):
        singers = ", ".join(track.song.singers) or "unknown singer"
        print(f"{number}. {track.song.title} - {singers}\n   {track.explanation}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
