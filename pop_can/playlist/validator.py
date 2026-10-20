"""Say whether a composed playlist is complete, in plain code.

The validator is the workflow's inspector: it looks at what the composer made
and answers "ok" or "not ok", and nothing else. It calls no model and decides
nothing about what happens next; the workflow does that (see
``pop_can.playlist.workflow``).

Only the rule that can actually fail is checked. The composer already
guarantees unique songs, no avoided artist and the artist cap, and its own tests
prove it, so checking them here would be dead code. What it cannot guarantee is
a full playlist: when too few songs matched, it raises instead of returning a
short one. The workflow passes that outcome here as a missing draft.
"""

from pop_can.playlist.models import (
    IssueCode,
    PlaylistDraft,
    PlaylistRequest,
    ValidationIssue,
    ValidationResult,
)


def count_songs(count: int) -> str:
    """Write a number of songs in words.

    Args:
        count: How many songs.

    Returns:
        For example ``"1 song"`` or ``"10 songs"``.
    """
    return f"{count} {'song' if count == 1 else 'songs'}"


class PlaylistValidator:
    """Check a composed playlist against the request that asked for it."""

    def validate(
        self, request: PlaylistRequest, draft: PlaylistDraft | None
    ) -> ValidationResult:
        """Check that the playlist has exactly the songs that were asked for.

        Args:
            request: The playlist request.
            draft: The composed playlist, or ``None`` if the composer could not
                fill one.

        Returns:
            A result without issues if the playlist is complete. Otherwise one
            ``WRONG_SONG_COUNT`` issue.
        """
        wanted = count_songs(request.song_count)
        if draft is None:
            message = f"A playlist of {wanted} could not be composed."
        elif len(draft.tracks) != request.song_count:
            message = (
                f"The playlist has {count_songs(len(draft.tracks))} "
                f"but the request asked for {wanted}."
            )
        else:
            return ValidationResult()
        return ValidationResult(
            issues=[ValidationIssue(code=IssueCode.WRONG_SONG_COUNT, message=message)]
        )
