"""Single source of truth for media, video and sibling filename suffixes.

All consumers (dedup, searchmove, move_transcoded, add_rating and scraper)
must import these tables instead of defining their own copies. ``ALL_SUFFIXES``
contains every known video extension and every sidecar/sibling suffix
(including ``.batch.log``, ``.scrapefail`` and ``-keyart.jpg``).

Order matters for suffix matching: sequences are deterministic and sorted
longest-first, so compound suffixes (``.mp4.INFO.log``, ``.plot.txt``,
``.batch.log``) are always tried before their shorter tails (``.log``,
``.txt``). ``match_suffix`` and ``strip_to_stem`` rely on this ordering for
greedy matching.
"""

from __future__ import annotations

import os

#: Video container suffixes used in the media library: native Avior-go
#: recordings are ``.mkv``; external sources may contribute ``.mp4`` files.
#: Recording-drive-only formats (``.ts``, ``.mpg``) and audio files (``.mp2``,
#: like ``.ac3``) are not media-library videos and are deliberately absent.
VIDEO_SUFFIXES: tuple[str, ...] = (".mkv", ".mp4")

#: Every media-library video and sibling suffix in deterministic
#: longest-first order. Keep this order: e.g. ``.mp4.INFO.log``/
#: ``.batch.log``/``.plot.txt`` must precede ``.log``/``.txt`` for greedy
#: suffix matching.
ALL_SUFFIXES: tuple[str, ...] = (
    "-landscape.jpg",
    ".mp4.INFO.log",
    ".mkv.INFO.log",
    ".scrapefail",
    "-fanart.jpg",
    "-poster.jpg",
    "-keyart.jpg",
    ".batch.log",
    "-thumb.jpg",
    ".plot.txt",
    ".mkv.log",
    ".ttml",
    ".txt",
    ".log",
    ".mp4",
    ".mkv",
    ".nfo",
    ".srt",
    ".ass",
    ".vtt",
)

#: Extensions stripped repeatedly from a stem after the primary suffix match
#: (e.g. ``movie.mkv.INFO`` -> ``movie``).
STRIP_EXTENSIONS: frozenset[str] = frozenset({".mkv", ".mp4", ".nfo"})


def match_suffix(filename: str) -> tuple[str, str]:
    """Return ``(stem, matched_suffix)`` using :data:`ALL_SUFFIXES`.

    Matching is case-insensitive and greedy longest-first. Unknown suffixes
    fall back to ``os.path.splitext``.
    """
    folded = filename.casefold()
    for suffix in ALL_SUFFIXES:
        if folded.endswith(suffix.casefold()):
            return filename[: -len(suffix)], suffix
    return os.path.splitext(filename)


def strip_to_stem(filename: str) -> str:
    """Extract the canonical base stem from a media filename.

    Strips the longest known compound suffix (e.g. ``.mkv.INFO.log``) and
    then repeatedly removes known extensions so that ``movie.mkv.INFO``
    becomes ``movie``. A filename with no known suffix falls back to
    ``os.path.splitext`` and still strips repeated known extensions.
    """
    stem, _ = match_suffix(filename)
    while True:
        ext = os.path.splitext(stem)[1].casefold()
        if ext in STRIP_EXTENSIONS:
            stem = os.path.splitext(stem)[0]
        else:
            break
    return stem
