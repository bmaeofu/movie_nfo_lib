"""Contract tests for the shared media/sibling suffix tables."""

from __future__ import annotations

from movie_metadata.suffixes import (
    ALL_SUFFIXES,
    STRIP_EXTENSIONS,
    VIDEO_SUFFIXES,
    match_suffix,
    strip_to_stem,
)


def test_all_suffixes_contains_every_known_video_and_sibling_suffix_once():
    assert len(ALL_SUFFIXES) == len(set(ALL_SUFFIXES))
    for suffix in (".mkv", ".mp4", ".srt", ".ttml", ".ass",
                   ".batch.log", ".scrapefail", "-keyart.jpg", ".plot.txt",
                   ".mkv.INFO.log", ".mp4.INFO.log"):
        assert suffix in ALL_SUFFIXES
    for suffix in VIDEO_SUFFIXES:
        assert suffix in ALL_SUFFIXES
    # Media library contains native .mkv and external .mp4; recording-drive
    # formats/audio are not media-library suffix candidates.
    assert VIDEO_SUFFIXES == (".mkv", ".mp4")
    for recording_only in (".ts", ".mpg", ".mp2", ".mpg.log", ".mp2.log", ".ts.INFO.log"):
        assert recording_only not in ALL_SUFFIXES
        assert recording_only not in VIDEO_SUFFIXES


def test_all_suffixes_is_ordered_longest_first():
    lengths = [len(suffix) for suffix in ALL_SUFFIXES]
    assert lengths == sorted(lengths, reverse=True)


def test_every_known_suffix_matches_greedily():
    for suffix in ALL_SUFFIXES:
        assert match_suffix(f"Film{suffix}") == ("Film", suffix)


def test_compound_suffixes_win_over_their_shorter_tails():
    samples = {
        "X.mkv.INFO.log": "X",
        "X.mp4.INFO.log": "X",
        "X.mkv.log": "X",
        "X.batch.log": "X",
        "X.plot.txt": "X",
        "X-fanart.jpg": "X",
        "X-keyart.jpg": "X",
        "X.scrapefail": "X",
        "X.srt": "X",
        "X.ttml": "X",
        "X.ass": "X",
        "X.MP4": "X",
        "X.MKV.INFO.LOG": "X",
        "Film (1999).mkv": "Film (1999)",
    }
    for filename, expected in samples.items():
        assert strip_to_stem(filename) == expected, filename


def test_unknown_suffix_fallback_strips_repeated_known_extensions():
    assert match_suffix("Film.unknown") == ("Film", ".unknown")
    assert strip_to_stem("Film.unknown") == "Film"
    assert strip_to_stem("Film.mkv.INFO") == "Film"
    assert strip_to_stem("Film.mp4.INFO") == "Film"


def test_strip_extensions_remain_available():
    assert {".mkv", ".mp4", ".nfo"} == set(STRIP_EXTENSIONS)
