"""Recorder log facts shared by all consumers.

The vectors come from avior-dedup's scanner tests and from the conformance
cases that previously lived in the DVBViewer timer consumer. One function per
fact: error count, AC3 channel state, multichannel verdict.
"""

from __future__ import annotations

import pytest

from movie_metadata.recording_log import (
    ac3_audio_state_from_line,
    count_errors,
    count_errors_text,
    is_multichannel_from_log,
)

@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("13:41:04 / 00:00:01 (~ 0,55 MB) PID 5316: AC3 Audio Stereo, 48 khz, 384 kbps", False),
        ("13:41:04 / 00:00:01 (~ 0,55 MB) PID 5316: AC3 Audio 5.1, 48 khz, 448 kbps", True),
        ("13:41:04 / 00:00:01 (~ 0,55 MB) PID 5316: AC3 Audio, 48 khz, 384 kbps", None),
        ("13:41:04 / 00:00:01 (~ 0,55 MB) PID 5316: AAC Audio, 48 khz, 192 kbps", None),
        ("13:41:04 / 00:00:01 (~ 0,55 MB) PID 5316: MP2 Audio, 48 khz, 192 kbps", False),
        ("13:41:04 / 00:00:01 (~ 0,55 MB) PID 5316: DTS Audio, 48 khz, 384 kbps", None),
        ("13:41:04 / 00:00:01 (~ 0,55 MB) PID 5316: PCM Audio, 48 khz, 256 kbps", None),
        ("13:41:04 / 00:00:01 (~ 0,55 MB) PID 5316: AC3 3/2, 48 khz", True),
        ("13:41:04 / 00:00:01 (~ 0,55 MB) PID 5316: AC3 2/0, 48 khz", False),
        ("some unrelated line without audio", None),
    ],
)
def test_ac3_state_from_line(line: str, expected: bool | None) -> None:
    assert ac3_audio_state_from_line(line) is expected


def test_error_count_uses_every_errors_line_but_one_match_per_line() -> None:
    lines = [
        "22:25:01 / 00:00:00 (~ 0,00 MB) PID 4924: AC3 Audio 5.1, 48 khz, 384 kbps",
        "22:58:07 / 00:33:06 (~ 2014,65 MB) Errors: 1",
        "02:18:00 Errors: 2 @5889,6 MB",
        "02:19:00 Errors: 3 Errors: 4",
        "14:29:00 Errors: x",
    ]
    assert count_errors(lines) == 6
    assert count_errors_text("\n".join(lines)) == 6


def test_legacy_mb_errors_line_is_still_recognised() -> None:
    assert count_errors(["22:58:07 / 00:33:06 (~ 2014,65 MB) Errors: 4"]) == 4


@pytest.mark.parametrize(
    ("lines", "expected"),
    [
        (
            [
                "ZDF HD 20.03.2011",
                "15:00:02 Start",
                "15:00:04 Video: 16:9 / 1280x720 @1,2 MB",
                "15:00:04 Audio: AC3 Audio 5.1 / 448 kbps / 48 khz @1,2 MB",
            ],
            True,
        ),
        (
            [
                "23:30:38 / 00:00:00 (~ 0,00 MB) Start Recording",
                "23:30:39 / 00:00:01 (~ 1,75 MB) PID 5316: AC3 Audio 5.1, 48 khz, 384 kbps",
            ],
            True,
        ),
        (
            ["15:00:02 Start", "15:00:04 Audio: AC3 2/0 / 448 kbps / 48 khz @1,2 MB"],
            False,
        ),
        (
            [
                "14:11:23 / 00:00:00 (~ 0,00 MB) Start",
                "14:11:24 / 00:00:01 (~ 0,46 MB) PID 5116: AC3 Audio 5.1, 48 khz, 448 kbps",
                "17:02:40 / 02:51:17 (~ 8340,00 MB) PID 5116: AC3 Audio Stereo, 48 khz, 448 kbps",
                "17:02:45 / 02:51:22 (~ 8341,72 MB) Stop",
            ],
            True,
        ),
        (
            [
                "22:25:00 / 00:00:00 (~ 0,00 MB) Start Recording",
                "22:25:01 / 00:00:00 (~ 0,00 MB) PID 4924: AC3 Audio 5.1, 48 khz, 384 kbps",
                "22:58:07 / 00:33:06 (~ 2014,65 MB) Errors: 1",
                "00:50:00 / 02:24:59 (~ 9157,45 MB) Stop",
            ],
            True,
        ),
    ],
)
def test_multichannel_verdict_from_log(lines: list[str], expected: bool) -> None:
    assert is_multichannel_from_log(lines) is expected
