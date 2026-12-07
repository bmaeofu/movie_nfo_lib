"""Facts read from a DVBViewer/tvheadend recording log.

One implementation shared by all consumers: error counts, AC3 channel state
and the multichannel verdict from the recording start window. The functions
are pure; callers decide what a verdict means for their workflow.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

_ERRORS_RE = re.compile(r"Errors:\s*(\d+)")
_AUDIO_FORMAT_RE = re.compile(r"\b(e-?ac3|ac3|aac|mp2|mp3|mpeg|dts|pcm)\b", re.IGNORECASE)
_EXPLICIT_SURROUND_RE = re.compile(r"\b(?:[5-9]\.[01]|atmos)\b", re.IGNORECASE)
_EXPLICIT_STEREO_RE = re.compile(r"\b(?:[12]\.[01]|stereo)\b", re.IGNORECASE)
_CHANNEL_PAIR_RE = re.compile(
    r"\b(?:e-?ac3|ac3|aac|dts)(?:\s+audio)?\s+(\d)\s*/\s*(\d)\b", re.IGNORECASE
)
_ALWAYS_STEREO = frozenset({"mp2", "mp3", "mpeg"})
_SLASH_TIME_RE = re.compile(r"/\s*(\d+):(\d+):(\d+)")
_PLAIN_TIME_RE = re.compile(r"^\s*(\d+):(\d+):(\d+)\b")


def count_errors(lines: Sequence[str]) -> int:
    """Sum ``Errors: <n>`` occurrences; one match per line, old format included.

    Some logs write ``... MB) Errors: N``; both variants are recognised. A
    malformed number is ignored, not fatal.
    """
    error_count = 0
    for line in lines:
        try:
            match = _ERRORS_RE.search(line)
            if match is not None:
                error_count += int(match.group(1))
                continue
            if "MB) Errors:" in line:
                parts = line.split("MB) Errors:")
                if len(parts) > 1:
                    error_count += int(parts[1].strip().split()[0])
        except (ValueError, IndexError):
            continue
    return error_count


def count_errors_text(text: str) -> int:
    """Convenience wrapper for callers that hold the whole log as text."""
    return count_errors(text.splitlines())


def ac3_audio_state_from_line(line: str) -> bool | None:
    """Channel state from one recorder log line: True surround, False stereo, None unknown.

    A named layout outranks the format default; a format without layout is left
    unknown except for DVB's two-channel formats (MP2/MP3/MPEG).
    """
    if _AUDIO_FORMAT_RE.search(line) is None and _CHANNEL_PAIR_RE.search(line) is None:
        return None
    if _EXPLICIT_STEREO_RE.search(line) is not None:
        return False
    if _EXPLICIT_SURROUND_RE.search(line) is not None:
        return True
    pair = _CHANNEL_PAIR_RE.search(line)
    if pair is not None:
        return (int(pair.group(1)) + int(pair.group(2))) > 2
    match = _AUDIO_FORMAT_RE.search(line)
    if match is not None and match.group(1).lower() in _ALWAYS_STEREO:
        return False
    return None


def _recording_elapsed_seconds_from_line(line: str, plain_start_seconds: int | None) -> int | None:
    """Seconds elapsed since recording start for one log line."""
    match = _SLASH_TIME_RE.search(line)
    if match is not None:
        hours, minutes, seconds = (int(part) for part in match.groups())
        return hours * 3600 + minutes * 60 + seconds

    match = _PLAIN_TIME_RE.search(line)
    if match is None:
        return None
    hours, minutes, seconds = (int(part) for part in match.groups())
    current = hours * 3600 + minutes * 60 + seconds
    if plain_start_seconds is None:
        return current
    elapsed = current - plain_start_seconds
    return elapsed + 86400 if elapsed < 0 else elapsed


def _recording_start_window_lines(lines: Sequence[str], max_seconds: int = 25) -> list[str]:
    """Lines from the first ``Start``/``Start Recording`` up to ``max_seconds``."""
    recording_started = False
    plain_start_seconds: int | None = None
    window: list[str] = []

    for line in lines:
        if not recording_started:
            if line.strip().endswith("Start") or "Start Recording" in line:
                recording_started = True
                match = _PLAIN_TIME_RE.search(line)
                if match is not None:
                    hours, minutes, seconds = (int(part) for part in match.groups())
                    plain_start_seconds = hours * 3600 + minutes * 60 + seconds
            continue

        elapsed = _recording_elapsed_seconds_from_line(line, plain_start_seconds)
        if elapsed is None:
            continue
        if elapsed > max_seconds:
            break
        window.append(line)

    return window


def is_multichannel_from_log(lines: Sequence[str], max_seconds: int = 25) -> bool:
    """Last AC3 state in the start window decides; whole log is the fallback."""
    last_state: bool | None = None
    for line in _recording_start_window_lines(lines, max_seconds=max_seconds):
        state = ac3_audio_state_from_line(line)
        if state is not None:
            last_state = state

    if last_state is None:
        for line in lines:
            state = ac3_audio_state_from_line(line)
            if state is not None:
                last_state = state

    return bool(last_state)
