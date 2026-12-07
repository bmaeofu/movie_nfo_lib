"""Series + episode name as one work identity.

Episode numbers are not identity: the same episode is numbered absolutely
(11_39), as a season pair (S01_E11) or not at all after deduplication. The
sidecar's Series field and its Info (episode name) are the stable pair. The
keep lists in ``episode_keywords.yaml`` come from avior-dedup: a series with
generic episode names must keep its number or different episodes collapse.
"""

from __future__ import annotations

import re
from importlib.resources import files

import yaml

_KEEP: dict[str, list[str]] = yaml.safe_load(
    files("movie_metadata").joinpath("episode_keywords.yaml").read_text(encoding="utf-8")
)

# The token grammar of avior-dedup/dedup/normalize.py, with remove_episode_nos.
_EP_TOKEN = (
    r"(?:\d{1,3}(?:\s*(?:[+\-/_]|und|&)\s*\d{1,4})*"
    r"|[sS]\d{1,2}\s*[ _\-]?\s*[eE]?\d{1,2})"
)
_EPISODE_RE = re.compile(r"\(\s*(" + _EP_TOKEN + r")\s*\)(?=.*\S)")
_STAFFEL_RE = re.compile(
    r"\(\s*staffel\s*(\d{1,3})\s*,?\s*folge\s*(\d{1,3})\s*\)", re.IGNORECASE
)


def work_identity(series: str, info: str = "") -> str:
    """Series and episode name, with redundant episode numbers removed.

    A series on the keep list, an episode name on the keyword list or a
    multi-part year keeps its number; there is no unique episode name to fall
    back to in those cases.
    """
    source = f"{series.strip()} - {info.strip()}".strip(" -") if info else series.strip()
    folded = source.casefold()
    if any(term.casefold() in folded for term in _KEEP.get("series_keep_episode_nos", ())):
        return source
    if any(term.casefold() in folded for term in _KEEP.get("episode_keep_keywords", ())):
        return source
    if any(term in source for term in _KEEP.get("episode_keep_keywords_years", ())):
        return source

    source = _STAFFEL_RE.sub(
        lambda match: f"(s{int(match.group(1)):02d}e{int(match.group(2)):02d})", source
    )
    source = _EPISODE_RE.sub("", source)
    source = re.sub(r"\s{2,}", " ", source).strip(" -")
    return source
