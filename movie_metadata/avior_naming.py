"""Avior-Go file-name formation and duplicate identity.

One implementation shared by all consumers. The key deliberately differs from
``text_utils.normalize_title``: there, spaces are kept for title similarity;
here, Go's ``DuplicateNameKey`` keeps only Unicode letters and digits.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from .text_utils import QUALITY_TAG_RE, strip_quality_tags

# The tier regex used by quality_tier_index in consumers; one source of truth.
QUALITY_TIER_PATTERN = QUALITY_TAG_RE.pattern

_QUALITY_SUFFIX_KEY = re.compile(
    r"\s+\((?:\d+p|stereo|5\.1)(?:,\s*(?:\d+p|stereo|5\.1))*\)$",
    re.IGNORECASE,
)


def avior_name_key(value: str) -> str:
    """Go's DuplicateNameKey: lowercase Unicode letters and digits only."""
    return "".join(character for character in value.lower() if character.isalnum())


def duplicate_key(name: str, patterns: Sequence[str] = ()) -> str:
    """Go's DuplicateKeyFor: drop extension and quality suffix, strip patterns, key."""
    stem = name.rsplit(".", 1)[0] if "." in name else name
    stem = _QUALITY_SUFFIX_KEY.sub("", stem)
    for pattern in patterns:
        try:
            stem = re.sub(pattern, "", stem, flags=re.IGNORECASE)
        except re.error:
            # Go treats an invalid configured pattern as a config bug; keep scanning.
            continue
    return avior_name_key(stem)


def _matching_terms(value: str, terms: Sequence[str]) -> list[str]:
    found = [term for term in terms if term and term in value]
    return sorted(found, key=lambda term: len(term.encode("utf-8")), reverse=True)


def _remove_illegal_chars(value: str) -> str:
    for character in "\\<>|":
        value = value.replace(character, " ")
    for character in ':?*"':
        value = value.replace(character, "")
    return value.replace("/", "_")


def clean_avior_name(name: str, name_excludes: Sequence[str] = ()) -> str:
    """Go's File.trimName for the Title side: longest include term cuts the prefix."""
    cleaned = name
    for term in _matching_terms(cleaned, name_excludes):
        index = cleaned.find(term)
        if index >= 0:
            cleaned = cleaned[index + len(term):].strip(" ")
    return _remove_illegal_chars(cleaned).strip(" ")


def clean_avior_subtitle(subtitle: str, subtitle_excludes: Sequence[str] = ()) -> str:
    """Go's File.trimName for the Info side: cut at the longest matching term."""
    cleaned = subtitle
    trimmed = False
    for term in _matching_terms(cleaned, subtitle_excludes):
        index = cleaned.find(term)
        if index >= 0:
            trimmed = True
            cleaned = cleaned[:index].strip(" ")
    if trimmed and cleaned.endswith("-"):
        cleaned = cleaned[:-1]
    return _remove_illegal_chars(cleaned).strip(" ")


def build_avior_output_name(
    name: str,
    subtitle: str,
    *,
    name_excludes: Sequence[str] = (),
    subtitle_excludes: Sequence[str] = (),
) -> str:
    """The name Avior-Go writes for a recording: Title [ - Info]."""
    cleaned_name = clean_avior_name(name, name_excludes)
    cleaned_subtitle = clean_avior_subtitle(subtitle, subtitle_excludes)
    if not cleaned_subtitle:
        return cleaned_name
    return f"{cleaned_name} - {cleaned_subtitle}"


def name_without_tier(name: str) -> str:
    """Name without Avior-Go's trailing quality tag, for marks shared by copies."""
    return strip_quality_tags(name)
