"""Avior-Go file-name formation and duplicate identity.

One implementation shared by all consumers. The key deliberately differs from
``text_utils.normalize_title``: there, spaces are kept for title similarity;
here, Go's ``DuplicateNameKey`` keeps only Unicode letters and digits.
"""

from __future__ import annotations

import re
import unicodedata

from .text_utils import QUALITY_TAG_RE, strip_quality_tags

# The tier regex used by quality_tier_index in consumers; one source of truth.
QUALITY_TIER_PATTERN = QUALITY_TAG_RE.pattern

_QUALITY_SUFFIX_KEY = re.compile(
    r"\s+\((?:\d+p|stereo|5\.1)(?:,\s*(?:\d+p|stereo|5\.1))*\)$",
    re.IGNORECASE,
)


_LETTER_CATEGORIES = {"Lu", "Ll", "Lt", "Lm", "Lo"}


def avior_name_key(value: str) -> str:
    """Go's DuplicateNameKey: per-rune lowercase letters and decimal digits.

    Python's ``str.isalnum`` also accepts numeric symbols such as '²' and
    roman numerals, and its whole-string ``lower`` has context rules (final
    sigma) Go does not use. Iterate one rune at a time instead.
    """
    key: list[str] = []
    for character in value:
        category = unicodedata.category(character)
        if category in _LETTER_CATEGORIES or category == "Nd":
            lowered = character.lower()
            # Go's unicode.ToLower is a single-rune mapping; 'İ' -> 'i'.
            key.append(lowered[0] if lowered else character)
    return "".join(key)


def duplicate_key(name: str, patterns: Sequence[str] = ()) -> str:
    """Go's DuplicateKeyFor: drop extension and quality suffix, strip patterns, key."""
    separator = max(name.rfind("/"), name.rfind("\\"))
    dot = name.rfind(".", separator + 1)
    stem = name[:dot] if dot >= 0 else name
    stem = _QUALITY_SUFFIX_KEY.sub("", stem)
    for pattern in patterns:
        try:
            stem = re.sub(pattern, "", stem, flags=re.IGNORECASE)
        except re.error:
            # Go logs and skips an invalid configured pattern; keep scanning.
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


def out_name(name: str, subtitle: str, quality_suffix: str = "") -> str:
    """Go's File.OutName: assemble already-trimmed fields and a quality suffix."""
    result = f"{name} - {subtitle}" if subtitle else name
    if quality_suffix:
        result += f" ({quality_suffix})"
    return result


def build_avior_output_name(
    name: str,
    subtitle: str,
    *,
    name_excludes: Sequence[str] = (),
    subtitle_excludes: Sequence[str] = (),
    quality_suffix: str = "",
) -> str:
    """Avior-Go's Output name: Title [ - Info] [ (quality suffix)]."""
    cleaned_name = clean_avior_name(name, name_excludes)
    cleaned_subtitle = clean_avior_subtitle(subtitle, subtitle_excludes)
    return out_name(cleaned_name, cleaned_subtitle, quality_suffix)


def name_without_tier(name: str) -> str:
    """Name without Avior-Go's trailing quality tag, for marks shared by copies."""
    return strip_quality_tags(name)


def vertical_resolution(value: str) -> str:
    """Go's VerticalResolution: '1280x720' -> '720p', 'x720' -> '720p'."""
    index = value.rfind("x")
    if index < 0 or index + 1 >= len(value):
        return ""
    height = value[index + 1 :].strip()
    return f"{height}p" if height else ""


def quality_suffix_for(resolution: str, audio_label: str) -> str:
    """Go's QualitySuffixFor from a resolution string and a normalized audio label."""
    parts = []
    if vertical := vertical_resolution(resolution):
        parts.append(vertical)
    if audio_label:
        parts.append(audio_label)
    return ", ".join(parts)
