"""Avior-Go naming vectors in the shared library (one implementation).

The Python service reimplements the naming and comparison rules of
`avior-go/media`. These vectors are the ones from `media_test.go` and
`year_test.go` that have a Python counterpart; the expected values are the
Go test expectations, not newly invented ones.
"""

from __future__ import annotations

import pytest

from movie_metadata.avior_naming import (
    avior_name_key,
    build_avior_output_name,
    duplicate_key,
    out_name,
    quality_suffix_for,
    vertical_resolution,
)
from movie_metadata.metadata import extract_txt_meta_year_and_countries


def _year(info: str) -> int | None:
    value, *_rest = extract_txt_meta_year_and_countries(
        [f"Info={info}"], strict=True, unmatched_container=None
    )
    return int(value) if value else None


@pytest.mark.parametrize(
    "name",
    [
        "aktiv und gesund - Faszientherapie - Poolkeime - Stand-up-Paddling",
        "aktiv und gesund   Faszientherapie   Poolkeime   Stand-up-Paddling",
        "aktiv und gesund _ Faszientherapie _ Poolkeime _ Stand-up-Paddling",
    ],
)
def test_duplicate_name_key_ignores_separators(name: str) -> None:
    """media_test.go TestDuplicateNameKey."""
    assert avior_name_key(name) == "aktivundgesundfaszientherapiepoolkeimestanduppaddling"


def test_duplicate_name_key_keeps_unicode_letters() -> None:
    """Go uses unicode.ToLower, not Unicode case folding: ß stays ß."""
    assert avior_name_key("Ä Ö Ü ß 2024") == "äöüß2024"
    assert avior_name_key("A/B") == avior_name_key("AB")


STRIP_PREFIXES = [
    r"terra\s*x\s*-\s*",
    r"42\s*-\s*die\s+antwort\s+auf\s+fast\s+alles",
    r"^erlebnis\s+erde\s*-?\s*",
    r"^abenteuer\s+wildnis\s*-?\s*",
    r"^heiter\s+bis\s+t[oö]dlich",
]


@pytest.mark.parametrize(
    ("with_prefix", "bare"),
    [
        ("Terra X - Die Reise zum Mars.mkv", "Die Reise zum Mars.mkv"),
        ("terra x - Der Mars.mkv", "Der Mars.mkv"),
        ("42 - Die Antwort auf fast alles - Schlaf.mkv", "Schlaf.mkv"),
        ("Erlebnis Erde - Wölfe.mkv", "Wölfe.mkv"),
        ("Erlebnis Erde Wölfe.mkv", "Wölfe.mkv"),
        ("Abenteuer Wildnis - Amazonas.mkv", "Amazonas.mkv"),
        ("Heiter bis tödlich - Nordisch herb.mkv", "Nordisch herb.mkv"),
    ],
)
def test_strip_prefixes_do_not_change_identity(with_prefix: str, bare: str) -> None:
    """media_test.go TestDuplicateKeyForStripsPrefixes."""
    assert duplicate_key(with_prefix, STRIP_PREFIXES) == duplicate_key(bare, STRIP_PREFIXES)


def test_mid_title_prefix_and_unrelated_titles_stay_distinct() -> None:
    assert duplicate_key("Die Terra X Story.mkv", STRIP_PREFIXES) != duplicate_key(
        "Story.mkv", STRIP_PREFIXES
    )
    assert duplicate_key("Terra X - Mars.mkv", STRIP_PREFIXES) != duplicate_key(
        "Erlebnis Erde - Venus.mkv", STRIP_PREFIXES
    )


@pytest.mark.parametrize(
    ("with_suffix", "bare"),
    [
        ("Basic Instinct LogMatchModule 2026-09-16 2106.mkv", "Basic Instinct.mkv"),
        ("Basic Instinct ErrorReplaceModule 2024-01-02 1504.mkv", "Basic Instinct.mkv"),
    ],
)
def test_module_suffix_does_not_hide_a_duplicate(with_suffix: str, bare: str) -> None:
    """media_test.go TestDuplicateKeyForStripsModuleSuffix."""
    patterns = [r"\s+logmatchmodule.*$", r"\s+errorreplacemodule.*$"]
    assert duplicate_key(with_suffix, patterns) == duplicate_key(bare, patterns)


def test_a_leading_module_word_is_not_a_suffix() -> None:
    patterns = [r"\s+logmatchmodule.*$", r"\s+errorreplacemodule.*$"]
    assert duplicate_key("LogMatchModule Story.mkv", patterns) != duplicate_key(
        "Story.mkv", patterns
    )


@pytest.mark.parametrize("suffix", ["720p, 5.1", "720p, STEREO", "5.1", "720p"])
def test_quality_suffix_does_not_hide_a_duplicate(suffix: str) -> None:
    """media_test.go TestDuplicateKeyForStripsQualitySuffix."""
    assert duplicate_key(f"Nur mit Euch! ({suffix}).mkv") == duplicate_key("Nur mit Euch!.mkv")


def test_a_year_suffix_is_part_of_the_identity() -> None:
    assert duplicate_key("Nur mit Euch! (2026).mkv") != duplicate_key("Nur mit Euch!.mkv")


def test_an_invalid_strip_pattern_does_not_disable_the_valid_one() -> None:
    """media_test.go TestDuplicateKeyForInvalidPatternIgnored."""
    patterns = [r"terra\s*x\s*-\s*", r"([unclosed"]
    assert duplicate_key("Terra X - Mars.mkv", patterns) == duplicate_key("Mars.mkv", patterns)


@pytest.mark.parametrize(
    ("name", "subtitle", "subtitle_excludes", "suffix", "expected"),
    [
        ("Der Schut", "Spielfilm, BRD/Frankreich/Italien 1964", (), "", "Der Schut - Spielfilm, BRD_Frankreich_Italien 1964"),
        ("Der Schut", "Spielfilm, BRD/Frankreich/Italien 1964", ("Spielfilm",), "720p, STEREO", "Der Schut (720p, STEREO)"),
        ("Elvis", "", (), "1080p, MULTI", "Elvis (1080p, MULTI)"),
        ("Little Big Man", "", (), "720p, 5.1", "Little Big Man (720p, 5.1)"),
    ],
)
def test_output_name_matches_avior_go(
    name: str,
    subtitle: str,
    subtitle_excludes: tuple[str, ...],
    suffix: str,
    expected: str,
) -> None:
    """media_test.go OutName vectors, including the uncertain-multichannel case."""
    built = build_avior_output_name(
        name, subtitle, subtitle_excludes=list(subtitle_excludes)
    )
    if suffix:
        built = f"{built} ({suffix})"
    assert built == expected


@pytest.mark.parametrize(
    ("info", "year"),
    [
        ("Spielfilm Deutschland 2024", 2024),
        ("Fernsehfilm Deutschland 2007", 2007),
        ("Spielfilm USA 2020", 2020),
        ("Melodram Südafrika/2011", 2011),
        ("Spielfilm Deutschland/Estland/Lettland 2024", 2024),
        ("Dokumentarfilm, Deutschland 2023", 2023),
        ("Spielfilm Deutschland 2017, ZDF", 2017),
        ("Ruhe in Frieden", None),
        ("1980er-Jahre", None),
        ("", None),
    ],
)
def test_info_line_year_matches_the_go_vectors(info: str, year: int | None) -> None:
    """media/year.go TestExtractYear; the shared library owns the parsing."""
    assert _year(info) == year


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("Ä Ö Ü ß 2024", "äöüß2024"),
        ("A/B", "ab"),
        ("İ", "i"),  # Go's per-rune ToLower, not Python's multi-char lower()
        ("ΟΣ", "οσ"),  # no context-sensitive final sigma
        ("²", ""),  # No is not unicode.IsDigit
        ("Ⅰ", ""),  # Nl is neither letter nor digit in Go
    ],
)
def test_avior_key_uses_go_rune_categories(value: str, expected: str) -> None:
    assert avior_name_key(value) == expected


def test_duplicate_key_removes_the_extension_after_the_last_separator() -> None:
    assert duplicate_key("dir.with.dot/Film (720p).mkv") == duplicate_key("dir.with.dot/Film.mkv")
    assert duplicate_key("C:\\dir.with.dot\\Film.mkv") == duplicate_key("C:\\dir.with.dot\\Film")


@pytest.mark.parametrize(
    ("name", "subtitle", "suffix", "expected"),
    [
        ("Der Schut", "Spielfilm, BRD/Frankreich/Italien 1964", "", "Der Schut - Spielfilm, BRD/Frankreich/Italien 1964"),
        ("Der Schut", "Spielfilm, BRD/Frankreich/Italien 1964", "720p, STEREO", "Der Schut - Spielfilm, BRD/Frankreich/Italien 1964 (720p, STEREO)"),
        ("Elvis", "", "1080p, MULTI", "Elvis (1080p, MULTI)"),
    ],
)
def test_out_name_appends_the_quality_suffix(
    name: str, subtitle: str, suffix: str, expected: str
) -> None:
    assert out_name(name, subtitle, quality_suffix=suffix) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [("1280x720", "720p"), ("1920x1080", "1080p"), ("720x576", "576p"), ("x720", "720p"), ("720", ""), ("", "")],
)
def test_vertical_resolution(value: str, expected: str) -> None:
    assert vertical_resolution(value) == expected


@pytest.mark.parametrize(
    ("resolution", "audio", "expected"),
    [
        ("1280x720", "STEREO", "720p, STEREO"),
        ("1920x1080", "5.1", "1080p, 5.1"),
        ("1280x720", "", "720p"),
        ("", "STEREO", "STEREO"),
    ],
)
def test_quality_suffix_for(resolution: str, audio: str, expected: str) -> None:
    assert quality_suffix_for(resolution, audio) == expected
