"""Tests für die zentrale Qualitäts-Tag-Regel (Record-/Encoder-Klammern).

`(HD)`, `(SD)`, `(UHD)`, `(4K)`, `(1080p)`, `(720i, ac3)` sind keine Titelbestandteile
und dürfen weder Suchtitel noch Originaltitel werden.
"""
import pytest

from movie_metadata.text_utils import (
    is_quality_tag,
    original_title_from_brackets,
    strip_quality_tags,
)


@pytest.mark.parametrize(
    ("name", "erwartet"),
    [
        ("Film (1999) (1080p)", "Film (1999)"),
        ("Film (HD)", "Film"),
        ("Film (SD)", "Film"),
        ("Film (UHD)", "Film"),
        ("Film (4K)", "Film"),
        ("Film (720i)", "Film"),
        ("Film (HD, ac3)", "Film"),
        ("Film (1080p, deu)", "Film"),
        ("Film (1999) (HD) (1080p)", "Film (1999)"),
        ("Film (1999)", "Film (1999)"),
        ("Der Duft der grünen Papaya (Mùi du du xanh) (1993)", "Der Duft der grünen Papaya (Mùi du du xanh) (1993)"),
        ("Ohne Klammer", "Ohne Klammer"),
        (None, ""),
        ("", ""),
    ],
)
def test_strip_quality_tags(name, erwartet):
    assert strip_quality_tags(name) == erwartet


@pytest.mark.parametrize(
    ("value", "erwartet"),
    [
        ("HD", True), ("hd", True), ("SD", True), ("UHD", True), ("4K", True),
        ("1080p", True), ("720i", True), ("1080p, ac3", True), ("HD, deu ac3", True),
        ("Mùi du du xanh", False), ("1993", False), ("", False), (None, False),
        ("Making of", False),
    ],
)
def test_is_quality_tag(value, erwartet):
    assert is_quality_tag(value) is erwartet


def test_original_title_from_brackets_skips_year_and_quality_tags():
    assert original_title_from_brackets("Film (1080p) (Mùi du du xanh)") == "Mùi du du xanh"
    assert original_title_from_brackets("Film (1993)") is None
    assert original_title_from_brackets("Film (HD) (4K)") is None
    assert original_title_from_brackets("Film") is None
    assert original_title_from_brackets(None) is None
