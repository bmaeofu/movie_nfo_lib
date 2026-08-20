"""Unit tests for movie_metadata.text_utils."""
import os
import tempfile
import pytest
from movie_metadata.text_utils import (
    read_text, has_min_words, normalize_title, similarity,
    parse_runtime, extract_description, add_title_candidate, add_title_candidate_variants,
)


class TestReadText:
    def test_utf8_file(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as f:
            f.write("Hello World")
            path = f.name
        try:
            result = read_text(path)
            assert result == ["Hello World"]
        finally:
            os.unlink(path)

    def test_encoding_fallback(self):
        with tempfile.NamedTemporaryFile(mode="wb", suffix=".txt", delete=False) as f:
            f.write("München".encode("cp1252"))
            path = f.name
        try:
            result = read_text(path)
            assert "München" in result[0]
        finally:
            os.unlink(path)

    def test_missing_file_raises(self):
        with pytest.raises(FileNotFoundError):
            read_text("/nonexistent/path.txt")


class TestHasMinWords:
    def test_enough_words(self):
        assert has_min_words("one two three four five six seven eight nine ten eleven", 10) is True

    def test_too_few_words(self):
        assert has_min_words("one two three", 10) is False

    def test_empty(self):
        assert has_min_words("", 5) is False

    def test_none(self):
        assert has_min_words(None, 5) is False

    def test_exact_boundary(self):
        assert has_min_words("a b c d e f g h i j", 10) is True


class TestNormalizeTitle:
    def test_lowercase(self):
        assert normalize_title("HELLO") == "hello"

    def test_strip_punctuation(self):
        result = normalize_title("  hello, world!  ")
        assert result == "hello world"

    def test_empty(self):
        assert normalize_title("") == ""

    def test_none(self):
        assert normalize_title(None) == ""


class TestSimilarity:
    def test_identical(self):
        assert similarity("hello", "hello") == 1.0

    def test_different(self):
        assert similarity("hello", "world") < 0.5

    def test_none_input(self):
        assert similarity(None, "hello") == 0


class TestParseRuntime:
    def test_standard(self):
        assert parse_runtime("01:30") == 90

    def test_zero(self):
        assert parse_runtime("00:00") == 0

    def test_invalid(self):
        assert parse_runtime("abc") is None


class TestExtractDescription:
    def test_strips_prefix(self):
        result = extract_description("Info=Plot text")
        assert result == "Plot text"

    def test_no_equals(self):
        assert extract_description("Just plot") == "Just plot"

    def test_empty(self):
        assert extract_description("") == ""

    def test_strips_bracket(self):
        result = extract_description("Info=Plot [more info]")
        assert "[more info]" not in result


class TestAddTitleCandidate:
    def test_add_new(self):
        candidates = []
        add_title_candidate(candidates, "test")
        assert candidates == ["test"]

    def test_no_duplicate(self):
        candidates = ["test"]
        add_title_candidate(candidates, "test")
        assert len(candidates) == 1

    def test_none_ignored(self):
        candidates = []
        add_title_candidate(candidates, None)
        assert candidates == []

    def test_whitespace_stripped(self):
        candidates = []
        add_title_candidate(candidates, "  hello  ")
        assert candidates == ["hello"]


class TestAddTitleCandidateVariants:
    def test_colon_rest_added(self):
        # 'Karl Ploberger: Der Frühling ist wieder da' → Teil nach dem Doppelpunkt
        # wird als zusätzlicher Suchtitel aufgenommen.
        candidates = []
        add_title_candidate_variants(candidates, "Karl Ploberger: Der Frühling ist wieder da")
        assert "Der Frühling ist wieder da" in candidates

    def test_no_colon_no_rest(self):
        candidates = []
        add_title_candidate_variants(candidates, "Ein Film ohne Doppelpunkt")
        assert all(":" not in c for c in candidates)

    def test_generic_hyphen_part_excluded(self):
        # 'Der Film' als generischer Untertitel-Füller ergibt keinen Sinn als Suchtitel.
        candidates = []
        add_title_candidate_variants(candidates, "Anna und die wilde Hilde - Der Film")
        assert "Der Film" not in candidates

    def test_meaningful_hyphen_part_kept(self):
        candidates = []
        add_title_candidate_variants(candidates, "Flug in die Nacht - Das Unglück von Überlingen")
        assert "Das Unglück von Überlingen" in candidates
