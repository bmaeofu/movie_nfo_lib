"""One NFO rating lookup for every consumer, with None for missing values."""

from __future__ import annotations

from movie_metadata.nfo_xml import ratings_map


def test_ratings_map_keeps_both_sources_with_votes(tmp_path) -> None:
    nfo = tmp_path / "film.nfo"
    nfo.write_text(
        "<movie><ratings>"
        "<rating name='imdb'><value>7.1</value><votes>10</votes></rating>"
        "<rating name='imdb'><value>8.2</value><votes>100</votes></rating>"
        "<rating name='themoviedb'><value>6.5</value><votes>5</votes></rating>"
        "</ratings></movie>",
        encoding="utf-8",
    )
    assert ratings_map(nfo) == {
        "imdb_rating": 8.2,
        "imdb_votes": 100,
        "tmdb_rating": 6.5,
        "tmdb_votes": 5,
    }


def test_ratings_map_has_nulls_for_missing_entries_and_file(tmp_path) -> None:
    empty = {"imdb_rating": None, "imdb_votes": None, "tmdb_rating": None, "tmdb_votes": None}
    nfo = tmp_path / "film.nfo"
    nfo.write_text("<movie><ratings/></movie>", encoding="utf-8")
    assert ratings_map(nfo) == empty
    assert ratings_map(tmp_path / "absent.nfo") == empty
