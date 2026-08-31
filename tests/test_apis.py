"""Tests für die OMDb-API-Funktionen (inkl. Titel+Jahr-Fallback)."""
import movie_metadata.apis as apis


def test_fetch_omdb_by_title_year_returns_id_and_rating(monkeypatch):
    def fake_get(url, params=None, timeout=None):
        class R:
            def json(self):
                return {
                    "Response": "True",
                    "Title": "Colomba",
                    "imdbID": "tt0443955",
                    "imdbRating": "7.1",
                    "imdbVotes": "48",
                    "Plot": "Ein Plot.",
                }
        return R()

    monkeypatch.setattr(apis.requests, "get", fake_get)
    result = apis.fetch_omdb_by_title_year("Colomba", "2005")

    assert result["imdb_id"] == "tt0443955"
    assert result["imdb_rating"] == 7.1
    assert result["imdb_votes"] == 48


def test_fetch_omdb_by_title_year_not_found(monkeypatch):
    def fake_get(url, params=None, timeout=None):
        class R:
            def json(self):
                return {"Response": "False", "Error": "Movie not found!"}
        return R()

    monkeypatch.setattr(apis.requests, "get", fake_get)
    assert apis.fetch_omdb_by_title_year("Moolaadé", "2004") is None


def test_fetch_omdb_by_title_year_empty_title():
    assert apis.fetch_omdb_by_title_year("", None) is None
