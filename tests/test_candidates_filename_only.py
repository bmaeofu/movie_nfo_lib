"""Tests für den Nur-Dateiname-Modus des Matchers.

Ohne `.txt`/`.log` fehlt der Score-Bewertung die Vergleichsbasis; dann gewinnt der
nächstliegende TMDb-Treffer (Jahr filtert, Titelähnlichkeit entscheidet).
"""
import xml.etree.ElementTree as ET

import pytest

from movie_metadata import candidates as cand


def _cand(movie_id: int, title: str, year: int, original: str | None = None) -> dict:
    return {
        "id": movie_id,
        "title": title,
        "original_title": original or title,
        "release_date": f"{year}-01-01",
        "media_type": "movie",
    }


def _pool(monkeypatch, pool: list[dict]) -> None:
    monkeypatch.setattr(cand, "search_tmdb_candidates_for_titles", lambda *a, **k: pool)


def _forbid_scoring(monkeypatch) -> None:
    def boom(*_args, **_kwargs):
        raise AssertionError("Score-Bewertung darf im Nur-Dateiname-Modus nicht laufen")

    monkeypatch.setattr(cand, "fetch_tmdb_bundle", boom)
    monkeypatch.setattr(cand, "compare_nfo_with_external", boom)


def _match(titles, year, filename_only=True):
    return cand.find_matching_candidate_single_query(
        titles, year, None, None, None, base_path="dummy", filename_only=filename_only,
    )


def test_filename_only_prefers_closest_title_within_year_window(monkeypatch):
    _pool(monkeypatch, [
        _cand(1, "Dogma 2", 2001),
        _cand(2, "Dogma", 1999),
        _cand(3, "Dogma", 2005),
    ])
    _forbid_scoring(monkeypatch)

    best, score = _match(["Dogma"], 1999)

    assert best["id"] == 2
    assert score == pytest.approx(1.0)


def test_filename_only_uses_original_title_from_brackets(monkeypatch):
    _pool(monkeypatch, [
        _cand(5, "Scent of Green Papaya", 1993, original="Mùi đu đủ xanh"),
        _cand(6, "Green Papaya", 1993),
    ])
    _forbid_scoring(monkeypatch)

    best, _score = _match(["Der Duft der grünen Papaya", "Mùi du du xanh"], 1993)

    assert best["id"] == 5


def test_filename_only_outside_year_window_falls_back_to_closest(monkeypatch):
    _pool(monkeypatch, [_cand(2, "Dogma", 1999), _cand(4, "Dogma", 2020)])
    _forbid_scoring(monkeypatch)

    best, _score = _match(["Dogma"], 2010)

    # Kein Kandidat in 2010±2 → nächstliegender Titel, Gleichstand → TMDb-Reihenfolge.
    assert best["id"] == 2


def test_filename_only_without_year_picks_closest_title(monkeypatch):
    _pool(monkeypatch, [_cand(7, "Etwas anderes", 2001), _cand(8, "Dogma", 1999)])
    _forbid_scoring(monkeypatch)

    best, _score = _match(["Dogma"], None)

    assert best["id"] == 8


def test_score_path_unchanged_without_filename_only(monkeypatch):
    _pool(monkeypatch, [_cand(9, "Dogma", 1999)])
    monkeypatch.setattr(cand, "fetch_tmdb_bundle", lambda *a, **k: {"detail": {"runtime": 130}})
    monkeypatch.setattr(
        cand, "build_nfo_root_from_tmdb_detail", lambda _detail: ET.fromstring("<movie />")
    )
    monkeypatch.setattr(cand, "compare_nfo_with_external", lambda *a, **k: (99.0, 0.0, None, "ok", ""))

    best, score = _match(["Dogma"], 1999, filename_only=False)

    assert best["id"] == 9
    assert score == pytest.approx(99.0)


def test_candidate_listing_shows_accepted_candidates(monkeypatch, capsys):
    """Im Log muss sichtbar sein, WELCHE Kandidaten im Jahresfenster liegen."""
    _pool(monkeypatch, [
        _cand(1, "Dogma", 1999),
        _cand(2, "Dogma", 2000),
        _cand(3, "Dogma 2", 2001),
        _cand(4, "Ganz anderer Film", 1950),
    ])
    _forbid_scoring(monkeypatch)

    _match(["Dogma"], 2000)

    out = capsys.readouterr().out
    assert "3 Kandidaten innerhalb txt_year±2: " in out
    assert "'Dogma' (1999, id=1)" in out
    assert "'Dogma' (2000, id=2)" in out
    assert "'Dogma 2' (2001, id=3)" in out
    listing = next(line for line in out.splitlines() if "Kandidaten innerhalb txt_year" in line)
    assert "1950" not in listing


def test_filename_only_logs_selection_pool(monkeypatch, capsys):
    _pool(monkeypatch, [_cand(1, "Dogma", 1999), _cand(2, "Dogma", 2000)])
    _forbid_scoring(monkeypatch)

    _match(["Dogma"], 1999)

    out = capsys.readouterr().out
    assert "Auswahl aus 2 Kandidaten: 'Dogma' (1999, id=1), 'Dogma' (2000, id=2)" in out


def test_candidate_listing_is_capped(monkeypatch, capsys):
    _pool(monkeypatch, [_cand(i, "Dogma", 2000) for i in range(1, 15)])
    _forbid_scoring(monkeypatch)

    _match(["Dogma"], 2000)

    assert "… (+4 weitere)" in capsys.readouterr().out
