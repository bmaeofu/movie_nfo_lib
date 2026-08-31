"""Tests für die TMDb-Kandidaten-Suche und die Suchtitel-Logmeldungen."""
import movie_metadata.candidates as cand


def test_search_message_reports_already_known_duplicate(monkeypatch, capsys):
    # Erster Suchtitel liefert Kandidat id=1, zweiter denselben → 'bereits erfasst'.
    def fake_search(title, year=None):
        if title == "Erster":
            return [{"id": 1, "title": "Film", "original_title": "Film"}]
        if title == "Zweiter":
            return [{"id": 1, "title": "Film", "original_title": "Film"}]
        return []

    monkeypatch.setattr(cand, "search_tmdb_by_title", fake_search)

    result = cand.search_tmdb_candidates_for_titles(["Erster", "Zweiter"])
    captured = capsys.readouterr().out

    assert len(result) == 1
    assert "1 TMDb-Treffer 'Film', 1 neuer Kandidat" in captured
    assert "1 TMDb-Treffer 'Film', bereits als Kandidat erfasst (kein neuer)" in captured


def test_search_message_reports_zero_results(monkeypatch, capsys):
    def fake_search(title, year=None):
        return []

    monkeypatch.setattr(cand, "search_tmdb_by_title", fake_search)

    cand.search_tmdb_candidates_for_titles(["Nichts"])
    captured = capsys.readouterr().out

    assert "0 TMDb-Treffer (keine Ergebnisse)" in captured


def test_search_message_reports_partial_duplicates(monkeypatch, capsys):
    def fake_search(title, year=None):
        if title == "A":
            return [{"id": 1}, {"id": 2}]
        if title == "B":
            return [{"id": 1}, {"id": 3}]
        return []

    monkeypatch.setattr(cand, "search_tmdb_by_title", fake_search)

    cand.search_tmdb_candidates_for_titles(["A", "B"])
    captured = capsys.readouterr().out

    assert "1 neue Kandidaten (1 bereits erfasst)" in captured
