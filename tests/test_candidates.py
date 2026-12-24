"""Tests für die TMDb-Kandidaten-Suche und die Suchtitel-Logmeldungen."""
import movie_metadata.candidates as cand
from movie_metadata.config import RunConfig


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


def _run_relaxed_fallback(monkeypatch, *, threshold: float, plot_score: float):
    raw = [{
        "id": 1,
        "title": "Zzzzz",
        "original_title": "Zzzzz",
        "release_date": "2000-01-01",
        "media_type": "movie",
    }]
    fetch_calls = {"n": 0}
    monkeypatch.setattr(cand, "search_tmdb_candidates_for_titles", lambda *a, **k: [dict(raw[0])])

    def fake_fetch(*args, **kwargs):
        fetch_calls["n"] += 1
        return {"detail": {"title": "Zzzzz", "overview": "A plot description for the movie."}}

    monkeypatch.setattr(cand, "fetch_tmdb_bundle", fake_fetch)
    monkeypatch.setattr(cand, "build_nfo_root_from_tmdb_detail", lambda detail: object())
    monkeypatch.setattr(cand, "smart_compare_cached", lambda *a, **k: (plot_score, "explanation"))
    monkeypatch.setattr(
        cand,
        "compare_nfo_with_external",
        lambda *a, **k: (7.0, plot_score, 0, "llm", "ok"),
    )
    cfg = RunConfig(yearless_fallback=True, plot_llm_threshold=threshold)
    result, score = cand.find_matching_candidate_with_year_fallback(
        ["Alpha"],
        2000,
        "A sufficiently long plot description",
        0,
        None,
        None,
        min_plot_words=1,
        base_path="/tmp/Film",
        cfg=cfg,
    )
    return result, score, fetch_calls["n"]


def test_relaxed_fallback_uses_configured_plot_threshold(monkeypatch, capsys):
    # 0.79 is below the default 0.80 precheck; the candidate must not be
    # accepted early by the relaxed fallback.
    result_low, _, fetches_low = _run_relaxed_fallback(
        monkeypatch, threshold=0.80, plot_score=0.79
    )
    output_low = capsys.readouterr().out
    assert "threshold=0.80" in output_low
    assert fetches_low > 1  # no early accept from the relaxed precheck

    # Lowering the configured threshold lets the same score through early.
    result_ok, score_ok, fetches_ok = _run_relaxed_fallback(
        monkeypatch, threshold=0.70, plot_score=0.79
    )
    output_ok = capsys.readouterr().out
    assert "threshold=0.70" in output_ok
    assert result_ok is not None and score_ok == 7.0
    assert fetches_ok == 1
    assert result_low is None or result_low.get("id") == 1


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
