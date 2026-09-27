"""Tests für die automatische Token-Erhöhung in `run_llm_with_retries`.

Regression: Bei abgeschnittener Antwort muss das Token-Budget schrittweise
steigen, bis die Antwort vollständig ist oder die Eskalationsgrenze erreicht ist.
Früher basierte das Wachstum auf `usage.total_tokens` (Prompt + Completion): bei
langen Prompts sprang es sofort auf den Cap und ein Retry entfiel.
"""
import pytest

from movie_metadata import llm
from movie_metadata.config import RunConfig


@pytest.fixture(autouse=True)
def _kein_instanz_probe(monkeypatch):
    """Keine echten HTTP-Probes: der Wrapper fragt vor jedem Call die Instanz ab."""
    monkeypatch.setattr(llm, "get_client_for_call", lambda model=None, timeout=None: (None, "test-instanz"))


def _fake_llm(script):
    """Liefert (content, finish_reason, tokens_used, elapsed, model); zeichnet max_tokens auf."""
    calls: list[int] = []

    def fake_run_llm(model, system_prompt, prompt, max_tokens=400):
        calls.append(max_tokens)
        finish = script[min(len(calls) - 1, len(script) - 1)]
        # Gesamttokens inkl. Prompt (wie die echte API): Prompt 1500 + Completion
        return "Score: 0.8", finish, 1500 + max_tokens, 0.01, model

    return fake_run_llm, calls


def test_truncated_response_increases_tokens_stepwise(monkeypatch):
    fake, calls = _fake_llm(["length", "length", "stop"])
    monkeypatch.setattr(llm, "run_llm", fake)

    raw, finish, used = llm.run_llm_with_retries(
        "model-x", "sys", "prompt", step=100, max_tokens_cap=1000, cfg=RunConfig(max_tokens_deep=100)
    )

    assert finish == "stop"
    assert calls == [100, 200, 300]


def test_escalation_stops_at_cap(monkeypatch):
    fake, calls = _fake_llm(["length"])  # nie vollständig
    monkeypatch.setattr(llm, "run_llm", fake)

    raw, finish, used = llm.run_llm_with_retries(
        "model-x", "sys", "prompt", step=100, max_tokens_cap=400, cfg=RunConfig(max_tokens_deep=100)
    )

    assert finish == "length"
    assert calls == [100, 200, 300, 400]
    assert calls[-1] == 400


def test_long_prompt_no_longer_jumps_to_cap_immediately(monkeypatch):
    """Langer Prompt (Gesamttokens 1500+) darf die Eskalation nicht überspringen."""
    fake, calls = _fake_llm(["length", "stop"])
    monkeypatch.setattr(llm, "run_llm", fake)

    llm.run_llm_with_retries(
        "model-x", "sys", "langer prompt", step=100, max_tokens_cap=1000, cfg=RunConfig(max_tokens_deep=100)
    )

    assert calls == [100, 200]


def test_grown_budget_is_written_back_to_cfg(monkeypatch):
    fake, calls = _fake_llm(["length", "stop"])
    monkeypatch.setattr(llm, "run_llm", fake)
    cfg = RunConfig(max_tokens_deep=100)

    llm.run_llm_with_retries("model-x", "sys", "prompt", step=100, max_tokens_cap=1000, cfg=cfg)

    assert cfg.max_tokens_deep == 200


@pytest.mark.parametrize(("start", "erwarteter_cap"), [(100, 1000), (1500, 3000)])
def test_smart_compare_cap_always_above_start(monkeypatch, start, erwarteter_cap):
    """Ohne Luft nach oben (Start >= Cap) entfällt der Retry komplett."""
    cfg = RunConfig(max_tokens_deep=start)
    gesehen: dict[str, object] = {}

    def fake_retries(model, system_prompt, prompt, step=100, max_tokens_cap=2000, cfg=None):
        gesehen["cap"] = max_tokens_cap
        return "Score: 0.8", "stop", 100

    monkeypatch.setattr(llm, "run_llm_with_retries", fake_retries)

    llm.smart_compare(
        "Ein ausreichend langer NFO-Text mit genug Woertern fuer die Pruefung hier",
        "Ein ausreichend langer TXT-Text mit genug Woertern fuer die Pruefung hier",
        cfg,
    )

    assert gesehen["cap"] == erwarteter_cap
    assert gesehen["cap"] > start


def test_smart_compare_cached_reuses_result_and_calls_llm_once(monkeypatch):
    """Regression: smart_compare_cached() muss den Cache-Key korrekt bilden."""
    aufrufe: list[int] = []

    def fake_run_llm(model, system_prompt, prompt, max_tokens=400):
        aufrufe.append(max_tokens)
        return "Score: 0.75\nExplanation: gleich", "stop", 120, 0.01, model

    monkeypatch.setattr(llm, "run_llm", fake_run_llm)
    monkeypatch.setattr(llm, "SMART_COMPARE_CACHE", {})
    cfg = RunConfig(max_tokens_deep=100)

    erst = llm.smart_compare_cached("Italien im siebzehnten Jahrhundert: Hinter den Mauern des Klosters versetzt die Novizin alle in Erstaunen", "Eine junge Frau tritt in ein Kloster ein und erregt mit ihren Visionen grosses Aufsehen", cfg)
    zweitens = llm.smart_compare_cached("Italien im siebzehnten Jahrhundert: Hinter den Mauern des Klosters versetzt die Novizin alle in Erstaunen", "Eine junge Frau tritt in ein Kloster ein und erregt mit ihren Visionen grosses Aufsehen", cfg)

    assert erst == zweitens
    assert erst[0] == 0.75
    assert len(aufrufe) == 1          # zweiter Aufruf kommt aus dem Cache
