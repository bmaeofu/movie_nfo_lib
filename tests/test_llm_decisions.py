"""Provider configuration, Decisions responses and fallback behavior."""

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from threading import Event
from types import SimpleNamespace

import pytest

from movie_metadata import llm
from movie_metadata import llm_provider
from movie_metadata.llm_provider import load_configured_endpoints


def _env(**extra):
    return {
        "LLM_DECISION_BASE_URL": "https://generativelanguage.googleapis.com/v1beta",
        "LLM_DECISION_MODEL": "gemini-decision-2",
        "LLM_DECISION_API": "decisions",
        "LLM_DECISION_API_KEY": "primary-secret",
        **extra,
    }


def _configure(monkeypatch, endpoints):
    for index, key in enumerate((llm.PREFERRED, llm.FALLBACK)):
        if index < len(endpoints):
            endpoint = endpoints[index]
            info = {
                "base_url": endpoint.base_url,
                "model": endpoint.model,
                "endpoint": endpoint,
                "client": endpoint,
            }
        else:
            info = {"base_url": "", "model": None, "client": None, "disabled": True}
        monkeypatch.setitem(llm.CLIENTS, key, info)
    monkeypatch.setattr(llm, "active_client_key", None)
    monkeypatch.setattr(llm, "_active_client_model", None)
    monkeypatch.setattr(llm, "SMART_COMPARE_CACHE", {})


def _response(status, payload=None, headers=None):
    return SimpleNamespace(
        status_code=status, ok=200 <= status < 300,
        headers=headers or {}, json=lambda: payload,
    )


def _answer(probability):
    return {
        "answers": {"same_movie": {"type": "noul", "noul": probability}},
        "usage": {"total_tokens": 110},
    }


_PLOT = "An ambitious scientist builds a time machine to save her family from disaster."


def _decision_pair(monkeypatch, **extra):
    endpoints = load_configured_endpoints(_env(
        LLM_DECISION_FALLBACK_API="decisions",
        LLM_DECISION_FALLBACK_BASE_URL="https://example.test/v1beta",
        LLM_DECISION_FALLBACK_MODEL="gemini-decision-1",
        LLM_DECISION_FALLBACK_API_KEY="fallback-secret",
        **extra,
    ))
    monkeypatch.setattr(llm, "CLIENTS", {})
    _configure(monkeypatch, endpoints)
    monkeypatch.setattr(llm, "DEEPMODEL", endpoints[0].model)
    monkeypatch.setenv("LLM_DECISION_INDEPENDENT_QUOTAS", "1")
    return endpoints


@pytest.mark.parametrize("suffix", ["/v1", "/v1/systemone"])
def test_protocol_systemone_standalone_rotates_keys_and_counts_usage(
    monkeypatch, decision_clock, capsys, suffix,
):
    endpoint, = load_configured_endpoints(_env(
        LLM_DECISION_API="systemone",
        LLM_DECISION_BASE_URL="https://inference.example.test" + suffix,
        LLM_DECISION_MODEL="custom/plot-v3",
        LLM_DECISION_API_KEY_1="second-secret",
    ))
    calls = []

    def post(url, json, headers, timeout, allow_redirects):
        assert allow_redirects is False
        calls.append((url, json, headers, decision_clock["now"]))
        if len(calls) == 1:
            return _response(429, headers={"Retry-After": "60"})
        return _response(200, {
            "answers": {"same_movie": {"type": "noul", "noul": 0.91}},
            "usage": {"input_tokens": 23, "output_tokens": 7},
        })

    monkeypatch.setattr(llm.requests, "post", post)
    result = endpoint.decisions("private-plots")
    assert result.usage.total_tokens == 30
    assert "Score: 0.91" in result.choices[0].message.content
    assert [headers for _, _, headers, _ in calls] == [
        {"Authorization": "Bearer primary-secret"}, {"Authorization": "Bearer second-secret"},
    ]
    for url, body, _, now in calls:
        assert now == 0
        assert url == "https://inference.example.test/v1/systemone"
        assert set(body) == {"model", "state", "questions"}
        assert body["model"] == "custom/plot-v3"
        assert body["state"] == "private-plots"
        assert body["questions"]["same_movie"]["type"] == "noul"
    captured = capsys.readouterr()
    diagnostics = captured.out + captured.err + repr(endpoint)
    assert "secret" not in diagnostics and "private-plots" not in diagnostics


def test_protocol_batch_translates_criteria_without_mutating_shared_questions(monkeypatch):
    primary, fallback = load_configured_endpoints(_env(
        LLM_DECISION_API="systemone",
        LLM_DECISION_BASE_URL="https://one.example.test/v1",
        LLM_DECISION_AUTH="x-api-key",
        LLM_DECISION_FALLBACK_API="decisions",
        LLM_DECISION_FALLBACK_BASE_URL="https://two.example.test/v1beta",
        LLM_DECISION_FALLBACK_MODEL="other-model",
        LLM_DECISION_FALLBACK_API_KEY="fallback-secret",
        LLM_DECISION_FALLBACK_AUTH="bearer",
    ))
    questions = {
        "fits": {
            "type": "noul", "instructions": "private-question",
            "criteria": {"true_description": "matches", "false_description": "unrelated"},
        },
        "other": {"type": "noul", "instructions": "another question"},
    }
    original = deepcopy(questions)
    answers = {"fits": {"type": "noul", "noul": 0.91}, "other": {"type": "noul", "noul": 0.12}}
    calls = []
    lines = []

    def post(url, json, headers, timeout, allow_redirects):
        assert allow_redirects is False
        calls.append((deepcopy(json), headers))
        return _response(200, {"answers": answers, "usage": {"input_tokens": 11, "output_tokens": 2}})

    monkeypatch.setattr(llm.requests, "post", post)
    assert primary.decisions_batch("private-state", questions, log=lines.append) == answers
    assert questions == original
    translated = deepcopy(original)
    translated["fits"]["criteria"] = {"true": "matches", "false": "unrelated"}
    assert calls[0] == (
        {"model": primary.model, "state": "private-state", "questions": translated},
        {"x-api-key": "primary-secret"},
    )
    assert any("Token=13 (gemeldet)" in line for line in lines)
    assert fallback.decisions_batch("private-state", questions, log=lines.append) == answers
    assert calls[1] == (
        {"model": fallback.model, "input": "private-state", "questions": original},
        {"Authorization": "Bearer fallback-secret"},
    )
    assert "secret" not in repr(lines) and "private-" not in repr(lines)


@pytest.mark.parametrize("systemone_first", [False, True])
@pytest.mark.parametrize("failure", ["preflight", "runtime", "independent"])
def test_protocol_mixed_plot_fallback(monkeypatch, systemone_first, failure):
    systemone = ("systemone", "https://one.example.test/v1", "plot-a", "state")
    decisions = ("decisions", "https://two.example.test/v1beta", "plot-b", "input")
    first, second = (systemone, decisions) if systemone_first else (decisions, systemone)
    endpoints = load_configured_endpoints(_env(
        LLM_DECISION_API=first[0], LLM_DECISION_BASE_URL=first[1], LLM_DECISION_MODEL=first[2],
        LLM_DECISION_FALLBACK_API=second[0], LLM_DECISION_FALLBACK_BASE_URL=second[1],
        LLM_DECISION_FALLBACK_MODEL=second[2], LLM_DECISION_FALLBACK_API_KEY="fallback-secret",
    ))
    monkeypatch.setattr(llm, "CLIENTS", {})
    _configure(monkeypatch, endpoints)
    monkeypatch.setattr(llm, "DEEPMODEL", first[2])
    monkeypatch.setenv("LLM_DECISION_INDEPENDENT_QUOTAS", "1" if failure == "independent" else "0")
    calls = []

    def post(url, json, headers, timeout, allow_redirects):
        assert allow_redirects is False
        calls.append((url, json, headers))
        if len(calls) == (1 if failure == "preflight" else 2):
            return _response(503)
        return _response(200, _answer(0.91))

    monkeypatch.setattr(llm.requests, "post", post)
    assert llm.independent_decisions_enabled() == (failure == "independent")
    expected = llm.FALLBACK if failure == "preflight" else llm.PREFERRED
    assert llm.ensure_llm_preflight(first[2]) == expected
    assert llm.smart_compare_cached(_PLOT, _PLOT)[0] == 0.91
    assert llm.comparison_client_key() == llm.FALLBACK
    assert llm.smart_compare_cached(_PLOT + " Again.", _PLOT)[0] == 0.91
    routes = [first, second if failure == "preflight" else first, second,
              first if failure == "independent" else second]
    assert len(calls) == len(routes)
    for index, ((url, body, headers), route) in enumerate(zip(calls, routes)):
        api, base, model, field = route
        key = "primary-secret" if route == first else "fallback-secret"
        assert url == f"{base}/{api}"
        assert headers == ({"Authorization": f"Bearer {key}"} if api == "systemone"
                           else {"x-goog-api-key": key})
        assert set(body) == {"model", field, "questions"}
        assert body["model"] == model
        assert body["questions"]["same_movie"]["type"] == "noul"
        if index == 0 or (index == 1 and failure == "preflight"):
            assert body[field] == "preflight"
        else:
            assert _PLOT in body[field]


def test_protocol_systemone_explicit_google_header(monkeypatch):
    endpoint, = load_configured_endpoints(_env(
        LLM_DECISION_API="systemone", LLM_DECISION_BASE_URL="https://example.test/v1",
        LLM_DECISION_AUTH="x-goog-api-key",
    ))
    calls = []

    def post(url, json, headers, timeout, allow_redirects):
        assert allow_redirects is False
        calls.append((url, headers))
        return _response(200, _answer(0.91))

    monkeypatch.setattr(llm.requests, "post", post)
    endpoint.decisions("plots")
    assert calls == [("https://example.test/v1/systemone", {"x-goog-api-key": "primary-secret"})]


@pytest.mark.parametrize("prefix", ["", "FALLBACK_"])
@pytest.mark.parametrize("invalid, message", [
    ({"API": "systemone", "BASE_URL": "http://example.test/v1"}, "HTTPS"),
    ({"API": "decisions", "AUTH": "unknown-secret"}, "AUTH"),
])
def test_protocol_rejects_unsafe_configuration(prefix, invalid, message):
    settings = {"BASE_URL": "https://example.test/v1", "MODEL": "custom", "API_KEY": "key-secret",
                **invalid}
    env = _env(**{f"LLM_DECISION_{prefix}{key}": value for key, value in settings.items()})
    if prefix:
        errors = []
        endpoints = load_configured_endpoints(env, on_error=lambda role, reason: errors.append((role, reason)))
        assert [endpoint.model for endpoint in endpoints] == ["gemini-decision-2"]
        assert errors[0][0] == "fallback" and message in errors[0][1]
        assert "secret" not in repr(errors)
    else:
        with pytest.raises(ValueError, match=message) as exc:
            load_configured_endpoints(env)
        assert "secret" not in str(exc.value)


@pytest.mark.parametrize("flag", ["1", " true ", "YES", "On"])
def test_independent_quotas_require_two_decisions_endpoints(monkeypatch, flag):
    primary, secondary = _decision_pair(monkeypatch)
    monkeypatch.setenv("LLM_DECISION_INDEPENDENT_QUOTAS", flag)
    assert llm.independent_decisions_enabled()
    secondary.api = "openai"
    assert not llm.independent_decisions_enabled()
    _configure(monkeypatch, [primary])
    assert not llm.independent_decisions_enabled()


@pytest.mark.parametrize("enabled", [True, False])
def test_runtime_fallback_sticks_only_by_default(monkeypatch, enabled):
    primary, secondary = _decision_pair(monkeypatch)
    if not enabled:
        monkeypatch.delenv("LLM_DECISION_INDEPENDENT_QUOTAS")
    calls = []
    signals = []

    def post(url, json, headers, timeout, allow_redirects):
        assert allow_redirects is False
        calls.append(json["model"])
        return _response(503) if len(calls) == 2 else _response(200, _answer(0.0))

    monkeypatch.setattr(llm.requests, "post", post)
    assert llm.ensure_llm_preflight(primary.model) == llm.PREFERRED
    with llm.plot_comparison_scope(lambda: signals.append(len(calls)), lambda: None):
        assert llm.smart_compare_cached(_PLOT, _PLOT)[0] == 0.0
        assert llm.comparison_client_key() == llm.FALLBACK
        assert llm.smart_compare_cached(_PLOT + " Again.", _PLOT)[0] == 0.0
        assert llm.comparison_client_key() == (llm.PREFERRED if enabled else llm.FALLBACK)
        _, explanation = llm.smart_compare_cached(_PLOT, _PLOT)
        assert secondary.model in explanation
        assert llm.comparison_client_key() == llm.FALLBACK
    assert calls == [primary.model, primary.model, secondary.model,
                     primary.model if enabled else secondary.model]
    assert signals == ([2] if enabled else [])


def test_failed_preflight_excludes_primary_even_after_secondary_fails(monkeypatch):
    primary, secondary = _decision_pair(monkeypatch)
    calls = []
    signals = []

    def post(url, json, headers, timeout, allow_redirects):
        assert allow_redirects is False
        calls.append(json["model"])
        return _response(200, _answer(0.9)) if len(calls) == 2 else _response(503)

    monkeypatch.setattr(llm.requests, "post", post)
    with llm.plot_comparison_scope(lambda: signals.append(True), lambda: None):
        assert llm.ensure_llm_preflight(primary.model) == llm.FALLBACK
        assert llm.smart_compare_cached(_PLOT, _PLOT)[1].startswith("LLM error:")
    assert calls == [primary.model, secondary.model, secondary.model]
    assert not signals


def test_fallback_signal_requires_budget_and_exhausted_primary_projects(monkeypatch):
    primary, secondary = _decision_pair(
        monkeypatch, LLM_DECISION_API_KEY_1="other", LLM_DECISION_FALLBACK_RPD="1",
    )
    keys = []
    signals = []

    def post(url, json, headers, timeout, allow_redirects):
        assert allow_redirects is False
        keys.append(headers["x-goog-api-key"])
        if json["model"] == primary.model and len(keys) != 2:
            return _response(429)
        return _response(200, _answer(0.15))

    monkeypatch.setattr(llm.requests, "post", post)
    with llm.plot_comparison_scope(lambda: signals.append(len(keys)), lambda: None):
        assert llm.run_llm(primary.model, "", "one")[4] == primary.model
        assert llm.run_llm(primary.model, "", "two")[4] == secondary.model
        assert llm.run_llm(primary.model, "", "three")[1].startswith("error:")
    assert keys == [primary.api_key, "other", "other", secondary.api_key]
    assert signals == [3]


def test_fallback_overlaps_only_distinct_primary_and_reuses_result(monkeypatch, capsys):
    primary, secondary = _decision_pair(monkeypatch)
    fallback_started = Event()
    release = Event()
    notified = Event()
    calls = []

    def post(url, json, headers, timeout, allow_redirects):
        assert allow_redirects is False
        calls.append(json["model"])
        if len(calls) == 1:
            return _response(503)
        if json["model"] == secondary.model:
            fallback_started.set()
            assert release.wait(5)
            return _response(200, _answer(0.93))
        return _response(200, _answer(0.02))

    def compare(text):
        with llm.plot_comparison_scope(notified.set, lambda: None):
            result = llm.smart_compare_cached(text, _PLOT)
            return result, llm.comparison_client_key()

    monkeypatch.setattr(llm.requests, "post", post)
    with ThreadPoolExecutor(max_workers=3) as pool:
        first = pool.submit(compare, _PLOT)
        try:
            assert fallback_started.wait(5) and notified.is_set()
            duplicate = pool.submit(compare, _PLOT)
            (score, explanation), key = pool.submit(compare, _PLOT + " Again.").result(5)
            assert score == 0.02 and primary.model in explanation and key == llm.PREFERRED
            assert not duplicate.done()
        finally:
            release.set()
        assert duplicate.result(5) == first.result(5)
        (score, explanation), key = first.result()
        assert score == 0.93 and secondary.model in explanation and key == llm.FALLBACK
    assert calls == [primary.model, secondary.model, primary.model]
    output = capsys.readouterr().out
    assert f"LLM model={secondary.model} (requested={primary.model}) used={llm.FALLBACK}" in output


def test_plot_barrier_precedes_report_truncation_and_resets(tmp_path):
    base = str(tmp_path / "Movie")
    report = tmp_path / "Movie.plot.txt"
    report.write_text("original", encoding="utf-8")

    def cancel():
        raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        with llm.plot_comparison_scope(lambda: None, cancel):
            llm.write_plot_comparison_file(base_path=base)
    assert report.read_text(encoding="utf-8") == "original"
    llm.write_plot_comparison_file(base_path=base)
    assert "Datum:" in report.read_text(encoding="utf-8")


def test_legacy_config_remains_the_default_and_partial_config_fails():
    assert load_configured_endpoints({"OLLAMA_MODEL": "local"}) is None
    with pytest.raises(ValueError, match="API must be"):
        load_configured_endpoints({"LLM_DECISION_MODEL": "gemini-decision-2"})
    with pytest.raises(ValueError, match="API_KEY"):
        load_configured_endpoints({**_env(), "LLM_DECISION_API_KEY": ""})
    with pytest.raises(ValueError, match="API must be"):
        load_configured_endpoints({"LLM_DECISION_FALLBACK_MODEL": "gemini-decision-2"})


def test_fresh_consumer_import_uses_explicit_primary_and_local_fallback_chain():
    env = {key: value for key, value in os.environ.items() if not key.startswith("LLM_DECISION_")}
    env.update(_env(
        OLLAMA_MODEL="spark-x2.5-4b-ctx8k-temp0",
        OLLAMA_BASE_URL_FALLBACK="http://old-fallback/v1",
    ))
    code = """
from types import SimpleNamespace
from movie_metadata import DEEPMODEL, llm
assert DEEPMODEL == 'gemini-decision-2'
assert llm.CLIENTS[llm.PREFERRED]['endpoint'].api == 'decisions'
assert llm.CLIENTS[llm.FALLBACK]['disabled']
assert llm.model_for_client(llm.LOCAL_FALLBACK, DEEPMODEL) == 'spark-x2.5-4b-ctx8k-temp0'
llm.requests.post = lambda *args, **kwargs: SimpleNamespace(
    status_code=503, headers={}, json=lambda: None,
)
llm.check_ollama_instance_and_model = lambda base_url, model=None, **kwargs: {
    'instance_available': base_url.endswith('old-fallback/v1'),
    'model_available': model == 'spark-x2.5-4b-ctx8k-temp0',
    'models': [model] if model else [],
    'latency_s': 0.0,
}
assert llm.ensure_llm_preflight(DEEPMODEL) == llm.LOCAL_FALLBACK
"""
    subprocess.run([sys.executable, "-c", code], env=env, check=True, capture_output=True, text=True)


def test_decisions_preflight_and_request_without_fallback_or_model_prompt(monkeypatch):
    endpoints = load_configured_endpoints(_env(LLM_DECISION_RPM="200"))
    assert endpoints is not None
    _configure(monkeypatch, endpoints)
    calls = []

    def post(url, json, headers, timeout, allow_redirects):
        assert allow_redirects is False
        calls.append((url, json, headers, timeout))
        return _response(200, _answer(0.82))

    monkeypatch.setattr(llm.requests, "post", post)
    monkeypatch.setattr(llm, "DEEPMODEL", "gemini-decision-2")
    assert llm.ensure_llm_preflight("gemini-decision-2") == llm.PREFERRED
    assert len(calls) == 1
    preflight_url, preflight_body, preflight_headers, preflight_timeout = calls[0]
    assert preflight_url.endswith("/v1beta/decisions")
    assert preflight_body["input"] == "preflight"
    assert preflight_body["model"] == "gemini-decision-2"
    assert preflight_body["questions"]["same_movie"]["type"] == "noul"
    assert preflight_headers["x-goog-api-key"] == "primary-secret"
    assert preflight_timeout == 30
    score, explanation = llm.smart_compare_cached(
        "This description has more than ten words about a character and an event.",
        "Another description has more than ten words about the same character and event.",
    )
    assert score == 0.82
    assert "Decisions API probability" in explanation
    assert len(calls) == 2
    url, body, headers, timeout = calls[1]
    assert url.endswith("/v1beta/decisions")
    assert body["model"] == "gemini-decision-2"
    assert body["questions"]["same_movie"]["type"] == "noul"
    assert headers["x-goog-api-key"] == "primary-secret"
    assert timeout == 30


def test_preflight_switches_project_before_plot_call_or_model_fallback(monkeypatch, capsys):
    endpoints = load_configured_endpoints(_env(
        LLM_DECISION_API_KEY_1="other-project-secret",
        LLM_DECISION_FALLBACK_API="decisions",
        LLM_DECISION_FALLBACK_BASE_URL="https://example.test/v1beta",
        LLM_DECISION_FALLBACK_MODEL="gemini-decision-1",
        LLM_DECISION_FALLBACK_API_KEY="fallback-secret",
    ))
    _configure(monkeypatch, endpoints)
    calls = []

    def post(url, json, headers, timeout, allow_redirects):
        assert allow_redirects is False
        calls.append((json["model"], headers["x-goog-api-key"], json["input"]))
        if len(calls) == 1:
            return _response(429, headers={"Retry-After": "60"})
        return _response(200, _answer(0.91))

    monkeypatch.setattr(llm.requests, "post", post)
    model = endpoints[0].model
    assert llm.ensure_llm_preflight(model) == llm.PREFERRED
    assert llm.run_llm(model, llm._deep_prompt_for_model, "plots")[4] == model
    assert calls == [(model, "primary-secret", "preflight"),
                     (model, "other-project-secret", "preflight"),
                     (model, "other-project-secret", "plots")]
    output = capsys.readouterr().out
    assert "secret" not in output
    assert "Key 0" in output and "Key 1" in output

def test_429_uses_separately_configured_fallback_without_logging_keys(monkeypatch, capsys):
    endpoints = load_configured_endpoints(_env(
        LLM_DECISION_FALLBACK_API="decisions",
        LLM_DECISION_FALLBACK_BASE_URL="https://example.test/v1beta",
        LLM_DECISION_FALLBACK_MODEL="gemini-decision-1",
        LLM_DECISION_FALLBACK_API_KEY="fallback-secret",
    ))
    assert endpoints is not None
    _configure(monkeypatch, endpoints)
    calls = []

    def post(url, json, headers, timeout, allow_redirects):
        assert allow_redirects is False
        calls.append((url, json["model"], headers["x-goog-api-key"]))
        if len(calls) == 1:
            return _response(429, headers={"Retry-After": "30"})
        return _response(200, _answer(0.91))

    monkeypatch.setattr(llm.requests, "post", post)
    result = llm.run_llm("gemini-decision-2", llm._deep_prompt_for_model, "two movie plots")
    assert result[1] == "stop"
    assert result[4] == "gemini-decision-1"
    assert [call[1] for call in calls] == ["gemini-decision-2", "gemini-decision-1"]
    assert llm.active_client_key == llm.FALLBACK
    assert not endpoints[0].available()
    output = capsys.readouterr().out
    assert "primary-secret" not in output
    assert "fallback-secret" not in output


@pytest.mark.parametrize("score", [-0.1, 1.1, float("nan"), True, "0.9"])
def test_invalid_probability_is_not_accepted(monkeypatch, score):
    endpoint = load_configured_endpoints(_env())[0]
    monkeypatch.setattr(llm.requests, "post", lambda *args, **kwargs: _response(200, _answer(score)))
    with pytest.raises(RuntimeError, match="Invalid Decisions API response"):
        endpoint.decisions("plots")


def test_local_request_limit_routes_to_fallback(monkeypatch):
    endpoints = load_configured_endpoints(_env(
        LLM_DECISION_RPM="1",
        LLM_DECISION_FALLBACK_API="decisions",
        LLM_DECISION_FALLBACK_BASE_URL="https://example.test/v1beta",
        LLM_DECISION_FALLBACK_MODEL="gemini-decision-1",
        LLM_DECISION_FALLBACK_API_KEY="fallback-secret",
    ))
    assert endpoints is not None
    _configure(monkeypatch, endpoints)
    calls = []
    monkeypatch.setattr(
        llm.requests, "post",
        lambda url, json, headers, timeout, allow_redirects: (calls.append(json["model"]) or _response(200, _answer(0.8))),
    )
    llm.run_llm("gemini-decision-2", llm._deep_prompt_for_model, "first")
    llm.run_llm("gemini-decision-2", llm._deep_prompt_for_model, "second")
    assert calls == ["gemini-decision-2", "gemini-decision-1"]


def test_provider_failure_is_not_cached(monkeypatch):
    endpoints = load_configured_endpoints(_env())
    assert endpoints is not None
    _configure(monkeypatch, endpoints)
    monkeypatch.setattr(llm, "DEEPMODEL", "gemini-decision-2")
    monkeypatch.setattr(llm.requests, "post", lambda *args, **kwargs: _response(503))
    text = "This is a plot description with enough meaningful words for the comparison."
    score, explanation = llm.smart_compare_cached(text, text)
    assert score == 0.0
    assert explanation.startswith("LLM error:")
    assert not llm.SMART_COMPARE_CACHE


def test_fallback_from_decisions_to_openai_uses_fallback_model_and_prompt(monkeypatch):
    endpoints = load_configured_endpoints(_env(
        LLM_DECISION_FALLBACK_API="openai",
        LLM_DECISION_FALLBACK_BASE_URL="https://example.test/v1",
        LLM_DECISION_FALLBACK_MODEL="gemini-chat",
        LLM_DECISION_FALLBACK_API_KEY="fallback-secret",
    ))
    assert endpoints is not None
    _configure(monkeypatch, endpoints)
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Score: 0.9"), finish_reason="stop")],
            usage=SimpleNamespace(total_tokens=50),
        )

    endpoints[1].client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(llm.requests, "post", lambda *args, **kwargs: _response(429))
    llm.ensure_llm_preflight("gemini-decision-2")
    content, finish, _, _, model = llm.run_llm("gemini-decision-2", llm._deep_prompt_for_model, "plots")
    assert (content, finish, model) == ("Score: 0.9", "stop", "gemini-chat")
    assert calls[0]["messages"][0]["content"] == "ping"
    assert calls[-1]["messages"][0]["content"] == llm._deep_prompt_for_model("gemini-chat")
    assert calls[-1]["timeout"] == 30


def test_openai_invalid_score_falls_back_to_decisions(monkeypatch):
    env = {
        "LLM_DECISION_API": "openai",
        "LLM_DECISION_BASE_URL": "https://example.test/v1",
        "LLM_DECISION_MODEL": "gemini-chat",
        "LLM_DECISION_API_KEY": "primary-secret",
        "LLM_DECISION_FALLBACK_API": "decisions",
        "LLM_DECISION_FALLBACK_BASE_URL": "https://example.test/v1beta",
        "LLM_DECISION_FALLBACK_MODEL": "gemini-decision-2",
        "LLM_DECISION_FALLBACK_API_KEY": "fallback-secret",
    }
    endpoints = load_configured_endpoints(env)
    assert endpoints is not None
    _configure(monkeypatch, endpoints)
    result = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="No score"), finish_reason="stop")],
        usage=SimpleNamespace(total_tokens=5),
    )
    endpoints[0].client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: result))
    )
    monkeypatch.setattr(llm.requests, "post", lambda *args, **kwargs: _response(200, _answer(0.7)))
    content, finish, _, _, model = llm.run_llm("gemini-chat", llm._deep_prompt_for_model, "plots")
    assert finish == "stop"
    assert "Score: 0.7" in content
    assert model == "gemini-decision-2"


def test_decisions_batch_sends_arbitrary_questions_and_returns_answers(monkeypatch):
    endpoint = load_configured_endpoints(_env())[0]
    captured: dict[str, object] = {}

    def post(url, json, headers, timeout, allow_redirects):
        assert allow_redirects is False
        captured.update(url=url, json=json, headers=headers, timeout=timeout)
        return _response(
            200,
            {
                "answers": {
                    "1__fits": {"type": "noul", "noul": 0.8},
                    "2__fits": {"type": "noul", "noul": 0.1},
                },
                "usage": {"total_tokens": 321},
            },
        )

    monkeypatch.setattr(llm.requests, "post", post)
    answers = endpoint.decisions_batch(
        "1. Film A",
        {
            "1__fits": {"type": "noul", "instructions": "Passt A?"},
            "2__fits": {"type": "noul", "instructions": "Passt B?"},
        },
        wait=True,
        attempts=1,
    )
    assert answers == {
        "1__fits": {"type": "noul", "noul": 0.8},
        "2__fits": {"type": "noul", "noul": 0.1},
    }
    assert captured["url"].endswith("/v1beta/decisions")
    assert captured["json"]["model"] == "gemini-decision-2"
    assert captured["json"]["questions"]["2__fits"]["type"] == "noul"
    assert captured["headers"]["x-goog-api-key"] == "primary-secret"


def test_decisions_batch_releases_budget_on_http_error(monkeypatch):
    endpoint = load_configured_endpoints(_env(LLM_DECISION_RPM="1"))[0]
    responses = [
        _response(503),
        _response(
            200,
            {
                "answers": {"same_movie": {"type": "noul", "noul": 0.7}},
                "usage": {"total_tokens": 11},
            },
        ),
    ]

    monkeypatch.setattr(
        llm.requests,
        "post",
        lambda *args, **kwargs: responses.pop(0),
    )
    with pytest.raises(RuntimeError, match="HTTP 503"):
        endpoint.decisions_batch("input", {"same_movie": {"type": "noul"}})
    assert endpoint.decisions_batch("input", {"same_movie": {"type": "noul"}}) == {
        "same_movie": {"type": "noul", "noul": 0.7}
    }


@pytest.fixture
def decision_clock(monkeypatch: pytest.MonkeyPatch) -> dict[str, float]:
    clock = {"now": 0.0}
    monkeypatch.setattr(llm_provider.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(
        llm_provider.time,
        "sleep",
        lambda seconds: clock.__setitem__("now", clock["now"] + seconds),
    )
    return clock


@pytest.fixture
def project_calls(monkeypatch, decision_clock):
    calls = []
    responses = []

    def post(url, json, headers, timeout, allow_redirects):
        assert allow_redirects is False
        calls.append((json["model"], headers["x-goog-api-key"], decision_clock["now"]))
        return responses.pop(0) if responses else _response(200, _answer(0.7))

    monkeypatch.setattr(llm_provider.requests, "post", post)
    return calls, responses


def test_independent_primary_recovers_after_cooldown(monkeypatch, decision_clock, project_calls):
    primary, secondary = _decision_pair(monkeypatch)
    calls, responses = project_calls
    signals = []
    assert llm.ensure_llm_preflight(primary.model) == llm.PREFERRED
    responses.append(_response(429, headers={"Retry-After": "30"}))
    with llm.plot_comparison_scope(lambda: signals.append(len(calls)), lambda: None):
        for now, expected in [(0, secondary), (29, secondary), (30, primary)]:
            decision_clock["now"] = now
            assert llm.run_llm(primary.model, "", f"plot {now}")[4] == expected.model
    assert [model for model, _, _ in calls] == [
        primary.model, primary.model, secondary.model, secondary.model, primary.model,
    ]
    assert signals == [2, 3]


def test_two_projects_rotate_independently_for_primary_and_fallback(project_calls):
    calls, _ = project_calls
    endpoints = load_configured_endpoints(_env(
        LLM_DECISION_API_KEY_1="second-secret",
        LLM_DECISION_FALLBACK_API="decisions",
        LLM_DECISION_FALLBACK_BASE_URL="https://example.test/v1beta",
        LLM_DECISION_FALLBACK_MODEL="gemini-decision-1",
        LLM_DECISION_FALLBACK_API_KEY="fallback-secret",
        LLM_DECISION_FALLBACK_API_KEY_1="fallback-second-secret",
    ))
    lines = []
    for _ in range(2):
        for endpoint in endpoints:
            assert endpoint.decisions("plots").usage.total_tokens == 110
            answers = endpoint.decisions_batch("plots", {"same_movie": {}}, log=lines.append)
            assert answers["same_movie"]["noul"] == 0.7
    assert calls == [
        ("gemini-decision-2", "primary-secret", 0),
        ("gemini-decision-2", "second-secret", 0),
        ("gemini-decision-1", "fallback-secret", 0),
        ("gemini-decision-1", "fallback-second-secret", 0),
    ] * 2
    assert "secret" not in repr(endpoints) + repr(lines)


@pytest.mark.parametrize("limit", ["RPM", "TPM"])
def test_two_projects_wait_only_until_first_minute_budget_returns(
    project_calls, decision_clock, limit,
):
    calls, _ = project_calls
    endpoint = load_configured_endpoints(_env(
        LLM_DECISION_API_KEY_1="second-secret",
        **{f"LLM_DECISION_{limit}": "1" if limit == "RPM" else "1100"},
    ))[0]
    for now in (0, 17):
        decision_clock["now"] = now
        endpoint.decisions_batch("input", {}, wait=True)
    with pytest.raises(RuntimeError, match="per-minute"):
        endpoint.decisions_batch("input", {})
    endpoint.decisions_batch("input", {}, wait=True)
    assert [(key, now) for _, key, now in calls] == [
        ("primary-secret", 0), ("second-secret", 17), ("primary-secret", 60),
    ]


def test_two_projects_prefer_more_remaining_tokens_over_rotation(project_calls):
    calls, responses = project_calls
    endpoint = load_configured_endpoints(_env(
        LLM_DECISION_API_KEY_1="second-secret", LLM_DECISION_TPM="3000",
    ))[0]
    costly = _answer(0.7)
    costly["usage"]["total_tokens"] = 1500
    responses.append(_response(200, costly))
    for _ in range(3):
        endpoint.decisions("plots")
    # Both projects can fit the third request, but Key 1 has more TPM left.
    assert [key for _, key, _ in calls] == ["primary-secret", "second-secret", "second-secret"]


def test_two_projects_stop_without_waiting_when_both_daily_limits_reached(
    project_calls, decision_clock,
):
    calls, _ = project_calls
    endpoint = load_configured_endpoints(_env(
        LLM_DECISION_API_KEY_1="second-secret", LLM_DECISION_RPD="1",
    ))[0]
    lines = []
    for index in (0, 1):
        endpoint.decisions_batch("private-input", {"private-question": {}}, wait=True, log=lines.append)
        assert f"Key {index}" in lines[-1] and "RPD=0" in lines[-1]
    with pytest.raises(RuntimeError, match="daily request limit") as exc:
        endpoint.decisions_batch("private-input", {}, wait=True, log=lines.append)
    assert decision_clock["now"] == 0
    assert [key for _, key, _ in calls] == ["primary-secret", "second-secret"]
    diagnostics = repr(lines) + str(exc.value)
    assert "secret" not in diagnostics and "private-" not in diagnostics


@pytest.mark.parametrize("mode", ["direct", "batch", "waiting"])
def test_two_projects_retry_429_immediately_with_one_attempt(project_calls, mode):
    calls, responses = project_calls
    responses.append(_response(429, headers={"Retry-After": "30"}))
    endpoint = load_configured_endpoints(_env(LLM_DECISION_API_KEY_1="second-secret"))[0]
    if mode == "direct":
        assert endpoint.decisions("plots").usage.total_tokens == 110
    else:
        lines = []
        answers = endpoint.decisions_batch(
            "private-input", {"same_movie": {}}, wait=mode == "waiting", attempts=1, log=lines.append,
        )
        assert answers["same_movie"]["noul"] == 0.7
        assert any("Key 0" in line and "429" in line for line in lines)
        assert "Key 1" in lines[-1]
        assert "secret" not in repr(lines) and "private-input" not in repr(lines)
    endpoint.decisions("plots")
    assert [(key, now) for _, key, now in calls] == [
        ("primary-secret", 0), ("second-secret", 0), ("second-secret", 0),
    ]


def test_two_projects_wait_for_shorter_429_cooldown_without_charging_daily_quota(project_calls):
    calls, responses = project_calls
    responses.extend(_response(429, headers={"Retry-After": delay}) for delay in ("30", "7"))
    endpoint = load_configured_endpoints(_env(
        LLM_DECISION_API_KEY_1="second-secret", LLM_DECISION_RPD="1",
    ))[0]
    with pytest.raises(RuntimeError, match="429"):
        endpoint.decisions("plots")
    endpoint.decisions_batch("input", {}, wait=True)
    endpoint.decisions_batch("input", {}, wait=True)
    assert [(key, now) for _, key, now in calls] == [
        ("primary-secret", 0), ("second-secret", 0),
        ("second-secret", 7), ("primary-secret", 30),
    ]


@pytest.mark.parametrize("extra_key", ["", "  ", "primary-secret", " primary-secret "])
def test_two_projects_empty_or_duplicate_key_cannot_expand_quota(project_calls, extra_key):
    calls, _ = project_calls
    endpoint = load_configured_endpoints(_env(
        LLM_DECISION_API_KEY_1=extra_key, LLM_DECISION_RPD="1",
    ))[0]
    endpoint.decisions("plots")
    with pytest.raises(RuntimeError, match="daily request limit"):
        endpoint.decisions_batch("input", {}, wait=True)
    assert calls == [("gemini-decision-2", "primary-secret", 0)]


@pytest.mark.parametrize("wait", [True, False])
def test_decisions_batch_logs_quota_without_secrets(
    monkeypatch: pytest.MonkeyPatch, decision_clock: dict[str, float], wait: bool
) -> None:
    endpoint = load_configured_endpoints(_env(
        LLM_DECISION_RPM="3", LLM_DECISION_TPM="2000", LLM_DECISION_RPD="2",
    ))[0]
    responses = iter([_response(200, _answer(0.7)), _response(200, {"answers": {"q": True}})])
    monkeypatch.setattr(llm.requests, "post", lambda *a, **kw: next(responses))
    lines: list[str] = []
    for now in (0, 61):
        decision_clock["now"] = now
        endpoint.decisions_batch("private-input", {"private-question": {}}, wait=wait, log=lines.append)
    assert "Token=110 (gemeldet)" in lines[0]
    assert "RPM=2 TPM=1890 RPD=1" in lines[0]
    assert "(geschätzt)" in lines[1]
    estimated = int(lines[1].split("Token=")[1].split()[0])
    assert estimated > 0
    assert f"RPM=2 TPM={2000 - estimated} RPD=0" in lines[1]
    with pytest.raises(RuntimeError, match="daily request limit"):
        endpoint.decisions_batch("input", {}, wait=wait, log=lines.append)
    assert "RPD erschöpft" in lines[-1]
    assert decision_clock["now"] == 61
    assert all("secret" not in line and "private-" not in line for line in lines)


@pytest.mark.parametrize("limit", ["RPM", "TPM"])
def test_decisions_batch_logs_one_wait_per_limit(
    monkeypatch: pytest.MonkeyPatch, decision_clock: dict[str, float], limit: str
) -> None:
    endpoint = load_configured_endpoints(_env(**{f"LLM_DECISION_{limit}": "1"}))[0]
    monkeypatch.setattr(llm.requests, "post", lambda *a, **kw: _response(200, _answer(0.7)))
    lines: list[str] = []
    endpoint.decisions_batch("input", {}, wait=True)
    decision_clock["now"] = 17
    endpoint.decisions_batch("input", {}, wait=True, log=lines.append)
    assert decision_clock["now"] == 60
    assert len(lines) == 2
    assert f"{limit}: Wartezeit 43" in lines[0]
    assert "RPD=unbegrenzt" in lines[1]


def test_decisions_batch_reports_full_tpm_delay_without_changing_polling(
    monkeypatch: pytest.MonkeyPatch, decision_clock: dict[str, float]
) -> None:
    endpoint = load_configured_endpoints(_env(LLM_DECISION_TPM="1100"))[0]
    endpoint.reserve(200)
    decision_clock["now"] = 10
    pending = endpoint.reserve(200)
    decision_clock["now"] = 59
    monkeypatch.setattr(llm.requests, "post", lambda *a, **kw: _response(200, _answer(0.7)))
    lines: list[str] = []

    def log(line: str) -> None:
        lines.append(line)
        if len(lines) == 1:
            endpoint.release(pending)

    endpoint.decisions_batch("input", {}, wait=True, log=log)
    assert "TPM: Wartezeit 11" in lines[0]
    assert decision_clock["now"] == 60
    assert len(lines) == 2


@pytest.mark.parametrize("wait", [True, False])
def test_decisions_batch_retries_429_and_waits_for_cooldown(
    monkeypatch: pytest.MonkeyPatch, decision_clock: dict[str, float], wait: bool
) -> None:
    endpoint = load_configured_endpoints(_env())[0]
    calls: list[str] = []
    lines: list[str] = []

    def post(url, json, headers, timeout, allow_redirects):
        assert allow_redirects is False
        calls.append(json["questions"]["1__fits"]["instructions"])
        if len(calls) == 1:
            return _response(429, headers={"Retry-After": "12"})
        return _response(
            200,
            {
                "answers": {"1__fits": {"type": "noul", "noul": 0.8}},
                "usage": {"total_tokens": 11},
            },
        )

    monkeypatch.setattr(llm.requests, "post", post)
    answers = endpoint.decisions_batch(
        "1. Film A",
        {"1__fits": {"type": "noul", "instructions": "Passt A?"}},
        wait=wait,
        attempts=2,
        log=lines.append,
    )
    assert answers["1__fits"]["noul"] == 0.8
    assert len(calls) == 2
    assert decision_clock["now"] == pytest.approx(12 if wait else 12.05)
    assert any("HTTP 429" in line and "2/2" in line for line in lines)
    assert sum("Wartezeit 12" in line for line in lines) == 1
    assert "Token=11 (gemeldet)" in lines[-1]


def test_decisions_batch_logs_final_429_and_next_cooldown(
    monkeypatch: pytest.MonkeyPatch, decision_clock: dict[str, float]
) -> None:
    endpoint = load_configured_endpoints(_env())[0]
    responses = iter([_response(429, headers={"Retry-After": "secret"}), _response(200, _answer(0.9))])
    monkeypatch.setattr(llm.requests, "post", lambda *a, **kw: next(responses))
    lines: list[str] = []
    with pytest.raises(RuntimeError, match="429"):
        endpoint.decisions_batch("input", {}, log=lines.append)
    assert "HTTP 429" in lines[0] and "60" in lines[0] and "secret" not in lines[0]
    decision_clock["now"] = 5
    endpoint.decisions_batch("input", {}, wait=True, log=lines.append)
    assert decision_clock["now"] == 60
    assert len(lines) == 3
    assert "Cooldown: Wartezeit 55" in lines[1]


def test_benchmark_reads_saved_plot_pair(tmp_path):
    from tools.compare_decision_scores import read_case

    report = tmp_path / "example.plot.txt"
    nfo = "One two three four five six seven eight nine ten eleven twelve."
    txt = "First second third fourth fifth sixth seventh eighth ninth tenth eleventh."
    report.write_text(
        f"header\n#####\nNFO:\n{nfo}\n______\n\nTXT:\n{txt}\n#####\n\n"
        "End of Plot\n\nsimilarity_score:0.8000\nexplanation:stored\n",
        encoding="utf-8",
    )
    assert read_case(report) == (nfo, txt, 0.8)
    report.write_text("similarity_score:\nexplanation:no score\n", encoding="utf-8")
    assert read_case(report) is None
