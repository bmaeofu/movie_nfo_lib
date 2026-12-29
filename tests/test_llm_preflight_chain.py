"""Preflight chain: Decisions primary, local Ollama fallback, hard failure otherwise."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from movie_metadata import llm
from movie_metadata.llm_provider import load_configured_endpoints


def _answer(probability: float = 0.82) -> dict[str, object]:
    return {
        "answers": {"same_movie": {"type": "noul", "noul": probability}},
        "usage": {"total_tokens": 110},
    }


def _response(status: int, payload=None, headers=None):
    return SimpleNamespace(
        status_code=status,
        ok=200 <= status < 300,
        headers=headers or {},
        json=lambda: payload,
    )


def _install_chain(monkeypatch, *, local_primary=True, local_fallback=True):
    endpoints = load_configured_endpoints({
        "LLM_DECISION_API": "decisions",
        "LLM_DECISION_BASE_URL": "https://decision.example/v1beta",
        "LLM_DECISION_MODEL": "gemini-decision-2",
        "LLM_DECISION_API_KEY": "decision-secret",
    })
    assert endpoints is not None
    endpoint = endpoints[0]
    monkeypatch.setitem(
        llm.CLIENTS,
        llm.PREFERRED,
        {
            "base_url": endpoint.base_url,
            "model": endpoint.model,
            "client": endpoint,
            "endpoint": endpoint,
        },
    )
    monkeypatch.setitem(
        llm.CLIENTS,
        llm.FALLBACK,
        {"base_url": "", "model": None, "client": None, "disabled": True},
    )
    monkeypatch.setitem(
        llm.CLIENTS,
        llm.LOCAL_PREFERRED,
        {
            "base_url": "http://local-primary:11434/v1",
            "api_key": "ollama",
            "model": "local-primary-model" if local_primary else None,
            **({} if local_primary else {"disabled": True}),
        },
    )
    monkeypatch.setitem(
        llm.CLIENTS,
        llm.LOCAL_FALLBACK,
        {
            "base_url": "http://local-fallback:11434/v1",
            "api_key": "ollama",
            "model": "local-fallback-model" if local_fallback else None,
            **({} if local_fallback else {"disabled": True}),
        },
    )
    monkeypatch.setattr(llm, "active_client_key", None)
    monkeypatch.setattr(llm, "_active_client_model", None)
    monkeypatch.setattr(llm, "VERIFIED_MODELS_BY_CLIENT", {})
    monkeypatch.setattr(llm, "UNAVAILABLE_MODELS_BY_CLIENT", {})
    monkeypatch.setattr(llm, "SMART_COMPARE_CACHE", {})
    monkeypatch.setattr(llm, "_DEFAULT_SCORE_PROMPT", None)
    monkeypatch.setattr(
        llm,
        "_PROMPT_ID_BY_MODEL",
        {
            "local-primary-model": "llama31_q3",
            "local-fallback-model": "spark_x2_5",
            "local-fallback-model-2": "gemini",
        },
    )
    monkeypatch.setattr(llm, "_PROMPT_PREFIXES", ())
    return endpoint


def _configure_local_probe(monkeypatch, available_urls):
    probes: list[tuple[str, str | None]] = []

    def probe(base_url, model=None, **_kwargs):
        probes.append((base_url, model))
        available = base_url in available_urls
        return {
            "instance_available": available,
            "model_available": available,
            "models": [model] if available and model else [],
            "latency_s": 0.0,
        }

    monkeypatch.setattr(llm, "check_ollama_instance_and_model", probe)
    return probes


def test_decision_preflight_is_a_real_request_and_primary_wins(monkeypatch):
    _install_chain(monkeypatch)
    probes = _configure_local_probe(
        monkeypatch,
        {"http://local-primary:11434/v1", "http://local-fallback:11434/v1"},
    )
    calls = []

    def post(url, json, headers, timeout):
        calls.append((url, json, headers, timeout))
        return _response(200, _answer())

    monkeypatch.setattr(llm.requests, "post", post)

    selected = llm.ensure_llm_preflight("gemini-decision-2")

    assert selected == llm.PREFERRED
    assert len(calls) == 1
    assert calls[0][1]["model"] == "gemini-decision-2"
    assert calls[0][1]["questions"]["same_movie"]["type"] == "noul"
    assert calls[0][2]["x-goog-api-key"] == "decision-secret"
    assert probes == []


@pytest.mark.parametrize("fallback_ok", [True, False])
@pytest.mark.parametrize("phase", ["preflight", "runtime"])
def test_decision_fallback_precedes_local_ollama(monkeypatch, fallback_ok, phase):
    primary = _install_chain(monkeypatch)
    fallback = load_configured_endpoints({
        "LLM_DECISION_API": "decisions",
        "LLM_DECISION_BASE_URL": "https://fallback.example/v1beta",
        "LLM_DECISION_MODEL": "gemini-decision-1",
        "LLM_DECISION_API_KEY": "fallback-secret",
    })[0]
    monkeypatch.setitem(llm.CLIENTS, llm.FALLBACK, {
        "base_url": fallback.base_url, "model": fallback.model,
        "client": fallback, "endpoint": fallback,
    })
    calls = []

    def attempt(model):
        calls.append(model)
        return model == "local-primary-model" or (model == fallback.model and fallback_ok)

    if phase == "preflight":
        probes = _configure_local_probe(monkeypatch, {"http://local-primary:11434/v1"})

        def post(url, json, headers, timeout):
            return _response(200, _answer()) if attempt(json["model"]) else _response(503)

        monkeypatch.setattr(llm.requests, "post", post)
        selected = llm.ensure_llm_preflight(primary.model)
        assert selected == (llm.FALLBACK if fallback_ok else llm.LOCAL_PREFERRED)
        calls.extend(model for _, model in probes)
    else:
        monkeypatch.setattr(llm, "is_instance_available", lambda *a, **kw: True)
        monkeypatch.setitem(llm.CLIENTS[llm.LOCAL_PREFERRED], "client", object())

        def call(client, model):
            if not attempt(model):
                raise RuntimeError("provider unavailable")
            return model

        result = llm._llm_call_with_client_fallback(primary, llm.PREFERRED, primary.model, call)
        assert result == (fallback.model if fallback_ok else "local-primary-model")
    expected = [primary.model, fallback.model]
    if not fallback_ok:
        expected.append("local-primary-model")
    assert calls == expected

def test_decision_preflight_failure_falls_back_to_local_primary(monkeypatch):
    _install_chain(monkeypatch)
    probes = _configure_local_probe(
        monkeypatch,
        {"http://local-primary:11434/v1"},
    )

    monkeypatch.setattr(
        llm.requests,
        "post",
        lambda *args, **kwargs: _response(503),
    )

    selected = llm.ensure_llm_preflight("gemini-decision-2")

    assert selected == llm.LOCAL_PREFERRED
    assert llm.model_for_client(selected, "gemini-decision-2") == "local-primary-model"
    assert probes == [("http://local-primary:11434/v1", "local-primary-model")]


def test_decision_and_local_primary_failure_preflight_local_fallback(monkeypatch):
    _install_chain(monkeypatch)
    probes = _configure_local_probe(
        monkeypatch,
        {"http://local-fallback:11434/v1"},
    )

    monkeypatch.setattr(
        llm.requests,
        "post",
        lambda *args, **kwargs: _response(401),
    )

    selected = llm.ensure_llm_preflight("gemini-decision-2")

    assert selected == llm.LOCAL_FALLBACK
    assert llm.model_for_client(selected, "gemini-decision-2") == "local-fallback-model"
    assert probes == [
        ("http://local-primary:11434/v1", "local-primary-model"),
        ("http://local-fallback:11434/v1", "local-fallback-model"),
    ]


def test_all_preflight_failures_abort_without_selecting_an_instance(monkeypatch):
    _install_chain(monkeypatch)
    _configure_local_probe(monkeypatch, set())
    monkeypatch.setattr(
        llm.requests,
        "post",
        lambda *args, **kwargs: _response(503),
    )

    with pytest.raises(RuntimeError, match="No available LLM instance found"):
        llm.ensure_llm_preflight("gemini-decision-2")

    assert llm.active_client_key is None
    assert llm._active_client_model is None


def test_selected_local_fallback_uses_its_model_for_run_llm(monkeypatch):
    _install_chain(monkeypatch)
    _configure_local_probe(monkeypatch, {"http://local-primary:11434/v1"})
    monkeypatch.setattr(
        llm.requests,
        "post",
        lambda *args, **kwargs: _response(503),
    )
    monkeypatch.setattr(llm, "LLM_REASONING_EFFORT", None)
    monkeypatch.setattr(llm, "_REASONING_EFFORT_SUPPORTED", True)
    monkeypatch.setattr(llm, "OLLAMA_NUM_CTX", None, raising=False)
    used_models = []

    class _FakeClient:
        class chat:  # noqa: N801
            class completions:  # noqa: N801
                @staticmethod
                def create(model, **kwargs):
                    used_models.append((model, kwargs["messages"]))
                    return SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                message=SimpleNamespace(content="Score: 0.9"),
                                finish_reason="stop",
                            )
                        ],
                        usage=SimpleNamespace(total_tokens=42),
                    )

    monkeypatch.setitem(llm.CLIENTS[llm.LOCAL_PREFERRED], "client", _FakeClient())

    assert llm.ensure_llm_preflight("gemini-decision-2") == llm.LOCAL_PREFERRED
    content, finish, _tokens, _elapsed, used_model = llm.run_llm(
        "gemini-decision-2", llm._deep_prompt_for_model, "plots"
    )

    assert finish == "stop"
    assert content == "Score: 0.9"
    assert used_model == "local-primary-model"
    assert used_models[0][0] == "local-primary-model"
    assert used_models[0][1][0]["role"] == "system"
    assert used_models[0][1][-1] == {"role": "user", "content": "plots"}
