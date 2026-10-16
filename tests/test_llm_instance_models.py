"""Tests für instanzabhängige Modelle.

Jede Ollama-Instanz kann ein eigenes Modell hosten: `ollama_instance` nutzt
`OLLAMA_MODEL`, `fallback_ollama_instance` optional `OLLAMA_MODEL_FALLBACK`.
Ohne Instanzmodell gilt weiterhin das angeforderte Rollen-Modell.
"""
import json
from importlib.resources import files
from types import SimpleNamespace

import pytest

from movie_metadata import llm


@pytest.fixture(autouse=True)
def _isolierte_caches(monkeypatch):
    """Keine Netzabfragen und keine Zustandsreste zwischen Tests."""
    monkeypatch.setattr(llm, "VERIFIED_MODELS_BY_CLIENT", {})
    monkeypatch.setattr(llm, "UNAVAILABLE_MODELS_BY_CLIENT", {})
    monkeypatch.setattr(llm, "active_client_key", None)
    monkeypatch.setattr(llm, "_active_client_model", None)


def _setze_modelle(monkeypatch, preferred=None, fallback=None):
    monkeypatch.setitem(llm.CLIENTS[llm.PREFERRED], "model", preferred)
    monkeypatch.setitem(llm.CLIENTS[llm.FALLBACK], "model", fallback)


def test_preflight_fallback_stays_selected_for_the_run(monkeypatch):
    _setze_modelle(monkeypatch, preferred="modell-a", fallback="modell-b")
    clients = {
        llm.PREFERRED: object(),
        llm.FALLBACK: object(),
    }
    for key, client in clients.items():
        monkeypatch.setitem(llm.CLIENTS[key], "base_url", f"https://{key}")
        monkeypatch.setitem(llm.CLIENTS[key], "client", client)

    preferred_available = False
    probes: list[str] = []

    def probe(base_url, model=None, **_kwargs):
        probes.append(base_url)
        available = base_url.endswith(llm.FALLBACK) or preferred_available
        return {
            "instance_available": available,
            "model_available": available,
            "models": [model] if available else [],
            "latency_s": 0.0,
        }

    monkeypatch.setattr(llm, "check_ollama_instance_and_model", probe)
    assert llm.ensure_llm_preflight("rollen-modell") == llm.FALLBACK
    probes_at_start = probes.copy()
    assert llm.ensure_llm_preflight("rollen-modell") == llm.FALLBACK
    assert probes == probes_at_start
    preferred_available = True

    assert llm.get_client_for_call("rollen-modell") == (clients[llm.FALLBACK], llm.FALLBACK)
    assert llm.get_client_for_call("rollen-modell") == (clients[llm.FALLBACK], llm.FALLBACK)
    assert probes == probes_at_start

def test_model_for_client_prefers_instance_model(monkeypatch):
    _setze_modelle(monkeypatch, preferred="modell-a", fallback="modell-b")

    assert llm.model_for_client(llm.PREFERRED, "rollen-modell") == "modell-a"
    assert llm.model_for_client(llm.FALLBACK, "rollen-modell") == "modell-b"


def test_model_for_client_falls_back_to_requested(monkeypatch):
    _setze_modelle(monkeypatch, preferred=None, fallback=None)

    assert llm.model_for_client(llm.PREFERRED, "rollen-modell") == "rollen-modell"
    assert llm.model_for_client("unbekannt", "rollen-modell") == "rollen-modell"


def test_is_instance_available_probes_instance_model(monkeypatch):
    _setze_modelle(monkeypatch, preferred="modell-a", fallback="modell-b")
    gesehen: list[tuple[str, str | None]] = []

    def fake_check(base_url, model=None, api_key=None, timeout=None):
        gesehen.append((base_url, model))
        return {"instance_available": True, "model_available": True, "models": [model], "latency_s": 0.0}

    monkeypatch.setattr(llm, "check_ollama_instance_and_model", fake_check)

    assert llm.is_instance_available(llm.PREFERRED, "rollen-modell") is True
    assert llm.is_instance_available(llm.FALLBACK, "rollen-modell") is True

    assert gesehen == [
        (llm.CLIENTS[llm.PREFERRED]["base_url"], "modell-a"),
        (llm.CLIENTS[llm.FALLBACK]["base_url"], "modell-b"),
    ]


def test_run_llm_uses_model_of_selected_instance(monkeypatch):
    _setze_modelle(monkeypatch, preferred="modell-a", fallback="modell-b")
    benutzt: list[str] = []

    class _FakeClient:
        class chat:  # noqa: N801
            class completions:  # noqa: N801
                @staticmethod
                def create(model, **_kwargs):
                    benutzt.append(model)
                    return SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                message=SimpleNamespace(content="Score: 0.9"),
                                finish_reason="stop",
                            )
                        ],
                        usage=SimpleNamespace(total_tokens=42),
                    )

    monkeypatch.setattr(
        llm, "get_client_for_call", lambda model=None, timeout=None: (_FakeClient(), llm.FALLBACK)
    )

    _content, finish, tokens, _elapsed, used_model = llm.run_llm("rollen-modell", "sys", "prompt")

    assert finish == "stop"
    assert benutzt == ["modell-b"]
    assert used_model == "modell-b"
    assert tokens == 42


def test_fallback_call_uses_alternate_instance_model(monkeypatch):
    _setze_modelle(monkeypatch, preferred="modell-a", fallback="modell-b")
    versuche: list[str] = []

    def call_fn(_client, model):
        versuche.append(model)
        if len(versuche) == 1:
            raise RuntimeError("model not found")
        return "ok"

    monkeypatch.setattr(llm, "is_instance_available", lambda *a, **k: True)
    monkeypatch.setattr(llm, "_is_model_not_found_error", lambda _exc: True)

    ergebnis = llm._llm_call_with_client_fallback(
        object(), llm.PREFERRED, "modell-a", call_fn, caller_name="test"
    )

    assert ergebnis == "ok"
    assert versuche == ["modell-a", "modell-b"]


def test_cache_key_changes_with_instance_model(monkeypatch):
    from movie_metadata.config import RunConfig

    _setze_modelle(monkeypatch, preferred="modell-a", fallback="modell-b")
    key1 = llm._smart_compare_cache_key("nfo", "txt", RunConfig())

    _setze_modelle(monkeypatch, preferred="modell-a", fallback="modell-c")
    key2 = llm._smart_compare_cache_key("nfo", "txt", RunConfig())

    assert key1 != key2


def test_describe_llm_models(monkeypatch):
    _setze_modelle(monkeypatch, preferred="modell-a", fallback="modell-b")

    text = llm.describe_llm_models("rollen-modell")

    assert f"{llm.PREFERRED}=modell-a" in text
    assert f"{llm.FALLBACK}=modell-b" in text


class _FakeClient:
    """OpenAI-Client-Attrappe, die die übergebenen kwargs aufzeichnet."""

    def __init__(self, fehler: Exception | None = None):
        self.kwargs: list[dict] = []
        self._fehler = fehler
        aeussere = self

        class _Completions:
            @staticmethod
            def create(**kwargs):
                aeussere.kwargs.append(kwargs)
                # Wie der echte Server: der Fehler tritt nur MIT dem Parameter auf.
                if aeussere._fehler is not None and "reasoning_effort" in kwargs:
                    raise aeussere._fehler
                return SimpleNamespace(
                    choices=[SimpleNamespace(
                        message=SimpleNamespace(content="Score: 0.9"), finish_reason="stop")],
                    usage=SimpleNamespace(total_tokens=11),
                )

        self.chat = SimpleNamespace(completions=_Completions())


def _mit_effort(monkeypatch, effort, fehler=None):
    """Fake-Client ohne Netz: keine Instanz-Probes, keine Alternativ-Instanz."""
    monkeypatch.setattr(llm, "LLM_REASONING_EFFORT", effort)
    monkeypatch.setattr(llm, "_REASONING_EFFORT_SUPPORTED", True)
    monkeypatch.setattr(llm, "is_instance_available", lambda *a, **k: False)
    fake = _FakeClient(fehler)
    monkeypatch.setattr(llm, "get_client_for_call", lambda model=None, timeout=None: (fake, llm.PREFERRED))
    return fake


def test_reasoning_effort_not_sent_without_env(monkeypatch):
    fake = _mit_effort(monkeypatch, None)

    llm.run_llm("m", "sys", "prompt")

    assert "reasoning_effort" not in fake.kwargs[0]


def test_reasoning_effort_sent_when_configured(monkeypatch):
    fake = _mit_effort(monkeypatch, "none")

    llm.run_llm("m", "sys", "prompt")

    assert fake.kwargs[0]["reasoning_effort"] == "none"


def test_reasoning_effort_retried_without_param_when_unsupported(monkeypatch):
    """Nicht-Thinking-Modelle lehnen den Parameter ab -> einmal ohne wiederholen."""
    fake = _mit_effort(monkeypatch, "low", fehler=RuntimeError("400 does not support thinking"))

    content, finish, _tokens, _elapsed, _model = llm.run_llm("m", "sys", "prompt")

    assert finish == "stop"
    assert content == "Score: 0.9"
    assert fake.kwargs[0].get("reasoning_effort") == "low"   # erster Versuch mit Parameter
    assert "reasoning_effort" not in fake.kwargs[-1]          # Wiederholung ohne
    assert llm._REASONING_EFFORT_SUPPORTED is False           # für den Rest des Laufs aus


def test_other_errors_are_not_retried(monkeypatch):
    fake = _mit_effort(monkeypatch, "none", fehler=RuntimeError("connection reset"))

    content, finish, _tokens, _elapsed, _model = llm.run_llm("m", "sys", "prompt")

    assert finish.startswith("error:")
    assert len(fake.kwargs) == 1
    assert llm._REASONING_EFFORT_SUPPORTED is True


def test_deep_prompt_for_model_selects_model_specific_prompts():
    assert llm._deep_prompt_for_model("llama3:8b-instruct-q5_K_M") == llm.DEEP_PROMPT_SCORE_ONLY

    q3_prompt = llm._deep_prompt_for_model("llama3.1:8b-instruct-q3_K_L")
    assert "Identity check:" in q3_prompt
    assert llm._deep_prompt_for_model("meta-llama-3.1-8b-instruct-q3kl:latest") == llm.DEEP_PROMPT_SCORE_ONLY
    assert llm._deep_prompt_for_model("unconfigured-model:latest") == llm.DEEP_PROMPT_SCORE_ONLY


def test_deep_prompt_selection_comes_from_packaged_json():
    config_path = files("movie_metadata").joinpath("llm_prompts.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    prompt_files = config["prompt_files"]
    prompts = {
        prompt_key: files("movie_metadata")
        .joinpath(*prompt_path.split("/"))
        .read_text(encoding="utf-8")
        .rstrip("\r\n")
        for prompt_key, prompt_path in prompt_files.items()
    }
    assert all("\n" in prompt_text and "\\n" not in prompt_text for prompt_text in prompts.values())
    assert "meta-llama-3.1-8b-instruct-q3kl:latest" not in config["models"]

    assert llm.DEEP_PROMPT_SCORE_ONLY == prompts[config["default_prompt"]]
    for model, prompt_key in config["models"].items():
        assert llm._deep_prompt_for_model(model) == prompts[prompt_key]

    assert llm._deep_prompt_for_model("unconfigured-model:latest") == prompts[config["default_prompt"]]


def test_smart_compare_uses_fallback_models_prompt_after_request_fallback(monkeypatch):
    from movie_metadata.config import RunConfig

    preferred_model = "llama3:8b-instruct-q5_K_M"
    fallback_model = "llama3.1:8b-instruct-q3_K_L"
    _setze_modelle(monkeypatch, preferred=preferred_model, fallback=fallback_model)
    monkeypatch.setattr(llm, "active_client_key", None)
    monkeypatch.setattr(llm, "_active_client_model", None)
    monkeypatch.setattr(llm, "LLM_REASONING_EFFORT", None)
    monkeypatch.setattr(llm, "_REASONING_EFFORT_SUPPORTED", True)

    class _FailingClient:
        def __init__(self):
            def create(**_kwargs):
                raise RuntimeError("connection reset")

            self.chat = SimpleNamespace(completions=SimpleNamespace(create=create))

    preferred_client = _FailingClient()
    fallback_client = _FakeClient()
    monkeypatch.setitem(llm.CLIENTS[llm.PREFERRED], "client", preferred_client)
    monkeypatch.setitem(llm.CLIENTS[llm.FALLBACK], "client", fallback_client)
    monkeypatch.setattr(llm, "get_client_for_call", lambda model=None, timeout=None: (preferred_client, llm.PREFERRED))
    monkeypatch.setattr(llm, "is_instance_available", lambda client_key, *_args, **_kwargs: client_key == llm.FALLBACK)

    score, _explanation = llm.smart_compare(
        "The central character faces a specific conflict and takes several actions in this detailed NFO description.",
        "The text describes a different character and events in its own central storyline with more details.",
        RunConfig(max_tokens_deep=30),
    )

    assert score == 0.9
    assert fallback_client.kwargs[0]["model"] == fallback_model
    assert fallback_client.kwargs[0]["messages"][0]["content"] == llm._deep_prompt_for_model(fallback_model)
    assert "Identity check:" in fallback_client.kwargs[0]["messages"][0]["content"]
