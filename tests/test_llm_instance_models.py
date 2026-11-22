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
    monkeypatch.setattr(llm, "OLLAMA_NUM_CTX", None, raising=False)


def _setze_modelle(monkeypatch, preferred=None, fallback=None):
    monkeypatch.setitem(llm.CLIENTS[llm.PREFERRED], "model", preferred)
    monkeypatch.setitem(llm.CLIENTS[llm.FALLBACK], "model", fallback)


def test_preflight_fallback_stays_selected_for_the_run(monkeypatch):
    _setze_modelle(monkeypatch, preferred="modell-a", fallback="modell-b")
    monkeypatch.setattr(
        llm,
        "_PROMPT_ID_BY_MODEL",
        {"modell-a": "llama31_q3", "modell-b": "spark_x2_5"},
    )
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
    monkeypatch.setattr(
        llm,
        "_PROMPT_ID_BY_MODEL",
        {"modell-a": "llama31_q3", "modell-b": "spark_x2_5", "modell-c": "llama31_q3"},
    )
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

def test_run_llm_logs_configured_endpoint_without_credentials(monkeypatch, capsys):
    _mit_effort(monkeypatch, None)
    monkeypatch.setitem(
        llm.CLIENTS[llm.PREFERRED],
        "base_url",
        "https://user:secret@ollama.example:11434/v1?token=hidden",
    )

    llm.run_llm("m", "sys", "prompt")

    output = capsys.readouterr().out
    assert "used=ollama_instance url=https://ollama.example:11434/v1" in output
    assert "secret" not in output
    assert "token=hidden" not in output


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

def test_run_llm_uses_native_context_options_when_configured(monkeypatch):
    client = SimpleNamespace(base_url="http://primary:11434/v1/")
    monkeypatch.setitem(llm.CLIENTS[llm.PREFERRED], "model", None)
    monkeypatch.setattr(llm, "OLLAMA_NUM_CTX", 2048, raising=False)
    monkeypatch.setattr(llm, "LLM_REASONING_EFFORT", "none")
    monkeypatch.setattr(llm, "_REASONING_EFFORT_SUPPORTED", True)
    monkeypatch.setattr(llm, "get_client_for_call", lambda model=None, timeout=None: (client, llm.PREFERRED))
    monkeypatch.setattr(llm, "is_instance_available", lambda *a, **k: False)
    calls = []

    class _Response:
        ok = True
        status_code = 200
        text = ""

        @staticmethod
        def json():
            return {
                "message": {"content": "Score: 0.9"},
                "done_reason": "stop",
                "prompt_eval_count": 28,
                "eval_count": 4,
            }

    def post(url, json, timeout):
        calls.append((url, json, timeout))
        return _Response()

    monkeypatch.setattr(llm.requests, "post", post)

    content, finish, tokens, _elapsed, used_model = llm.run_llm(
        "llama3.1:8b-instruct-q3_K_L", "system prompt", "user prompt", max_tokens=30
    )

    assert (content, finish, tokens, used_model) == (
        "Score: 0.9",
        "stop",
        32,
        "llama3.1:8b-instruct-q3_K_L",
    )
    assert len(calls) == 1
    url, body, _timeout = calls[0]
    assert url == "http://primary:11434/api/chat"
    assert body["model"] == "llama3.1:8b-instruct-q3_K_L"
    assert body["messages"] == [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "user prompt"},
    ]
    assert body["options"] == {"temperature": 0, "num_predict": 30, "num_ctx": 2048}
    assert body["think"] is False

def test_native_context_is_kept_when_request_falls_back(monkeypatch):
    preferred = SimpleNamespace(base_url="http://primary:11434/v1/")
    fallback = SimpleNamespace(base_url="http://fallback:11435/v1/")
    monkeypatch.setitem(llm.CLIENTS[llm.PREFERRED], "client", preferred)
    monkeypatch.setitem(llm.CLIENTS[llm.PREFERRED], "model", "preferred-model")
    monkeypatch.setitem(llm.CLIENTS[llm.FALLBACK], "client", fallback)
    monkeypatch.setitem(llm.CLIENTS[llm.FALLBACK], "model", "fallback-model")
    monkeypatch.setattr(llm, "OLLAMA_NUM_CTX", 2048, raising=False)
    monkeypatch.setattr(llm, "LLM_REASONING_EFFORT", None)
    monkeypatch.setattr(llm, "get_client_for_call", lambda model=None, timeout=None: (preferred, llm.PREFERRED))
    monkeypatch.setattr(llm, "is_instance_available", lambda *a, **k: True)
    calls = []

    class _Response:
        def __init__(self, ok, status_code, text, payload=None):
            self.ok = ok
            self.status_code = status_code
            self.text = text
            self.payload = payload

        def json(self):
            return self.payload

    def post(url, json, timeout):
        calls.append((url, json))
        if "primary" in url:
            return _Response(False, 404, "model not found")
        return _Response(
            True,
            200,
            "",
            {
                "message": {"content": "Score: 0.8"},
                "done_reason": "stop",
                "prompt_eval_count": 10,
                "eval_count": 3,
            },
        )

    monkeypatch.setattr(llm.requests, "post", post)

    content, finish, _tokens, _elapsed, _model = llm.run_llm("requested-model", "sys", "prompt", max_tokens=20)

    assert (content, finish) == ("Score: 0.8", "stop")
    assert [(url, body["model"], body["options"]["num_ctx"]) for url, body in calls] == [
        ("http://primary:11434/api/chat", "preferred-model", 2048),
        ("http://fallback:11435/api/chat", "fallback-model", 2048),
    ]


def test_native_chat_marks_token_limit_as_length_without_done_reason(monkeypatch):
    client = SimpleNamespace(base_url="http://primary:11434/v1/")
    payload = {
        "message": {"content": "partial"},
        "done": True,
        "prompt_eval_count": 10,
        "eval_count": 3,
    }
    response = SimpleNamespace(ok=True, status_code=200, text="", json=lambda: payload)
    monkeypatch.setattr(llm, "OLLAMA_NUM_CTX", 2048, raising=False)
    monkeypatch.setattr(llm.requests, "post", lambda url, json, timeout: response)

    result = llm._native_ollama_chat(client, "model", "system", "prompt", 3, False)

    assert result.choices[0].finish_reason == "length"
    assert result.usage.total_tokens == 13

def test_model_verification_uses_native_context_when_configured(monkeypatch):
    client = SimpleNamespace(base_url="http://primary:11434/v1/")
    monkeypatch.setitem(llm.CLIENTS[llm.PREFERRED], "client", client)
    monkeypatch.setattr(llm, "OLLAMA_NUM_CTX", 2048, raising=False)
    calls = []

    class _Response:
        ok = True
        status_code = 200
        text = ""

        @staticmethod
        def json():
            return {"message": {"content": ""}, "done": True, "done_reason": "stop"}

    def post(url, json, timeout):
        calls.append((url, json, timeout))
        return _Response()

    monkeypatch.setattr(llm.requests, "post", post)

    assert llm._verify_model_on_instance(llm.PREFERRED, "test-model", timeout=0.25)
    assert len(calls) == 1
    url, body, timeout = calls[0]
    assert url == "http://primary:11434/api/chat"
    assert body["model"] == "test-model"
    assert body["messages"] == [{"role": "user", "content": "ping"}]
    assert body["options"] == {"temperature": 0, "num_predict": 1, "num_ctx": 2048}
    assert timeout == 0.25

def test_deep_prompt_for_model_selects_model_specific_prompts():
    llama3_prompt = llm._deep_prompt_for_model("llama3:8b-instruct-q5_K_M")
    assert llama3_prompt == llm._SCORE_PROMPTS["llama3_q5"]

    q3_prompt = llm._deep_prompt_for_model("llama3.1:8b-instruct-q3_K_L")
    assert "Identity check:" in q3_prompt
    spark_prompt = llm._deep_prompt_for_model("maternion/spark-x2.5:4b")
    assert "One match = 0.8; two matches = 0.9; three or more matches = 1.0" in spark_prompt
    assert "Plot-only calibration examples:" in spark_prompt
    with pytest.raises(llm.PromptConfigurationError, match="No score prompt is configured"):  # explicit model mapping required
        llm._deep_prompt_for_model("unconfigured-model:latest")

def test_deep_prompt_for_model_matches_configured_prefix():
    spark_prompt = llm._deep_prompt_for_model("maternion/spark-x2.5:4b")
    assert llm._deep_prompt_for_model("spark-x2.5-4b-ctx8k-temp0") == spark_prompt
    assert llm._deep_prompt_for_model("Spark-X2.5-4B-custom:latest") == spark_prompt
    with pytest.raises(llm.PromptConfigurationError, match="No score prompt is configured"):  # explicit model mapping required
        llm._deep_prompt_for_model("other-spark-x2.5-4b-custom")

def test_deep_prompt_prefix_resolution_uses_exact_then_longest_prefix(monkeypatch):
    monkeypatch.setattr(llm, "_PROMPT_ID_BY_MODEL", {"vendor-spark-exact": "llama31_q3"})
    monkeypatch.setattr(
        llm,
        "_PROMPT_PREFIXES",
        (("vendor-", "spark_x2_5"), ("vendor-spark-", "llama31_q3")),
    )

    assert "Identity check:" in llm._deep_prompt_for_model("vendor-spark-exact")
    assert "Identity check:" in llm._deep_prompt_for_model("vendor-spark-other")
    assert "Plot-only calibration examples:" in llm._deep_prompt_for_model("vendor-other")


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

    default_prompt = config.get("default_prompt") or None
    assert llm.DEEP_PROMPT_SCORE_ONLY == (prompts[default_prompt] if default_prompt else None)
    for model, prompt_key in config["models"].items():
        assert llm._deep_prompt_for_model(model) == prompts[prompt_key]

    if default_prompt:
        assert llm._deep_prompt_for_model("unconfigured-model:latest") == prompts[default_prompt]
    else:
        with pytest.raises(llm.PromptConfigurationError, match="No score prompt is configured"):  # explicit model mapping required
            llm._deep_prompt_for_model("unconfigured-model:latest")

def test_prompt_config_allows_missing_default(tmp_path, monkeypatch):
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts" / "mapped.txt").write_text("Mapped model prompt", encoding="utf-8")
    (tmp_path / "llm_prompts.json").write_text(
        json.dumps({
            "models": {"known-model*": "mapped"},
            "prompt_files": {"mapped": "prompts/mapped.txt"},
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr(llm, "files", lambda _package: tmp_path)
    llm._load_score_prompt_config.cache_clear()
    try:
        default_prompt, prompts, exact, prefixes = llm._load_score_prompt_config()
        assert default_prompt is None
        assert prompts["mapped"] == "Mapped model prompt"
        assert exact == {}
        assert prefixes == (("known-model", "mapped"),)
    finally:
        llm._load_score_prompt_config.cache_clear()


def test_missing_default_raises_for_unmapped_model_but_keeps_mapped_prompts(monkeypatch):
    monkeypatch.setattr(llm, "_DEFAULT_SCORE_PROMPT", None)
    monkeypatch.setattr(llm, "_PROMPT_ID_BY_MODEL", {"known-model": "spark_x2_5"})
    monkeypatch.setattr(llm, "_PROMPT_PREFIXES", (("known-family-", "llama31_q3"),))

    assert "Score hints:" in llm._deep_prompt_for_model("known-model")
    assert "Identity check:" in llm._deep_prompt_for_model("known-family-v2")
    with pytest.raises(llm.PromptConfigurationError, match="No score prompt is configured"):  # explicit model mapping required
        llm._deep_prompt_for_model("unmapped-model")


def test_preflight_aborts_when_selected_model_has_no_prompt(monkeypatch):
    monkeypatch.setattr(llm, "_DEFAULT_SCORE_PROMPT", None)
    monkeypatch.setattr(llm, "_PROMPT_ID_BY_MODEL", {})
    monkeypatch.setattr(llm, "_PROMPT_PREFIXES", ())
    _setze_modelle(monkeypatch, preferred=None, fallback=None)
    monkeypatch.setattr(llm, "select_client", lambda *_args, **_kwargs: llm.PREFERRED)

    with pytest.raises(llm.PromptConfigurationError, match="unmapped-model"):
        llm.ensure_llm_preflight("unmapped-model")
    assert llm.active_client_key is None


def test_preflight_validates_fallback_model_prompt(monkeypatch):
    monkeypatch.setattr(llm, "_DEFAULT_SCORE_PROMPT", None)
    monkeypatch.setattr(llm, "_PROMPT_ID_BY_MODEL", {"known-model": "llama31_q3"})
    monkeypatch.setattr(llm, "_PROMPT_PREFIXES", ())
    _setze_modelle(monkeypatch, preferred="known-model", fallback="unmapped-model")
    monkeypatch.setattr(llm, "select_client", lambda *_args, **_kwargs: llm.PREFERRED)

    with pytest.raises(llm.PromptConfigurationError, match="unmapped-model"):
        llm.ensure_llm_preflight("role-model")

def test_smart_compare_does_not_convert_missing_prompt_to_zero_score(monkeypatch):
    monkeypatch.setattr(llm, "_DEFAULT_SCORE_PROMPT", None)
    monkeypatch.setattr(llm, "_PROMPT_ID_BY_MODEL", {})
    monkeypatch.setattr(llm, "_PROMPT_PREFIXES", ())
    monkeypatch.setattr(llm, "has_meaningful_content", lambda *_args: True)
    monkeypatch.setattr(llm, "DEEPMODEL", "unmapped-model")

    def _resolve_prompt(_model, system_prompt, *_args, **_kwargs):
        return system_prompt("unmapped-model")

    monkeypatch.setattr(llm, "run_llm_with_retries", _resolve_prompt)
    with pytest.raises(llm.PromptConfigurationError, match="No score prompt is configured"):  # explicit model mapping required
        llm.smart_compare("A plot with enough meaningful words about a character.", "Another plot with enough meaningful words about a character.")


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
