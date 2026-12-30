from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from movie_metadata import llm, llm_chat, ollama_profiles, ollama_slots
from movie_metadata.llm_budget import budget_database


PLOT = 'A woman takes a train across the country to find her long lost brother.'


@pytest.fixture
def held(monkeypatch, tmp_path):
    active = []

    @contextmanager
    def slot(url, model):
        assert not active
        active.append((url, model))
        try:
            yield
        finally:
            active.pop()

    monkeypatch.setattr(ollama_slots, 'slot', slot)
    monkeypatch.setattr(llm.llm_client, 'enabled', lambda: False)
    monkeypatch.setattr(llm, 'active_client_key', None)
    monkeypatch.setattr(llm, '_active_client_model', None)
    monkeypatch.setattr(llm, 'VERIFIED_MODELS_BY_CLIENT', {})
    monkeypatch.setattr(llm, 'UNAVAILABLE_MODELS_BY_CLIENT', {})
    monkeypatch.setattr(llm, 'OLLAMA_NUM_CTX', 12345)
    monkeypatch.setattr(llm, 'LLM_REASONING_EFFORT', 'high')
    monkeypatch.setattr(llm.requests, 'get', lambda *a, **kw: pytest.fail('Unexpected GET'))
    with budget_database(tmp_path / 'ledger.sqlite'):
        yield active
    assert not active


def _reply():
    return SimpleNamespace(ok=True, status_code=200, json=lambda: {
        'done': True, 'message': {'content': 'Score: 0.87'}, 'prompt_eval_count': 11, 'eval_count': 2,
    })


def test_generic_chat_uses_slot_without_profile_warmup(monkeypatch, held):
    url = 'http://two.example/v1'
    model = 'llama3:8b-instruct-q5_K_M'
    monkeypatch.setattr(ollama_profiles.Target, 'prepare', lambda self: pytest.fail('unexpected warm-up'))

    calls = []

    def post(chat_url, json, **kwargs):
        assert held == [(url, model)]
        assert chat_url == 'http://two.example/api/chat'
        assert json['options']['num_ctx'] == 12345
        calls.append(json['messages'][0]['content'])
        return _reply()

    def chat(*args, **kwargs):
        assert held == [(url, model)]
        return 200, '{"message":{"content":"ok"}}'

    monkeypatch.setattr(llm.requests, 'post', post)
    monkeypatch.setattr(llm_chat, '_http_post', chat)
    monkeypatch.setattr(llm, 'CLIENTS', {llm.PREFERRED: dict(base_url=url, model=model, client=SimpleNamespace(base_url=url))})
    monkeypatch.setattr(llm, 'check_ollama_instance_and_model', lambda *a, **kw: {
        'instance_available': True, 'model_available': True, 'models': [model],
    })
    assert llm.ensure_llm_preflight(llm.DEEPMODEL) == llm.PREFERRED
    assert llm.smart_compare(PLOT, PLOT)[0] == 0.87
    assert calls == [llm._deep_prompt_for_model(model)]
    settings = llm_chat.Settings(api='ollama', base_url=url, model=model)
    assert llm_chat._ask(settings, [{'role': 'user', 'content': 'hello'}]) == 'ok'
