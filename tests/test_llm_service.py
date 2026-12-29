"""Exercise the service boundary offline: no provider URL or key can come from a caller."""

import json
from types import SimpleNamespace

import pytest
from movie_metadata import llm_service, llm_chat


@pytest.fixture
def configured(monkeypatch, tmp_path):
    import os
    for name in list(os.environ):
        if name.startswith(('LLM_', 'OLLAMA_')):
            monkeypatch.delenv(name)
    env = {
        'LLM_DECISION_API': 'systemone', 'LLM_DECISION_BASE_URL': 'https://one.invalid/v1',
        'LLM_DECISION_MODEL': 'primary', 'LLM_DECISION_API_KEY': 'private1', 'LLM_DECISION_RPD': '1',
        'LLM_CHAT_MODEL': 'chat', 'LLM_CHAT_API_KEY': 'private2', 'LLM_CHAT_BASE_URL': 'https://two.invalid/v1',
        'LLM_BUDGET_DB': str(tmp_path / 'ledger.sqlite'),
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    from movie_metadata.llm_budget import budget_database
    with budget_database(env['LLM_BUDGET_DB']):
        yield env


def test_model_metadata_classification_and_budget(configured, monkeypatch):
    models = llm_service.handle('models', {})
    assert models['models'] == [{'name': 'primary', 'ollama': False}]
    assert models['classification']['decisions'] == ['systemone:primary']
    assert 'private' not in json.dumps(models)
    def post(url, json, headers, **kwargs):
        assert url == 'https://one.invalid/v1/systemone'
        assert json['state'] == '1. Short story'
        assert json['questions']['dok']['instructions'] == 'Item 1: documentary?'
        return SimpleNamespace(status_code=200, headers={}, json=lambda: {
            'answers': {'dok': {'type': 'noul', 'noul': 0.75}}, 'usage': {'input_tokens': 8, 'output_tokens': 2}})
    monkeypatch.setattr('requests.post', post)
    body = {'task': 'genre', 'threshold': 0.7, 'system': 'Classify', 'menu': 'Allowed: dok',
            'questions': {'dok': {'type': 'noul', 'instructions': 'Item {index}: documentary?'}},
            'items': [{'name': 'A', 'text': 'Short story', 'chat': {'dateiname': 'A'}}]}
    result = llm_service.handle('classify', body)
    assert result['results'][0]['category'] == 'dok'
    assert result['results'][0]['model'] == 'systemone:primary'
    assert result['results'][0]['index'] == 0
    assert 'private' not in json.dumps(result)
    status = llm_service.handle('budgets', {})
    assert status['budgets'][0]['tokens_minute'] == 10
    assert 'private' not in json.dumps(status) and 'https:' not in json.dumps(status)


def test_review_uses_service_chat_only(configured, monkeypatch):
    monkeypatch.setattr(llm_chat, '_http_post', lambda *args: (200, json.dumps({
        'choices': [{'message': {'content': 'answer'}}]})))
    reply = llm_service.handle('classify', {'task': 'review', 'messages': [{'role': 'user', 'content': 'hello'}]})
    assert reply['answer'] == 'answer' and reply['model'] == 'chat'


@pytest.mark.parametrize('operation, payload', [
    ('models', {'api_key': 'x'}), ('budgets', {'path': 'file'}), ('unknown', {}),
    ('classify', {'task': 'review', 'messages': [], 'url': 'https://example.test'}),
    ('classify', {'task': 'genre', 'items': [], 'cache_name': '/tmp/evil'}),
    ('classify', {'task': 'review', 'messages': [{'role': 'user', 'content': {'file': '/etc/hosts'}}]}),
])
def test_no_client_config_or_file_access(configured, operation, payload):
    with pytest.raises(ValueError):
        llm_service.handle(operation, payload)
