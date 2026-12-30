"""Purpose-specific local model selection, with no live Ollama dependency."""

from unittest.mock import Mock

import pytest
import requests

from movie_metadata.ollama_profiles import Target, _base_url


def target(model='qwen:3b', num_ctx=4096):
    return Target(purpose='regex', server='home', fallback=False, base_url='http://one.test:11434/v1',
                  api_key='one-secret', model=model, num_ctx=num_ctx, reasoning='none', keep_alive='10m',
                  timeout=60, ready_timeout=3, load_timeout=30, max_parallel=2, queue_timeout=1)


def test_target_hides_credentials_and_normalizes_url():
    assert 'secret' not in repr(target())
    assert _base_url('http://one.test:11434/') == _base_url(target().base_url + '/')
    for bad in ('http://user:secret@bad.test/v1', 'http://host/?q=secret', ''):
        with pytest.raises(ValueError) as error:
            _base_url(bad)
        assert 'secret' not in str(error.value)


def reply(payload):
    return Mock(status_code=200, json=lambda: payload)


def test_loaded_latest_needs_no_load_or_model_listing(monkeypatch):
    probe = Mock(return_value=reply({'models': [{'name': 'spark:latest'}]}))
    monkeypatch.setattr(requests, 'get', probe)
    monkeypatch.setattr(requests, 'post', lambda *a, **kw: pytest.fail('unexpected load'))
    target('spark', None).prepare()
    assert [c.args[0] for c in probe.call_args_list] == ['http://one.test:11434/api/ps']


def test_only_load_installed_model_and_apply_its_options(monkeypatch):
    probe = Mock(side_effect=[reply({'models': []}), reply({'models': [{'name': 'qwen:3b'}]})])
    warm = Mock(return_value=reply({'done': True}))
    monkeypatch.setattr(requests, 'get', probe)
    monkeypatch.setattr(requests, 'post', warm)
    target().prepare()
    assert all(c.kwargs['allow_redirects'] is False for c in probe.call_args_list)
    assert warm.call_args.kwargs['allow_redirects'] is False
    assert [c.args[0] for c in probe.call_args_list] == ['http://one.test:11434/api/ps', 'http://one.test:11434/api/tags']
    assert warm.call_args.args[0] == 'http://one.test:11434/api/generate'
    assert warm.call_args.kwargs['headers']['Authorization'] == 'Bearer one-secret'
    body = warm.call_args.kwargs['json']
    assert body['model'] == 'qwen:3b' and body['keep_alive'] == '10m'
    assert body['options']['num_ctx'] == 4096


def test_missing_or_unreachable_model_never_pulls(monkeypatch):
    get = Mock(side_effect=[reply({'models': []}), reply({'models': [{'name': 'qwen:7b'}]}),
                            requests.Timeout('secret')])
    monkeypatch.setattr(requests, 'get', get)
    monkeypatch.setattr(requests, 'post', lambda *a, **kw: pytest.fail('never install a model'))
    route = target()
    for _ in range(2):
        with pytest.raises(RuntimeError) as failure:
            route.prepare()
        assert 'secret' not in str(failure.value)
