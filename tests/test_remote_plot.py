from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import pytest

from movie_metadata import llm
from movie_metadata.llm_budget import BudgetPool, budget_database
from movie_metadata.llm_provider import ConfiguredEndpoint


PLOT = 'A woman takes a train across the country to find her long lost brother.'
PAIR = {'nfo': PLOT, 'txt': PLOT}


@pytest.fixture
def endpoints(monkeypatch):
    monkeypatch.setenv('LLM_DECISION_INDEPENDENT_QUOTAS', 'true')
    monkeypatch.setattr(llm, 'DEEPMODEL', 'first')
    clients = {}
    for key, name in [(llm.PREFERRED, 'first'), (llm.FALLBACK, 'second')]:
        url = f'https://user:secret@{name}.example/private-secret?secret=1'
        ep = ConfiguredEndpoint('decisions', url, name, 'api-secret')
        clients[key] = dict(client=ep, endpoint=ep, model=name, base_url=url)
    monkeypatch.setattr(llm, 'CLIENTS', clients)
    monkeypatch.setattr(llm, 'SMART_COMPARE_CACHE', {})
    monkeypatch.setattr(llm, 'active_client_key', llm.FALLBACK)
    monkeypatch.setattr(llm, '_active_client_model', 'first')
    return clients


def response(status):
    return SimpleNamespace(status_code=status, headers={}, json=lambda: {
        'answers': {'same_movie': {'type': 'noul', 'noul': 0.83}}})


def test_fresh_preflight_and_request_isolation(endpoints, monkeypatch):
    calls = []
    barrier = Barrier(2, timeout=3)

    def post(url, json, **kwargs):
        calls.append(json['model'])
        if json['input'] != 'preflight':
            barrier.wait()
        return response(200)

    monkeypatch.setattr(llm.requests, 'post', post)
    for _ in range(2):
        preflight = llm.handle_plot('preflight', {})
        assert preflight['ok'] and preflight['independent'] and preflight['model'] == 'first'
        assert 'secret' not in str(preflight)
    with ThreadPoolExecutor(2) as pool:
        primary, fallback = pool.map(lambda data: llm.handle_plot('plot', data), [PAIR, dict(PAIR, fallback_only=True)])
    assert [primary['model'], fallback['model']] == ['first', 'second']
    assert primary['score'] == fallback['score'] == 0.83
    assert calls[:2] == ['first', 'first'] and sorted(calls[2:]) == ['first', 'second']
    assert llm.active_client_key == llm.FALLBACK and not llm.SMART_COMPARE_CACHE


@pytest.mark.parametrize('bad', [{'url': 'https://other.example'}, {'model': 'other'}, {'max_tokens_deep': True},
                                 {'max_tokens_deep': 10**9}, {'fallback_only': 1}, {'role': 'other'}])
def test_plot_rejects_unsafe_options(endpoints, bad):
    with pytest.raises(ValueError):
        llm.handle_plot('plot', {**PAIR, **bad})


@pytest.fixture
def remote(endpoints, monkeypatch):
    requests = []

    def request(operation, payload=None):
        requests.append((operation, payload))
        return llm.handle_plot(operation, payload or {})

    monkeypatch.setattr(llm.llm_client, 'enabled', lambda: True)
    monkeypatch.setattr(llm.llm_client, 'request', request)
    monkeypatch.setattr(llm, '_remote_preflight', None)
    return requests


def test_remote_retry_cache_and_report(remote, monkeypatch, tmp_path, capsys):
    calls = []
    notifications = []

    def post(url, json, **kwargs):
        calls.append(json['model'])
        return response(503 if len(calls) == 2 else 200)

    monkeypatch.setattr(llm.requests, 'post', post)
    assert not remote
    assert llm.ensure_llm_preflight(None) == llm.PREFERRED
    assert llm.ensure_llm_preflight(None) == llm.PREFERRED  # CLI and scan both check.
    assert llm.independent_decisions_enabled()
    with llm.plot_comparison_scope(lambda: notifications.append(len(calls)), lambda: None):
        result = llm.smart_compare_cached(PLOT, PLOT)
        assert result[0] == 0.83 and 'Deep model used: second' in result[1]
        assert llm.smart_compare_cached(PLOT + ' Again.', PLOT)[0] == 0.83
        assert llm.smart_compare_cached(PLOT, PLOT) == result
        key = llm.comparison_client_key()
        assert key == llm.FALLBACK
        model = llm.model_for_client(key, None)
        assert model == 'second'
        llm.write_plot_comparison_file(base_path=str(tmp_path / 'film'), used_instance=key, used_model=model)
    report = (tmp_path / 'film.plot.txt').read_text(encoding='utf-8')
    assert 'Used URL: https://second.example' in report and 'Used Model: second' in report
    assert 'secret' not in report + str(remote) + capsys.readouterr().out
    assert notifications == [2] and calls == ['first', 'first', 'second', 'first']
    assert [op for op, _ in remote] == ['preflight', 'plot', 'plot', 'plot']


def test_failed_primary_preflight_excluded(remote, monkeypatch):
    calls = []

    def post(url, json, **kwargs):
        calls.append(json['model'])
        return response(503 if json['model'] == 'first' else 200)

    monkeypatch.setattr(llm.requests, 'post', post)
    assert llm.ensure_llm_preflight(None) == llm.FALLBACK
    assert llm.smart_compare_cached(PLOT, PLOT)[0] == 0.83
    assert calls == ['first', 'second', 'second']


def test_no_local_retry_on_transport_failure(remote, monkeypatch, capsys):
    def fail(*args):
        raise RuntimeError('secret')

    monkeypatch.setattr(llm.llm_client, 'request', fail)
    monkeypatch.setattr(llm.requests, 'post', lambda *a, **kw: pytest.fail('local provider'))
    with pytest.raises(RuntimeError) as error:
        llm.ensure_llm_preflight(None)
    explanation = llm.smart_compare_cached(PLOT, PLOT)[1]
    assert explanation.startswith('LLM error:') and not llm.SMART_COMPARE_CACHE
    assert 'secret' not in str(error.value) + explanation + capsys.readouterr().out


def test_disabled_preflight_has_no_probes(remote, endpoints, monkeypatch):
    for info in endpoints.values():
        info['disabled'] = True
    monkeypatch.setattr(llm.requests, 'post', lambda *a, **kw: pytest.fail('disabled provider'))
    with pytest.raises(RuntimeError):
        llm.ensure_llm_preflight(None)
    assert not llm.independent_decisions_enabled()


def test_remote_chat_retries_and_charges_each_request(remote, monkeypatch, tmp_path):
    db = tmp_path / 'ledger.sqlite'
    model = 'llama3:8b-instruct-q5_K_M'
    ep = ConfiguredEndpoint('openai', 'https://example.test/v1', model, 'api-secret')
    calls = []

    def create(**kwargs):
        calls.append(kwargs['max_tokens'])
        reason = 'length' if len(calls) == 2 else 'stop'
        choice = SimpleNamespace(message=SimpleNamespace(content='Score: 0.94'), finish_reason=reason)
        return SimpleNamespace(choices=[choice], usage=SimpleNamespace(total_tokens=30))

    ep.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    info = dict(client=ep, endpoint=ep, model=model, base_url=ep.base_url)
    monkeypatch.setattr(llm, 'CLIENTS', {llm.PREFERRED: info})
    cfg = llm.RunConfig(max_tokens_deep=100)
    with budget_database(db):
        assert llm.ensure_llm_preflight(None) == llm.PREFERRED
        assert llm.smart_compare_cached(PLOT, PLOT, cfg)[0] == 0.94
        assert cfg.max_tokens_deep == 200 and calls == [1, 100, 200]
        usage, = ep.budget.snapshot(path=db)
        assert usage['tokens_minute'] == 90 and usage['requests_day'] == 3


@pytest.mark.parametrize('explicit', [True, False])
def test_native_quota_correction_and_429_release(monkeypatch, tmp_path, explicit, capsys):
    db = tmp_path / 'ledger.sqlite'
    url = 'http://local.example/v1'
    model = 'llama3:8b-instruct-q5_K_M'
    info = dict(base_url=url, model=model, client=SimpleNamespace(base_url=url))
    if explicit:
        ep = ConfiguredEndpoint('ollama', url, model, 'ollama')
        info.update(endpoint=ep, client=ep)
    monkeypatch.setattr(llm, 'CLIENTS', {llm.PREFERRED: info})
    monkeypatch.setattr(llm, 'OLLAMA_NUM_CTX', 4096)
    monkeypatch.setattr(llm, 'check_ollama_instance_and_model', lambda *a, **kw: {'instance_available': True})
    calls = []

    def post(*a, **kw):
        calls.append(kw['json']['options']['num_predict'])
        return SimpleNamespace(ok=len(calls) < 3, status_code=429 if len(calls) == 3 else 200,
                               headers={'Retry-After': '120'}, text='secret', json=lambda: {
                                   'message': {'content': 'Score: 0.82'}, 'done': True,
                                   'prompt_eval_count': 17, 'eval_count': 2})

    monkeypatch.setattr(llm.requests, 'post', post)
    with budget_database(db):
        assert llm.handle_plot('preflight', {})['ok']
        assert llm.handle_plot('plot', PAIR)['score'] == 0.82
        failed = llm.handle_plot('plot', PAIR)
        assert failed['explanation'].startswith('LLM error:')
        assert 'secret' not in str(failed) + capsys.readouterr().out
        usage, = BudgetPool(url, model, ('ollama',)).snapshot(path=db)
        assert usage['requests_day'] == 2 and usage['tokens_minute'] == 38
        assert usage['cooldown_seconds'] > 60
