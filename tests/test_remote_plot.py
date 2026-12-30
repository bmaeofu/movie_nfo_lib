from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import pytest

from movie_metadata import llm, llm_client
from movie_metadata.llm_budget import BudgetPool, budget_database
from movie_metadata.llm_provider import ConfiguredEndpoint


PLOT = 'A woman takes a train across the country to find her long lost brother.'


def typed(name):
    return llm_client.RemoteRoute('route-' + name, 'decisions', name, typed=True)


def chat(name, cap=100, start=None):
    return llm_client.RemoteRoute('route-' + name, 'ollama', name, max_output_tokens=cap, max_tokens=start or cap)


@pytest.fixture
def remote(monkeypatch):
    state = SimpleNamespace(tasks={'decision': (typed('first'), typed('second'))},
                            calls=[], revision=1, failures={}, results={}, independent=True)

    def discover():
        state.calls.append('tasks')
        return llm_client.Catalog(state.revision, state.independent, state.tasks, None)

    def request(operation, payload):
        name = (payload.get('id') or payload['model']).removeprefix('route-')
        state.calls.append(name)
        if name in state.failures:
            raise llm_client.ServiceError(state.failures[name], 'private-secret')
        if operation == 'decisions':
            assert payload['questions'] == {'same_movie': {'type': 'noul', 'instructions': llm.DECISION_QUESTION}}
            text = payload['input_text']
            assert text == 'preflight' or ('NFO:' in text and 'TXT:' in text and PLOT in text)
            return {'model': name, 'usage': {'total_tokens': 13},
                    'answers': {'same_movie': {'type': 'noul', 'noul': state.results.get(name, 0.83)}}}
        assert operation == 'chat/completions'
        state.messages.append(payload)
        return {'model': name, 'usage': {'total_tokens': 30}, 'choices': [{
            'message': {'content': 'Score: 0.87'}, 'finish_reason': state.results.get(name, 'stop'),
        }]}

    state.messages = []
    state.request = request
    monkeypatch.setattr(llm_client, 'enabled', lambda: True)
    monkeypatch.setattr(llm_client, 'discover', discover)
    monkeypatch.setattr(llm_client, 'request', request)
    # These tests cover model order; the quota wait has its own tests.
    monkeypatch.setattr(llm_client, '_spent_routes', {'route-first', 'route-second', 'route-third'})
    monkeypatch.setattr(llm, 'CLIENTS', {})
    monkeypatch.setattr(llm, 'SMART_COMPARE_CACHE', {})
    monkeypatch.setattr(llm, '_remote_preflight', None)
    monkeypatch.setattr(llm, '_PROMPT_ID_BY_MODEL', {'spark': 'a', 'backup': 'b'})
    monkeypatch.setattr(llm, '_SCORE_PROMPTS', {'a': 'First prompt', 'b': 'Second prompt'})
    monkeypatch.setattr(llm.requests, 'post', lambda *a, **kw: pytest.fail('local provider'))
    with llm.plot_comparison_scope(lambda: None, lambda: None):
        yield state


def test_remote_retry_cache_and_report(remote, tmp_path, capsys):
    notifications = []
    assert llm.ensure_llm_preflight(None) == llm.PREFERRED
    assert llm.ensure_llm_preflight(None) == llm.PREFERRED
    assert llm.independent_decisions_enabled()
    remote.failures['first'] = 503
    with llm.plot_comparison_scope(lambda: notifications.append(len(remote.calls)), lambda: None):
        result = llm.smart_compare_cached(PLOT, PLOT)
        assert result[0] == 0.83 and 'Deep model used: second' in result[1]
        assert 'tokens_used: 13' in result[1] and 'tokens_passed: 0' in result[1]
        remote.failures.clear()
        remote.results['first'] = 0.02
        assert llm.smart_compare_cached(PLOT + ' Again.', PLOT)[0] == 0.02
        assert llm.smart_compare_cached(PLOT, PLOT) == result
        key = llm.comparison_client_key()
        assert key == llm.FALLBACK
        model = llm.model_for_client(key)
        assert model == 'second'
        llm.write_plot_comparison_file(base_path=str(tmp_path / 'film'), used_instance=key, used_model=model)
    report = (tmp_path / 'film.plot.txt').read_text(encoding='utf-8')
    assert 'Used API: decisions' in report and 'Used Model: second' in report
    assert 'secret' not in report + capsys.readouterr().out
    assert notifications == [3] and remote.calls == ['tasks', 'first', 'first', 'second', 'first']


def test_service_logs_real_plot_route_and_score(remote, tmp_path, capsys):
    import io
    import xml.etree.ElementTree as ET

    remote.tasks['decision'] = (
        typed('gemini-decision-2'),
        llm_client.RemoteRoute('route-nvidia/nemotron', 'systemone', 'nvidia/nemotron', typed=True),
    )
    remote.tasks['plot_local'] = (chat('spark'), chat('backup'))
    llm.ensure_llm_preflight(None)
    preflight = capsys.readouterr().out + llm.describe_llm_models()
    assert 'Primär (decisions, gemini-decision-2)' in preflight
    assert 'Fallback (systemone, nvidia/nemotron)' in preflight
    assert 'Lokal (ollama, spark)' in preflight
    assert 'Lokal-Fallback (ollama, backup)' in preflight
    assert 'ollama_instance' not in preflight
    remote.failures['gemini-decision-2'] = 503
    remote.results['nvidia/nemotron'] = 0.46
    base = tmp_path / 'Dog and Tree'
    base.with_suffix('.txt').write_text('Description=' + PLOT + '\n', encoding='utf-8')
    root = ET.fromstring(f'<movie><title>Dog and Tree</title><year>2026</year><plot>{PLOT}</plot></movie>')
    cfg = llm.RunConfig(use_plot_similarity=True, low_score_threshold=1000, llm_candidate_min_score=0,
                        print_score=False, write_plot_comparison_data=True)
    for cached in (False, True):
        output, log = io.StringIO(), io.StringIO()
        llm.compare_nfo_with_external(root, str(base), output, log, cfg)
        for text in (output.getvalue(), log.getvalue(), capsys.readouterr().out):
            assert 'plot_score=0.4600' in text and 'systemone, nvidia/nemotron' in text
            assert 'ollama_instance' not in text and 'url=-' not in text
            assert ('Cache' in text) == cached
            assert ('Dauer=' in text) != cached
    assert remote.calls.count('nvidia/nemotron') == 1
    assert 'ollama_instance' not in base.with_suffix('.plot.txt').read_text(encoding='utf-8')


def test_failed_primary_preflight_excluded(remote):
    remote.tasks['decision'] += (typed('third'),)
    remote.failures = {'first': 503, 'second': 429}
    assert llm.ensure_llm_preflight(None) == llm.FALLBACK
    remote.failures.clear()
    assert llm.smart_compare_cached(PLOT, PLOT)[0] == 0.83
    assert remote.calls == ['tasks', 'first', 'second', 'third', 'third']


def test_local_recovers_after_failed_preflight_and_wire_failure(remote, capsys):
    remote.tasks['plot_local'] = (chat('spark'), chat('backup'))
    remote.failures = {'first': 503, 'second': 429, 'spark': 503}
    assert llm.ensure_llm_preflight(None) == llm.LOCAL_FALLBACK
    assert remote.messages[0]['messages'] == [{'role': 'user', 'content': 'ping'}]
    assert remote.messages[0]['max_tokens'] == 1
    assert llm.smart_compare_cached(PLOT, PLOT)[0] == 0.87
    assert llm.comparison_client_key() == llm.LOCAL_FALLBACK
    remote.failures.clear()
    assert llm.smart_compare_cached(PLOT, PLOT + ' More.')[0] == 0.87
    assert llm.comparison_client_key() == llm.LOCAL_PREFERRED
    assert remote.calls == ['tasks', 'first', 'second', 'spark', 'backup', 'spark', 'backup', 'spark']
    assert [p['messages'][0]['content'] for p in remote.messages[1:]] == ['Second prompt', 'First prompt']
    logs = capsys.readouterr().out
    assert 'secret' not in logs and 'HTTP 429' in logs and 'Gewählt' in logs


def test_no_local_retry_on_transport_failure(remote, monkeypatch, capsys):
    def fail():
        raise RuntimeError('secret')

    monkeypatch.setattr(llm_client, 'discover', fail)
    with pytest.raises(RuntimeError) as error:
        llm.ensure_llm_preflight(None)
    explanation = llm.smart_compare_cached(PLOT, PLOT)[1]
    assert explanation.startswith('LLM error:') and not llm.SMART_COMPARE_CACHE
    assert 'secret' not in str(error.value) + explanation + capsys.readouterr().out


def test_disabled_preflight_has_no_probes(remote):
    remote.tasks = {'regex': (chat('spark'),)}
    with pytest.raises(RuntimeError):
        llm.ensure_llm_preflight(None)
    assert not llm.independent_decisions_enabled()
    assert remote.calls == ['tasks']


def test_remote_chat_retries_and_respects_cap(remote, monkeypatch):
    remote.tasks = {'decision': (chat('spark', 100, start=30),)}
    cfg = llm.RunConfig(max_tokens_deep=1500)
    assert llm.ensure_llm_preflight(None) == llm.PREFERRED
    remote.results['spark'] = 'length'

    def complete(operation, payload):
        reply = remote.request(operation, payload)
        remote.results.clear()
        return reply

    monkeypatch.setattr(llm_client, 'request', complete)
    assert llm.smart_compare_cached(PLOT, PLOT, cfg)[0] == 0.87
    assert cfg.max_tokens_deep == 1500
    assert [p['max_tokens'] for p in remote.messages] == [1, 30, 100]
    assert remote.messages[-1]['temperature'] == 0


def test_stale_route_rebuilds_prompt_once_and_cache_tracks_revision(remote):
    llm.ensure_llm_preflight(None)
    remote.tasks = {'plot_local': (chat('spark', 180),)}
    remote.revision += 1
    remote.failures['first'] = 404
    assert llm.smart_compare_cached(PLOT, PLOT)[0] == 0.87
    assert remote.calls == ['tasks', 'first', 'first', 'tasks', 'spark']
    assert remote.messages[-1]['messages'][0]['content'] == 'First prompt'
    assert remote.messages[-1]['max_tokens'] == 180
    assert llm.smart_compare_cached(PLOT, PLOT)[0] == 0.87
    assert remote.calls.count('spark') == 1
    llm._SCORE_PROMPTS['a'] = 'New prompt'
    assert llm.smart_compare_cached(PLOT, PLOT)[0] == 0.87
    assert remote.calls.count('spark') == 2


def test_tiny_probability_is_not_rounded_or_retried(remote):
    remote.results['first'] = 1e-8
    llm.ensure_llm_preflight(None)
    assert llm.smart_compare_cached(PLOT, PLOT)[0] == 1e-8
    assert remote.calls == ['tasks', 'first', 'first']


def test_exhausted_chat_cap_does_not_reduce_next_models_budget(remote):
    remote.tasks = {'plot_local': (chat('spark', 10), chat('backup', 100, start=75))}
    remote.results['spark'] = 'length'
    llm.ensure_llm_preflight(None)
    score, explanation = llm.smart_compare_cached(PLOT, PLOT, llm.RunConfig(max_tokens_deep=100))
    assert score == 0.87 and 'tokens_passed: 75' in explanation
    assert [p['max_tokens'] for p in remote.messages] == [1, 10, 75]


def test_remote_plot_limit_stops_retry_at_service_ceiling(remote):
    remote.tasks = {'plot_local': (chat('spark', 100, start=100),)}
    remote.results['spark'] = 'length'
    _, error = llm.smart_compare_cached(PLOT, PLOT, llm.RunConfig(max_tokens_deep=10))
    assert error.startswith('LLM error:')
    assert [p['max_tokens'] for p in remote.messages] == [1, 100]


@pytest.mark.parametrize('start', [None, 450])
def test_remote_plot_without_ceiling_keeps_service_defaults(remote, start):
    remote.tasks = {'decision': (chat('spark', None, start=start),)}
    score, _ = llm.smart_compare_cached(PLOT, PLOT, llm.RunConfig(max_tokens_deep=17))
    assert score == 0.87
    assert [payload.get('max_tokens') for payload in remote.messages] == [1, start]
    if start is None:
        assert 'max_tokens' not in remote.messages[-1]


def test_remote_retry_follows_larger_task_budget(remote):
    remote.tasks = {'plot_local': (chat('spark', 450, start=300),)}
    remote.results['spark'] = 'length'
    _, error = llm.smart_compare_cached(PLOT, PLOT)
    assert error.startswith('LLM error:')
    assert [payload['max_tokens'] for payload in remote.messages] == [1, 300, 400, 450]


def test_stale_id_cannot_resubmit_failed_primary_or_retry_same_route(remote):
    llm.ensure_llm_preflight(None)
    remote.tasks = {'decision': (typed('first'), typed('second'), typed('third'))}
    remote.revision += 1
    remote.failures = {'first': 503, 'second': 404, 'third': 404}
    assert llm.smart_compare_cached(PLOT, PLOT)[1].startswith('LLM error:')
    assert remote.calls == ['tasks', 'first', 'first', 'second', 'tasks', 'third']


def test_policy_is_terminal_and_short_plots_need_no_service(remote):
    assert llm.smart_compare_cached('short', PLOT)[1].startswith('Insufficient')
    assert not remote.calls
    llm.ensure_llm_preflight(None)
    remote.failures['first'] = 422
    assert '422' in llm.smart_compare_cached(PLOT, PLOT)[1]
    assert remote.calls == ['tasks', 'first', 'first']


def test_concurrent_provenance_after_typed_fallback(remote, monkeypatch):
    llm.ensure_llm_preflight(None)
    barrier = Barrier(2, timeout=3)

    def request(operation, payload):
        if payload['id'] == 'route-first' and 'Again' in payload['input_text']:
            raise llm_client.ServiceError(503, 'secret')
        barrier.wait()
        return remote.request(operation, payload)

    def compare(text):
        llm.smart_compare_cached(text, PLOT)
        return llm.model_for_client(llm.comparison_client_key())

    monkeypatch.setattr(llm_client, 'request', request)
    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(compare, [PLOT, PLOT + ' Again.'])) == ['first', 'second']


def test_direct_chat_retries_and_charges_each_request(monkeypatch, tmp_path):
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
    monkeypatch.setattr(llm_client, 'enabled', lambda: False)
    monkeypatch.setattr(llm, 'active_client_key', None)
    monkeypatch.setattr(llm, '_active_client_model', None)
    cfg = llm.RunConfig(max_tokens_deep=100)
    with budget_database(db):
        assert llm.ensure_llm_preflight(llm.DEEPMODEL) == llm.PREFERRED
        assert llm.smart_compare(PLOT, PLOT, cfg)[0] == 0.94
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
    monkeypatch.setattr(llm_client, 'enabled', lambda: False)
    monkeypatch.setattr(llm, 'active_client_key', None)
    monkeypatch.setattr(llm, '_active_client_model', None)
    monkeypatch.setattr(llm, 'VERIFIED_MODELS_BY_CLIENT', {})
    monkeypatch.setattr(llm, 'UNAVAILABLE_MODELS_BY_CLIENT', {})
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
        assert llm.ensure_llm_preflight(llm.DEEPMODEL) == llm.PREFERRED
        assert llm.smart_compare(PLOT, PLOT)[0] == 0.82
        failed = llm.smart_compare(PLOT, PLOT)
        assert failed[1].startswith('LLM error:')
        assert 'secret' not in str(failed) + capsys.readouterr().out
        usage, = BudgetPool(url, model, ('ollama',)).snapshot(path=db)
        assert usage['requests_day'] == 2 and usage['tokens_minute'] == 38
        assert usage['cooldown_seconds'] > 60
