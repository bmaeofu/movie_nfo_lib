"""Independent classification tasks use the same budgets as plot preflight."""

import threading
from types import SimpleNamespace

from movie_metadata import llm_router as router
from movie_metadata.llm_budget import budget_database
from movie_metadata.llm_provider import load_configured_endpoints


def test_plot_and_classification_share_per_model_budget(tmp_path, monkeypatch):
    env = {
        'LLM_DECISION_API': 'decisions', 'LLM_DECISION_BASE_URL': 'https://one.invalid/v1',
        'LLM_DECISION_MODEL': 'first', 'LLM_DECISION_API_KEY': 'private1', 'LLM_DECISION_RPD': '1',
        'LLM_DECISION_FALLBACK_API': 'systemone', 'LLM_DECISION_FALLBACK_BASE_URL': 'https://two.invalid/v1',
        'LLM_DECISION_FALLBACK_MODEL': 'second', 'LLM_DECISION_FALLBACK_API_KEY': 'private2',
    }
    for key in list(router.os.environ):
        if key.startswith(('LLM_', 'OLLAMA_')):
            monkeypatch.delenv(key)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    calls = []

    def post(url, json, **kwargs):
        calls.append(json['model'])
        return SimpleNamespace(status_code=200, headers={}, json=lambda: {
            'answers': {key: {'type': 'noul', 'noul': 0.9} for key in json['questions']},
            'usage': {'total_tokens': 77},
        })

    monkeypatch.setattr('requests.post', post)
    cache = {}
    task = router.ClassificationTask(
        name='TEST', choices=['match'], unknown='uncertain', confidence_threshold=0.8,
        key=str.casefold, decision_text=lambda item: item[0],
        questions=lambda n: {'match': {'type': 'noul', 'instructions': 'Matches?'}},
        parse_decisions=lambda answers, n, threshold: {
            1: ('match' if answers['match']['noul'] >= threshold else 'uncertain', 'ok')},
        messages=lambda items: [], parse_chat=lambda text, count: {},
        make_result=lambda label, reason: (label, reason), category=lambda result: result[0],
        load_cache=lambda model, name: cache.get(model, {}),
        store_cache=lambda model, results, name: cache.update({model: results}),
        cache_name='test', paid_cache_name='paid',
    )
    path = tmp_path / 'budget.sqlite'
    with budget_database(path):
        load_configured_endpoints(env)[0].decisions('preflight')
        for _ in range(2):
            assert router.classify([('A',)], task, lambda _: None) == {'a': ('match', 'ok')}
    assert calls == ['first', 'second']
    status = router.budget_status(env, path)
    assert [(row['model'], row['requests_day'], row['tokens_minute']) for row in status['budgets']] == [
        ('first', 1, 77), ('second', 1, 77)]
    assert 'private' not in str(status)


def test_three_decision_stages_only_forward_unresolved_items():
    from movie_metadata import llm_client

    seen = []

    def step(model, accepts):
        def decisions(text, questions, **kwargs):
            names = [row.split('. ')[1] for row in text.splitlines()]
            seen.append((model, names))
            return {i: ('yes' if name in accepts else '?', model)
                    for i, name in enumerate(names, 1)}
        return SimpleNamespace(id=model, model=model, api='decisions', typed=True,
                               parallelism=1, decisions_batch=decisions)

    stages = tuple(step(name, name) for name in 'abc')
    catalog = llm_client.Catalog(1, False, {'decision': stages}, None)
    result = router.classify([(x,) for x in 'abca'], _task(), print, remote_catalog=catalog)
    assert seen == [('a', ['a', 'b', 'c']), ('b', ['b', 'c']), ('c', ['c'])]
    assert result == {x: ('yes', x) for x in 'abc'}


def _task():
    def store(*args):
        assert threading.current_thread() is threading.main_thread()
    return router.ClassificationTask(
        name='TEST', choices=['yes'], unknown='?', confidence_threshold=.5,
        key=str, decision_text=lambda item: item[0], questions=lambda n: {},
        parse_decisions=lambda answers, n, threshold: answers,
        messages=lambda items: [{'role': 'user', 'content': items[0][0]}],
        parse_chat=lambda text, count: {i: ('yes', text) for i in range(1, count + 1)},
        make_result=lambda label, reason: (label, reason), category=lambda result: result[0],
        load_cache=lambda model, name: {}, store_cache=store,
        cache_name='test', paid_cache_name='paid',
    )


def test_different_chunks_overlap_and_merge_in_input_order():
    from movie_metadata import llm_client

    items = [(str(i),) for i in range(60)]
    for typed in (True, False):
        barrier = threading.Barrier(3, timeout=3)
        seen = []

        def decisions(text, questions, **kwargs):
            seen.append(text.splitlines()[0])
            barrier.wait()
            return {i: ('yes', 'ok') for i in range(1, 21)}

        def complete(messages):
            seen.append(messages[0]['content'])
            barrier.wait()
            return {'choices': [{'message': {'content': 'ok'}}]}

        route = SimpleNamespace(typed=typed, id='r', model='m', api='decisions' if typed else 'openai',
                                parallelism=3, decisions_batch=decisions, complete=complete)
        catalog = llm_client.Catalog(1, False, {'decision' if typed else 'chat': (route,)}, None)
        result = router.classify(items, _task(), print, remote_catalog=catalog)
        assert list(result) == [item[0] for item in items]
        assert len(set(seen)) == len(seen) == 3


def test_stale_typed_route_does_not_repeat_previous_model(monkeypatch):
    from movie_metadata import llm_client

    first, old, new = (llm_client.RemoteRoute(name, 'decisions', name, typed=True)
                       for name in ('first', 'old', 'new'))
    catalog = llm_client.Catalog(1, False, {'decision': (first, old)})
    monkeypatch.setattr(llm_client, 'discover',
                        lambda: llm_client.Catalog(2, False, {'decision': (first, new)}))
    calls = []

    def decisions(route, text, questions, **kwargs):
        calls.append(route.model)
        if route == old:
            raise llm_client.ServiceError(404, "gone")
        return {1: ('yes' if route == new else '?', route.model)}

    monkeypatch.setattr(llm_client.RemoteRoute, 'decisions_batch', decisions)
    result = router.classify([('item',)], _task(), print, remote_catalog=catalog)
    assert calls == ['first', 'old', 'new']
    assert result == {'item': ('yes', 'new')}


def test_paid_requires_current_quota_failure_and_never_masks_policy_error(monkeypatch):
    from movie_metadata import llm_client

    for policy in (True, False):
        seen = []
        free = llm_client.RemoteRoute('free', 'openai', 'free', parallelism=2 if policy else 1)
        paid = llm_client.RemoteRoute('paid', 'openai', 'paid')
        def complete(route, messages):
            item = messages[0]['content']
            seen.append((route.id, item))
            if route == free and item == '0':
                raise llm_client.ServiceError(429, 'quota')
            if policy and item == '20':
                raise llm_client.ServiceError(422, 'limit')
            return {'choices': [{'message': {'content': route.id}}]}
        monkeypatch.setattr(llm_client.RemoteRoute, 'complete', complete)
        stats = {}
        result = router.classify([(str(i),) for i in range(21)], _task(), print, stats=stats,
                                 remote_catalog=llm_client.Catalog(1, False, {'chat': (free,)}, paid))
        if policy:
            assert stats['aborted'] and not result
            assert not any(name == 'paid' for name, _ in seen)
        else:
            assert not stats['aborted'] and result['0'] == ('yes', 'paid') and result['20'] == ('yes', 'free')
            assert seen == [('free', '0'), ('free', '20'), ('paid', '0')]


def test_project_bound_chat_does_not_replay_exhausted_transport_round(monkeypatch):
    settings = router.Settings(base_url='https://invalid.example', model='free',
                               credentials=('secret',), projects=('shared',), rpm=0)
    calls = []

    def ask(route, messages):
        calls.append(route.model)
        raise router.RequestError(503, 'failed')

    monkeypatch.setattr(router, '_decision_endpoints', lambda: ([], []))
    monkeypatch.setattr(router.chat, '_ask', ask)
    monkeypatch.setattr(router.time, 'sleep', lambda seconds: None)
    assert router.classify([('item',)], _task(), print, settings=settings, use_paid_fallback=False) == {}
    assert calls == ['free']
