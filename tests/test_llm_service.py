"""Exercise the shared gateway client without providers or local credentials."""

from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import pytest
import requests

from movie_metadata import llm_client as client


@pytest.fixture(autouse=True)
def gateway(monkeypatch):
    monkeypatch.setenv('LLM_SERVICE_URL', 'https://gateway.invalid/prefix/')
    monkeypatch.setattr(client, '_spent_routes', set())
    monkeypatch.setattr(requests.sessions.Session, 'send', lambda *a, **k: pytest.fail('unexpected HTTP'))


def response(data, status=200):
    return SimpleNamespace(status_code=status, json=lambda: data)


@pytest.fixture
def catalog():
    first = dict(id='one', api='systemone', model='primary', typed=True, timeout_seconds=30,
                 parallelism=3, max_output_tokens=None, allow_queries=False)
    second = dict(first, id='two', api='ollama', model='local', typed=False, max_tokens=60, max_output_tokens=200)
    return dict(revision=7, independent_quotas=True, tasks=[
        dict(id='decision', name='Decision', kind='decision', steps=[first, second]),
    ], paid=dict(second, id='standby', api='openai', model='paid'))


def test_fresh_discovery_preserves_order_and_paid_separation(monkeypatch, catalog):
    def get(url, **kwargs):
        assert url == 'https://gateway.invalid/prefix/v1/tasks'
        assert kwargs['allow_redirects'] is False
        return response(catalog)

    monkeypatch.setattr(requests, 'get', get)
    result = client.discover()
    assert result.revision == 7 and result.independent_quotas
    first, second = result.tasks['decision']
    assert first.typed and first.id == 'one' and first.parallelism == 3
    assert second.model == 'local' and second.max_tokens == 60 and second.max_output_tokens == 200
    assert result.paid.model == 'paid'
    with pytest.raises(FrozenInstanceError):
        first.id = 'other'
    catalog.update(revision=8, tasks=[], paid=None)
    assert client.discover() == client.Catalog(8, True, {}, None)


@pytest.mark.parametrize('bad', [dict(revision=True), dict(independent_quotas='false'), dict(tasks={}),
                                 dict(paid='model')])
def test_reject_malformed_catalog(monkeypatch, catalog, bad):
    monkeypatch.setattr(client, 'request', lambda op: catalog | bad)
    with pytest.raises(RuntimeError):
        client.discover()


@pytest.mark.parametrize('bad', [dict(parallelism=0), dict(timeout_seconds=float('nan')),
                                 dict(id=''), dict(model=None), dict(typed=False),
                                 dict(max_output_tokens=True), dict(allow_queries=1),
                                 dict(max_tokens=True), dict(max_tokens=0),
                                 dict(max_tokens=101, max_output_tokens=100)])
def test_reject_malformed_route(monkeypatch, catalog, bad):
    catalog['tasks'][0]['steps'][0].update(bad)
    monkeypatch.setattr(client, 'request', lambda op: catalog)
    with pytest.raises(RuntimeError):
        client.discover()


def test_context_window_is_not_a_generation_default(monkeypatch, catalog):
    step = catalog['tasks'][0]['steps'][1]
    step.update(max_tokens=None, num_ctx=8192, max_output_tokens=8192)
    monkeypatch.setattr(client, 'request', lambda op: catalog)
    assert client.discover().tasks['decision'][1].max_tokens is None


def test_repeated_route_cannot_replay_inference(monkeypatch, catalog):
    steps = catalog['tasks'][0]['steps']
    steps.append(steps[0])
    monkeypatch.setattr(client, 'request', lambda op: catalog)
    with pytest.raises(RuntimeError):
        client.discover()


def test_decisions_response_retains_provenance(monkeypatch):
    result = dict(answers={}, model='actual', usage={'total_tokens': 17})
    monkeypatch.setattr(client, 'request', lambda op, payload: result)
    route = client.RemoteRoute('one', 'decisions', 'primary', typed=True)
    assert route.decisions_response('Story', {}) == result


def test_decisions_preserve_question_and_uncertainty(monkeypatch):
    route = client.RemoteRoute('one', 'decisions', 'primary', typed=True)
    questions = {'dok': {'type': 'noul', 'instructions': 'Documentary?'}}
    answers = {'dok': {'type': 'noul', 'noul': 0.46}}

    def post(url, **kwargs):
        assert url == 'https://gateway.invalid/prefix/v1/decisions'
        assert kwargs['allow_redirects'] is False
        assert kwargs['json'] == dict(id='one', input_text='Story', questions=questions)
        return response(dict(answers=answers, model='primary', usage={'total_tokens': 10}))

    monkeypatch.setattr(requests, 'post', post)
    assert route.decisions_batch('Story', questions) == answers


def test_chat_preserves_response_and_only_sends_supplied_overrides(monkeypatch):
    route = client.RemoteRoute('two', 'ollama', 'local')
    messages = [dict(role='user', content='hello')]
    result = dict(model='local', choices=[dict(message=dict(content='answer'), finish_reason='length')],
                  usage=dict(total_tokens=5))
    sent = []

    def post(url, **kwargs):
        assert url == 'https://gateway.invalid/prefix/v1/chat/completions'
        assert kwargs['allow_redirects'] is False
        sent.append(kwargs['json'])
        return response(result)

    monkeypatch.setattr(requests, 'post', post)
    assert route.complete(messages) == result
    options = dict(temperature=0, max_tokens=200, response_format={'type': 'json_object'})
    assert route.complete(messages, **options) == result
    assert sent == [dict(model='two', messages=messages), dict(model='two', messages=messages, **options)]


@pytest.mark.parametrize('status', [307, 404, 422, 503])
def test_no_replay_and_safe_http_error(monkeypatch, status):
    calls = []

    def post(url, **kwargs):
        calls.append(url)
        return response({'detail': {'field': 'max_tokens', 'limit': 200, 'input': 'private'}}, status)

    monkeypatch.setattr(requests, 'post', post)
    route = client.RemoteRoute('one', 'decisions', 'primary', typed=True)
    with pytest.raises(client.ServiceError) as error:
        route.decisions_batch('Story', {}, attempts=4, wait=True)
    assert len(calls) == 1 and error.value.status_code == status
    assert 'private' not in str(error.value)
    if status == 422:
        assert error.value.field == 'max_tokens' and error.value.limit == 200


def quota_route(monkeypatch, statuses):
    """Answer with the given statuses; sleeping moves a fake clock."""
    clock, calls = [0.0], []

    def post(url, **kwargs):
        calls.append(kwargs['json'])
        return response(dict(answers={'q': {'noul': 0.9}}), statuses(len(calls)))

    monkeypatch.setattr(requests, 'post', post)
    monkeypatch.setattr(client.time, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(client.time, 'sleep', lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    return client.RemoteRoute('one', 'decisions', 'primary', typed=True), clock, calls


def test_decision_waits_for_quota_and_repeats_same_request(monkeypatch, capsys):
    route, clock, calls = quota_route(monkeypatch, lambda n: 429 if n < 4 else 200)
    assert route.decisions_batch('private', {}) == {'q': {'noul': 0.9}}
    assert clock[0] == 30 and len(calls) == 4 and calls[0] == calls[3]
    out = capsys.readouterr().out
    assert out.count('LLM QUOTA: primary') == 1 and 'private' not in out


def test_spent_quota_is_waited_for_once_until_it_returns(monkeypatch):
    status = [429]
    route, clock, calls = quota_route(monkeypatch, lambda n: status[0])
    with pytest.raises(client.ServiceError) as error:
        route.decisions_batch('a', {})
    assert error.value.status_code == 429 and clock[0] == 300
    with pytest.raises(client.ServiceError):
        route.decisions_batch('b', {})
    assert clock[0] == 300
    status[0] = 200
    route.decisions_batch('c', {})
    status[0] = 429
    with pytest.raises(client.ServiceError):
        route.decisions_batch('d', {})
    assert clock[0] == 600


def test_chat_quota_is_not_waited_for(monkeypatch):
    route, clock, calls = quota_route(monkeypatch, lambda n: 429)
    with pytest.raises(client.ServiceError):
        route.complete([])
    assert len(calls) == 1 and clock[0] == 0


def test_no_replay_after_timeout(monkeypatch):
    calls = []

    def post(url, **kwargs):
        calls.append(url)
        raise requests.Timeout('private')

    monkeypatch.setattr(requests, 'post', post)
    with pytest.raises(RuntimeError) as error:
        client.RemoteRoute('two', 'openai', 'chat').complete([])
    assert len(calls) == 1 and 'private' not in str(error.value)


@pytest.mark.parametrize('operation', ['preflight', 'classify', 'plot', '../chat', 'unknown'])
def test_removed_operations_never_dispatch(operation):
    with pytest.raises(ValueError):
        client.request(operation, {})


@pytest.mark.parametrize('operation', ['models', 'budgets'])
def test_metadata_get_only(monkeypatch, operation):
    def get(url, **kwargs):
        assert url == f'https://gateway.invalid/prefix/v1/{operation}'
        assert kwargs['allow_redirects'] is False
        return response({operation: []})

    monkeypatch.setattr(requests, 'get', get)
    assert client.request(operation) == {operation: []}
    with pytest.raises(ValueError):
        client.request(operation, {'path': 'file'})


@pytest.mark.parametrize('url', ['', 'file:///local', 'https://user:pw@example.org',
                                 'https://example.org?redirect=x', 'http://example.org#fragment'])
def test_invalid_service_url_never_dispatches(monkeypatch, url):
    monkeypatch.setenv('LLM_SERVICE_URL', url)
    with pytest.raises(RuntimeError, match='Invalid LLM_SERVICE_URL'):
        client.request('tasks')
