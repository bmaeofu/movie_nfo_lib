"""Independent classification tasks use the same budgets as plot preflight."""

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
