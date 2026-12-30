import io
import json
from urllib.error import HTTPError

import pytest

from movie_metadata import llm_chat as chat
from movie_metadata.llm_budget import budget_database


MESSAGES = [{"role": "user", "content": "Which title?"}]


@pytest.mark.parametrize("api, usage, expected", [
    ("ollama", {"prompt_eval_count": 11, "eval_count": 5}, 16),
    ("openai", {"usage": {"total_tokens": 9}}, 9),
    ("openai", {"usage": {"prompt_tokens": 9, "completion_tokens": 6}}, 15),
    ("openai", {}, None),
])
def test_shared_usage(tmp_path, monkeypatch, api, usage, expected):
    db = tmp_path / "budget.sqlite"
    settings = chat.Settings(api=api, base_url="https://chat.test/v1", model="test", rpm=3)
    message = {"content": "answer"}
    response = {"message": message} if api == "ollama" else {"choices": [{"message": message}]}
    monkeypatch.setattr(chat, "_http_post", lambda *args: (200, json.dumps({**response, **usage})))
    with budget_database(db):
        assert chat._ask(settings, MESSAGES) == "answer"
    row, = settings.budget.snapshot(path=db)
    assert row["rpm"] == 3
    assert row["requests_day"] == row["requests_minute"] == 1
    if expected is None:
        assert row["tokens_minute"] > 0
    else:
        assert row["tokens_minute"] == expected


def test_physical_retries_reserve_and_release(tmp_path, monkeypatch):
    db = tmp_path / "budget.sqlite"
    settings = chat.Settings(base_url="https://chat.test", model="model", reasoning="low")
    seen = []

    def post(url, payload, headers, timeout):
        row, = settings.budget.snapshot(path=db)
        seen.append((timeout, payload.get("reasoning_effort"), row["requests_day"]))
        if len(seen) == 1:
            raise TimeoutError
        if len(seen) == 2:
            return 400, "unsupported"
        return 503, "busy"

    monkeypatch.setattr(chat, "_http_post", post)
    with budget_database(db), pytest.raises(chat.RequestError, match="503"):
        chat._ask(settings, MESSAGES)
    assert seen == [(settings.timeout, "low", 1), (settings.slow_timeout, "low", 1),
                    (settings.timeout, None, 1)]
    row, = settings.budget.snapshot(path=db)
    assert row["requests_day"] == row["tokens_minute"] == 0


def test_retry_after_is_shared_before_paid_request(tmp_path, monkeypatch):
    db = tmp_path / "budget.sqlite"
    settings = chat.Settings(base_url="https://chat.test", model="free", api_key="private-key", rpm=0)
    other = chat.Settings(base_url=settings.base_url, model=settings.model, api_key=settings.api_key)
    paid = chat.Settings(base_url="https://paid.test", model="paid", api_key="other-key")
    monkeypatch.setattr(chat, "fallback_settings", lambda primary: paid)
    monkeypatch.setattr(chat, "RETRY_DELAY_SECONDS", 0)
    calls = []

    def send(request, timeout):
        calls.append(request.host)
        if request.host == "chat.test":
            raise HTTPError(request.full_url, 429, "busy", {"Retry-After": "180"},
                            io.BytesIO(b"quota private-key"))
        row, = other.budget.snapshot(path=db)
        assert 170 < row["cooldown_seconds"] <= 180
        assert row["requests_day"] == 0
        return type("Response", (io.BytesIO,), {"status": 200})(
            b'{"choices":[{"message":{"content":"ok"}}]}')

    monkeypatch.setattr(chat._opener, "open", send)
    lines = []
    with budget_database(db):
        session = chat.ChatSession(settings)
        assert session.ask(MESSAGES, lines.append) == "ok"
        assert not other.budget.available()
    assert calls == ["chat.test", "paid.test"]
    assert settings.api_key not in repr(settings) + str(lines)
    assert paid.api_key not in repr(paid) + str(lines)


def test_daily_limit_routes_next_turn_to_paid_without_repeating_free(tmp_path, monkeypatch):
    settings = chat.Settings(base_url="https://chat.test", model="free", rpm=0, rpd=1)
    paid = chat.Settings(base_url="https://paid.test", model="paid", api_key="paid", rpm=0)
    monkeypatch.setattr(chat, "fallback_settings", lambda primary: paid)
    calls = []

    def post(url, payload, headers, timeout):
        calls.append(payload["model"])
        return 200, '{"choices":[{"message":{"content":"ok"}}]}'

    monkeypatch.setattr(chat, "_http_post", post)
    with budget_database(tmp_path / "budget.sqlite"):
        session = chat.ChatSession(settings)
        for _ in range(3):
            assert session.ask(MESSAGES, lambda line: None) == "ok"
    assert calls == ["free", "paid", "paid"]


def test_transient_429_waits_for_cooldown_before_retry(monkeypatch):
    settings = chat.Settings(base_url="https://chat.test", model="free", rpm=0)
    now = 100.0
    calls = []

    def sleep(seconds):
        nonlocal now
        now += seconds

    def post(url, payload, headers, timeout):
        calls.append(now)
        if len(calls) == 1:
            raise chat.RequestError(429, "busy", "22")
        return 200, '{"choices":[{"message":{"content":"ok"}}]}'

    monkeypatch.setattr(chat.time, "monotonic", lambda: now)
    monkeypatch.setattr(chat.time, "sleep", sleep)
    monkeypatch.setattr(chat, "_http_post", post)
    assert chat.ChatSession(settings).ask(MESSAGES, lambda line: None) == "ok"
    assert calls == [100, 122]


def test_fallback_requires_distinct_model_and_own_credentials():
    settings = chat.Settings(model="free")
    env = {"LLM_CHAT_API_KEY": "secret", "LLM_CHAT_PAID_BASE_URL": "https://paid.test",
           "LLM_CHAT_PAID_MODEL": "other"}
    assert chat.fallback_settings(settings, env) is None
    env["LLM_CHAT_PAID_API_KEY"] = "paid-key"
    assert chat.fallback_settings(settings, env).api_key == "paid-key"
    env["LLM_CHAT_PAID_MODEL"] = settings.model
    assert chat.fallback_settings(settings, env) is None


def test_chat_key_failover_and_shared_cooldown(monkeypatch, tmp_path):
    calls = []
    settings = chat.Settings(model='test', base_url='https://test.invalid',
                             credentials=('first-secret', 'second-secret', 'third-secret'),
                             projects=('a', 'b', 'c'), rpm=1)

    def post(url, payload, headers, timeout):
        calls.append(headers['Authorization'])
        if len(calls) == 1:
            return 403, 'first-secret'
        if len(calls) == 2:
            raise chat.RequestError(429, 'second-secret', '45')
        return 200, '{"choices":[{"message":{"content":"ok"}}]}'

    monkeypatch.setattr(chat, '_http_post', post)
    with budget_database(tmp_path / 'chat.sqlite'):
        assert chat._ask(settings, MESSAGES) == 'ok'
        rows = settings.budget.snapshot()
    assert calls == [f'Bearer {key}' for key in settings.credentials]
    assert 'secret' not in repr(settings)
    assert [row['requests_day'] for row in rows] == [0, 0, 1]
    assert 40 < rows[1]['cooldown_seconds'] <= 45


def test_pooled_timeout_does_not_replay_failed_key(monkeypatch, tmp_path):
    settings = chat.Settings(model='test', base_url='https://test.invalid',
                             credentials=('first', 'second'), projects=('a', 'b'))
    calls = []

    def post(url, payload, headers, timeout):
        calls.append((headers['Authorization'], timeout))
        if len(calls) == 1:
            raise TimeoutError('secret')
        return 503, 'secret'

    monkeypatch.setattr(chat, '_http_post', post)
    with budget_database(tmp_path / 'limits.sqlite'), pytest.raises(chat.RequestError) as error:
        chat._ask(settings, MESSAGES)
    assert calls == [('Bearer first', settings.timeout), ('Bearer second', settings.slow_timeout)]
    assert error.value.status == 503
    assert 'secret' not in repr(vars(error.value))
