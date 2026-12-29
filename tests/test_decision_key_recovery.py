"""Offline recovery of a typed decision request across independent projects."""

from types import SimpleNamespace

import pytest
import requests

from movie_metadata import llm_provider as provider


FIRST, SECOND = "first-secret", "second-secret"
ANSWERS = {"same_movie": {"type": "noul", "noul": 0.8}}


@pytest.fixture
def transport(monkeypatch):
    calls = []
    outcomes = []

    def post(url, *, headers, json, timeout):
        key = headers.get("x-goog-api-key") or headers["Authorization"].removeprefix("Bearer ")
        calls.append(key)
        status = outcomes.pop(0)
        if isinstance(status, Exception):
            raise status
        return SimpleNamespace(status_code=status, headers={"Retry-After": "60"},
                               json=lambda: {"answers": ANSWERS, "usage": {"total_tokens": 30}})

    monkeypatch.setattr(provider.requests, "post", post)
    monkeypatch.setattr(provider, "time", SimpleNamespace(
        monotonic=lambda: 0, sleep=lambda _: pytest.fail("unexpected quota wait"),
    ))
    return calls, outcomes


def endpoint(api="decisions", second=SECOND, **limits):
    return provider.ConfiguredEndpoint(api, "https://example.test", "model", FIRST,
                                       api_key_1=second, **limits)


@pytest.mark.parametrize("api", ["decisions", "systemone"])
@pytest.mark.parametrize("failure", [401, 403, 408, 500, 503, 599,
                                     requests.Timeout(FIRST), requests.ConnectionError(SECOND)])
def test_less_loaded_key_failure_uses_other_project_then_recovers(transport, api, failure):
    calls, outcomes = transport
    # The previously successful project has higher pressure than the failed key.
    outcomes.extend([200, failure, 200, 200])
    ep = endpoint(api, rpd=2)
    ep.decisions_batch("private", {})
    lines = []
    assert ep.decisions_batch("private", {}, wait=True, log=lines.append) == ANSWERS
    assert "Key 1" in lines[0] and "Key 0" in lines[-1]
    assert "secret" not in repr(lines) and "private" not in repr(lines)
    assert ep.decisions_batch("private", {}) == ANSWERS
    assert calls == [FIRST, SECOND, FIRST, SECOND]


def test_exhausted_projects_stop_once_each_without_leaking_keys(transport):
    calls, outcomes = transport
    outcomes.extend([403, requests.ConnectionError(SECOND)])
    lines = []
    with pytest.raises(RuntimeError, match="ConnectionError") as error:
        endpoint().decisions_batch("private", {}, attempts=4, wait=True, log=lines.append)
    assert calls == [FIRST, SECOND]
    diagnostics = str(error.value) + repr(lines)
    assert "secret" not in diagnostics and "private" not in diagnostics


@pytest.mark.parametrize("status, second", [(400, SECOND), (503, FIRST), (401, "")])
def test_no_retry_for_bad_input_or_one_distinct_project(transport, status, second):
    calls, outcomes = transport
    outcomes.append(status)
    with pytest.raises(RuntimeError, match=str(status)):
        endpoint(second=second).decisions_batch("input", {}, attempts=3, wait=True)
    assert calls == [FIRST]


@pytest.mark.parametrize("limits", [{"rpm": 1}, {"rpd": 1}])
def test_unavailable_alternative_keeps_original_error_without_wait_or_retry_log(transport, limits):
    calls, outcomes = transport
    outcomes.extend([200, 401])
    ep = endpoint(**limits)
    ep.decisions_batch("input", {})
    lines = []
    with pytest.raises(RuntimeError, match="401"):
        ep.decisions_batch("input", {}, wait=True, log=lines.append)
    assert calls == [FIRST, SECOND]
    assert not any("neuer Versuch" in line for line in lines)


def test_unavailable_second_project_does_not_log_a_phantom_429_retry(transport):
    calls, outcomes = transport
    outcomes.extend([200, 429])
    ep = endpoint(rpd=1)
    ep.decisions_batch("input", {})
    lines = []
    with pytest.raises(RuntimeError, match="rate-limited"):
        ep.decisions_batch("input", {}, log=lines.append)
    assert calls == [FIRST, SECOND]
    assert any("429" in line for line in lines)
    assert not any("neuer Versuch" in line for line in lines)


def test_failed_key_cannot_reenter_after_alternate_is_rate_limited(transport):
    calls, outcomes = transport
    outcomes.extend([401, 429])
    with pytest.raises(RuntimeError, match="rate-limited"):
        endpoint().decisions_batch("input", {}, attempts=3)
    assert calls == [FIRST, SECOND]


def test_plot_retry_notifies_once_and_releases_failed_reservation(transport):
    calls, outcomes = transport
    outcomes.extend([requests.Timeout(FIRST), 200, 200])
    ep = endpoint(rpd=1)
    signals = []
    assert ep.decisions("private", on_request=lambda: signals.append(len(calls))).usage.total_tokens == 30
    assert signals == [0]
    assert ep.decisions_batch("input", {}) == ANSWERS
    assert calls == [FIRST, SECOND, FIRST]
