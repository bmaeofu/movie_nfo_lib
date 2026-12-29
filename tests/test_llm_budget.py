"""Offline quota accounting across roles, threads and independent CLI workers."""

import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from movie_metadata import llm_budget, llm_provider
from movie_metadata.llm_budget import BudgetPool, budget_database


URL = 'https://private-host.test/v1'
KEY = 'unique-secret-1234'


def test_scope_and_identity(tmp_path):
    path = tmp_path / 'budget.sqlite'
    endpoint = llm_provider.ConfiguredEndpoint('decisions', URL, 'model', KEY, rpd=1)
    other = BudgetPool('https://PRIVATE-host.test:443/v1/', 'model', ('different', KEY), rpd=1)
    assert endpoint.budget.snapshot(path=path)[0]['requests_day'] == 0
    assert not path.exists()
    endpoint.reserve(1)
    with budget_database(str(path)):
        with ThreadPoolExecutor(max_workers=1) as executor:
            event = executor.submit(endpoint.reserve, 7).result()
        assert other.snapshot(path=path)[1]['tokens_minute'] == 7
        assert other.acquire(3, wait=False)[0] == 0
        with pytest.raises(RuntimeError, match='daily'):
            other.acquire(1, wait=True)
        BudgetPool(URL, 'other', (KEY,), rpd=1).acquire(1, wait=False)
        BudgetPool('https://another.test', 'model', (KEY,), rpd=1).acquire(1, wait=False)
        with budget_database(tmp_path / 'other.sqlite'):
            endpoint.reserve(3)
            endpoint.record_tokens(event, 5)
        assert endpoint.budget.snapshot(path=path)[0]['tokens_minute'] == 5
        endpoint.release(event)
        assert endpoint.budget.snapshot(path=path)[0]['requests_day'] == 0
    with pytest.raises(RuntimeError, match='daily'):
        endpoint.reserve(1)


def test_rolling_limits_reconciliation_and_cleanup(tmp_path, monkeypatch):
    path = tmp_path / 'budget.sqlite'
    now = 100000.0
    monkeypatch.setattr(llm_budget.time, 'time', lambda: now)
    pool = BudgetPool(URL, 'model', (KEY, KEY), tpm=20, rpm=2, rpd=2)
    with budget_database(path):
        _, first = pool.acquire(10, wait=False)
        _, second = pool.acquire(10, wait=False)
        pool.record_tokens(first, 17)
        pool.release(second)
        with pytest.raises(RuntimeError, match='token'):
            pool.acquire(4, wait=False)
        pool.acquire(3, wait=False)
        now += 60
        assert pool.snapshot(path=path) == [dict(key_index=0, cooldown_seconds=0.0,
            rpm=2, tpm=20, rpd=2, requests_minute=0, tokens_minute=0, requests_day=2)]
        with pytest.raises(RuntimeError, match='daily'):
            pool.acquire(1, wait=True)
        pool.rate_limited('30')
        now += 86400 - 60
        pool.acquire(8, wait=False)
        pool.release(first)
        assert pool.snapshot(path=path)[0]['tokens_minute'] == 8
    with closing(sqlite3.connect(path)) as db:
        assert db.execute('SELECT count(*) FROM budget_events').fetchone() == (1,)
        assert db.execute('SELECT count(*) FROM budget_cooldowns').fetchone() == (0,)


def test_transport_and_chat_share_cooldown_without_secrets_or_locked_io(tmp_path, monkeypatch):
    path = tmp_path / 'budget.sqlite'
    now = 100000.0
    monkeypatch.setattr(llm_budget.time, 'time', lambda: now)
    endpoint = llm_provider.ConfiguredEndpoint('decisions', URL, 'model', KEY, api_key_1='second-secret')
    chat = BudgetPool(URL, 'model', (KEY,))
    logs = []

    def post(url, *, json, headers, timeout):
        with closing(sqlite3.connect(path, timeout=0)) as db:
            db.execute('BEGIN IMMEDIATE')
        if headers['x-goog-api-key'] == KEY:
            return SimpleNamespace(status_code=429, headers={'Retry-After': '12'})
        return SimpleNamespace(status_code=200, json=lambda: {
            'answers': {'q': 'private-answer'}, 'usage': {'total_tokens': 9}})

    monkeypatch.setattr(llm_provider.requests, 'post', post)
    with budget_database(path):
        endpoint.decisions_batch('private-input', {'q': 'private-question'}, log=logs.append)
        assert not chat.available()
        chat.rate_limited('2')
        a, b = endpoint.budget.snapshot(path=path)
        assert a['requests_day'] == 0 and a['cooldown_seconds'] == 12
        assert b['tokens_minute'] == 9 and endpoint.available()
        with pytest.raises(RuntimeError, match='rate-limited'):
            chat.acquire(1, wait=False)
        now += 12
        assert chat.available()
    for secret in (KEY, 'second-secret', 'private-host', 'private-input', 'private-question', 'private-answer'):
        assert secret.encode() not in path.read_bytes()
        assert secret not in repr(logs)


def test_typed_endpoint_url_and_base_share_one_quota(tmp_path):
    base = llm_provider.ConfiguredEndpoint('decisions', URL, 'model', KEY, rpm=1)
    full = llm_provider.ConfiguredEndpoint('decisions', URL + '/decisions/', 'model', KEY,
                                           rpm=1, role='fallback')
    with budget_database(tmp_path / 'budget.sqlite'):
        base.reserve(1)
        with pytest.raises(RuntimeError, match='request-per-minute'):
            full.reserve(1)


def test_failed_cooldown_does_not_release_reservation(tmp_path):
    path = tmp_path / 'budget.sqlite'
    pool = BudgetPool(URL, 'model', (KEY,), rpm=1)
    with budget_database(path):
        _, event = pool.acquire(1, wait=False)
        with closing(sqlite3.connect(path)) as db:
            db.execute("CREATE TRIGGER reject BEFORE INSERT ON budget_cooldowns "
                       "BEGIN SELECT RAISE(ABORT, 'write failed'); END")
        with pytest.raises(sqlite3.IntegrityError, match='write failed'):
            pool.rate_limited('30', event=event)
        with pytest.raises(RuntimeError, match='request-per-minute'):
            pool.acquire(1, wait=False)


def test_wait_yields_database_to_other_workers(tmp_path, monkeypatch):
    path = tmp_path / 'budget.sqlite'
    now = 100000.0
    monkeypatch.setattr(llm_budget.time, 'time', lambda: now)
    pool = BudgetPool(URL, 'model', (KEY,), tpm=10)
    other = BudgetPool(URL, 'model', (KEY,), tpm=10)

    def sleep(seconds):
        nonlocal now
        with closing(sqlite3.connect(path, timeout=0)) as db:
            db.execute('BEGIN IMMEDIATE')
        now += seconds
        other.record_tokens(pending, 4)

    monkeypatch.setattr(llm_budget.time, 'sleep', sleep)
    with budget_database(path):
        _, pending = other.acquire(10, wait=False)
        pool.acquire(6, wait=True)
        assert now == 100005
        assert pool.snapshot(path=path)[0]['tokens_minute'] == 10


def test_sqlite_errors_do_not_bypass_quota(tmp_path, monkeypatch):
    path = tmp_path / 'budget.sqlite'
    path.write_bytes(b'not a database')
    endpoint = llm_provider.ConfiguredEndpoint('decisions', URL, 'model', KEY)
    monkeypatch.setattr(llm_provider.requests, 'post', lambda *a, **kw: pytest.fail('sent without quota'))
    with budget_database(path), pytest.raises(sqlite3.DatabaseError):
        endpoint.decisions_batch('input', {})


def test_simultaneous_workers_and_abandoned_reservations(tmp_path, monkeypatch):
    path = tmp_path / 'budget.sqlite'
    script = '''
import os, sys
from movie_metadata.llm_budget import BudgetPool, budget_database
with budget_database(sys.argv[1]):
    pool = BudgetPool('https://private-host.test/v1', 'model', ('a', 'b'), rpm=1)
    print('ready', flush=True)
    input()
    try:
        index, event = pool.acquire(7, wait=False)
    except RuntimeError as exc:
        if 'request-per-minute' not in str(exc):
            raise
        index = 2
    os._exit(index + 10)
'''
    workers = []
    try:
        for _ in range(3):
            workers.append(subprocess.Popen([sys.executable, '-c', script, str(path)],
                cwd=Path(__file__).resolve().parents[1], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True))
        for worker in workers:
            assert worker.stdout.readline().strip() == 'ready'
        for worker in workers:
            worker.stdin.write('go\n')
            worker.stdin.close()
        assert sorted(worker.wait(timeout=15) for worker in workers) == [10, 11, 12]
    finally:
        for worker in workers:
            worker.kill()
            worker.wait()
            worker.stdin.close()
            worker.stdout.close()
    pool = BudgetPool(URL, 'model', ('a', 'b'), rpm=1)
    assert [row['tokens_minute'] for row in pool.snapshot(path=path)] == [7, 7]
    later = llm_budget.time.time() + 61
    monkeypatch.setattr(llm_budget.time, 'time', lambda: later)
    with budget_database(path):
        pool.acquire(1, wait=False)
    assert [row['requests_minute'] for row in pool.snapshot(path=path)] == [1, 0]
