"""Rolling LLM quotas, local by default or shared across jobs via SQLite."""

import hashlib
import json
import math
import sqlite3
import threading
import time
from collections import deque
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator
from os import getenv
from urllib.parse import urlsplit


_database = Path(getenv("LLM_BUDGET_DB")).absolute() if getenv("LLM_BUDGET_DB") else None


@contextmanager
def budget_database(path: str | Path) -> Iterator[None]:
    """Select a process-wide ledger for the job, including its worker threads."""
    global _database
    previous = _database
    _database = Path(path).absolute()
    try:
        yield
    finally:
        _database = previous


class DailyLimitReached(RuntimeError):
    """The rolling 24-hour request allowance is exhausted."""


class Reservation(list[float]):
    """Preserve the endpoint's [timestamp, token cost] return value."""

    def __init__(self, now: float, tokens: int, index: int, path: Path | None):
        super().__init__((now, float(tokens)))
        self.index = index
        self.path = path
        self.row_id: int | None = None


@dataclass
class _Usage:
    day: int
    minute: list[tuple[float, int]]
    cooldown: float

    @property
    def tokens(self) -> int:
        return sum(cost for _, cost in self.minute)


@contextmanager
def _ledger(path: Path | None, *, write: bool) -> Iterator[sqlite3.Connection | None]:
    if path is None or (not write and not path.exists()):
        yield None
        return
    target = str(path) if write else path.as_uri() + '?mode=ro'
    with closing(sqlite3.connect(target, uri=not write)) as db, db:
        db.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
        if write:
            # Never reuse a pruned reservation ID for a late response.
            db.execute('CREATE TABLE IF NOT EXISTS budget_events ('
                       'id INTEGER PRIMARY KEY AUTOINCREMENT, identity BLOB NOT NULL, '
                       'stamp REAL NOT NULL, tokens INTEGER NOT NULL)')
            db.execute('CREATE INDEX IF NOT EXISTS budget_usage ON budget_events(identity, stamp)')
            db.execute('CREATE INDEX IF NOT EXISTS budget_expiry ON budget_events(stamp)')
            db.execute('CREATE TABLE IF NOT EXISTS budget_cooldowns ('
                       'identity BLOB PRIMARY KEY, until REAL NOT NULL)')
            now = time.time()
            db.execute('DELETE FROM budget_events WHERE stamp <= ?', (now - 86400,))
            db.execute('DELETE FROM budget_cooldowns WHERE until <= ?', (now,))
        elif not db.execute("SELECT 1 FROM sqlite_master WHERE name='budget_events'").fetchone():
            # A first writer may have created the file but not yet committed.
            yield None
            return
        yield db


def _identity(base_url: str, model: str, key: str) -> bytes:
    url = urlsplit(base_url.strip())
    port = url.port or (443 if url.scheme == 'https' else 80)
    parts = (url.scheme, url.hostname, port, url.path.rstrip('/'), model.strip(), key)
    return hashlib.sha256(json.dumps(parts).encode()).digest()


class BudgetPool:
    """Reserve on the least loaded eligible key, rotating ties within a pool."""

    def __init__(self, base_url: str, model: str, keys: tuple[str, ...], *,
                 rpm: int | None = None, tpm: int | None = None, rpd: int | None = None):
        self.rpm, self.tpm, self.rpd = rpm, tpm, rpd
        self._ids = tuple(_identity(base_url, model, key) for key in dict.fromkeys(keys or ('',)))
        self._events: list[deque[Reservation]] = [deque() for _ in self._ids]
        self._cooldowns = [0.0] * len(self._ids)
        self._next_key = 0
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._ids)

    def label(self, index: int) -> str:
        return f'Decisions Key {index}' if len(self) > 1 else 'Decisions'

    def _usage(self, db: sqlite3.Connection | None, index: int, now: float, *,
               reporting: bool = False) -> _Usage:
        need_minute = reporting or self.rpm or self.tpm
        if db is None:
            events = self._events[index]
            while events and events[0][0] <= now - 86400:
                events.popleft()
            minute = []
            if need_minute:
                for stamp, cost in reversed(events):
                    if stamp <= now - 60:
                        break
                    minute.append((stamp, int(cost)))
                minute.reverse()
            return _Usage(len(events), minute, max(0.0, self._cooldowns[index] - now))
        identity = self._ids[index]
        day = 0
        if reporting or self.rpd:
            day, = db.execute('SELECT count(*) FROM budget_events WHERE identity=? AND stamp>?',
                              (identity, now - 86400)).fetchone()
        minute = []
        if need_minute:
            minute = db.execute('SELECT stamp, tokens FROM budget_events WHERE identity=? AND stamp>? '
                                'ORDER BY stamp', (identity, now - 60)).fetchall()
        row = db.execute('SELECT until FROM budget_cooldowns WHERE identity=?', (identity,)).fetchone()
        return _Usage(day, minute, max(0.0, row[0] - now) if row else 0.0)

    def _capacity(self, usage: _Usage, now: float, tokens: int) -> tuple[float, float, str]:
        if self.rpd is not None and usage.day >= self.rpd:
            return math.inf, 1.0, 'RPD'
        delay = usage.cooldown
        reason = 'HTTP 429 Cooldown' if delay else ''
        pressure = usage.day / self.rpd if self.rpd else 0.0
        count = len(usage.minute)
        if self.rpm:
            pressure = max(pressure, count / self.rpm)
            if count >= self.rpm:
                seconds = usage.minute[count - self.rpm][0] + 60 - now
                if seconds > delay:
                    delay, reason = seconds, 'RPM'
        if self.tpm:
            used = usage.tokens
            pressure = max(pressure, used / self.tpm)
            excess = used + tokens - self.tpm
            for timestamp, cost in usage.minute:
                if excess <= 0:
                    break
                excess -= cost
                seconds = timestamp + 60 - now
                if seconds > delay:
                    delay, reason = seconds, 'TPM'
        return delay, pressure, reason

    def acquire(self, estimated_tokens: int, *, wait: bool,
                log: Callable[[str], None] | None = None, only_index: int | None = None,
                ) -> tuple[int, Reservation]:
        path = _database
        scope = 'shared' if path else 'process-local'
        tokens = max(1, int(estimated_tokens))
        if self.tpm and tokens > self.tpm:
            if not wait:
                raise RuntimeError(f"Endpoint's {scope} token-per-minute limit reached")
            tokens = self.tpm
        last_wait = None
        while True:
            with self._lock, _ledger(path, write=True) as db:
                now = time.time() if db else time.monotonic()
                index = self._next_key if only_index is None else only_index
                usage = self._usage(db, index, now)
                capacity = self._capacity(usage, now, tokens)
                if only_index is None:
                    for offset in range(1, len(self)):
                        other = (self._next_key + offset) % len(self)
                        candidate = self._usage(db, other, now)
                        choice = self._capacity(candidate, now, tokens)
                        if choice[:2] < capacity[:2]:
                            index, usage, capacity = other, candidate, choice
                delay, _, reason = capacity
                if not delay:
                    event = Reservation(now, tokens, index, path)
                    if db is None:
                        self._events[index].append(event)
                    else:
                        event.row_id = db.execute(
                            'INSERT INTO budget_events(identity, stamp, tokens) VALUES (?, ?, ?)',
                            (self._ids[index], now, tokens)).lastrowid
                    self._next_key = (index + 1) % len(self)
                    return index, event
                if reason == 'RPD':
                    raise DailyLimitReached(f"Endpoint's {scope} daily request limit reached")
                if not wait:
                    if reason == 'HTTP 429 Cooldown':
                        raise RuntimeError('Endpoint is temporarily rate-limited')
                    kind = 'request' if reason == 'RPM' else 'token'
                    raise RuntimeError(f"Endpoint's {scope} {kind}-per-minute limit reached")
                # Re-evaluate token reservations at the first expiry.
                poll_after = usage.minute[0][0] + 60 - now if reason == 'TPM' else delay
            if log is not None and last_wait != (index, reason):
                log(f'{self.label(index)} {reason}: Wartezeit {max(0.2, delay):.2f} s')
                last_wait = (index, reason)
            time.sleep(max(0.2, min(poll_after, 5.0)))

    def record_tokens(self, event: Reservation, tokens: int) -> None:
        if tokens > 0:
            with self._lock, _ledger(event.path, write=True) as db:
                if db is not None:
                    db.execute('UPDATE budget_events SET tokens=? WHERE id=?', (tokens, event.row_id))
                event[1] = float(tokens)

    def _release(self, db: sqlite3.Connection | None, event: Reservation) -> None:
        if db is not None:
            db.execute('DELETE FROM budget_events WHERE id=?', (event.row_id,))
        else:
            events = self._events[event.index]
            for i in range(len(events) - 1, -1, -1):
                if events[i] is event:
                    del events[i]
                    return

    def release(self, event: Reservation) -> None:
        with self._lock, _ledger(event.path, write=True) as db:
            self._release(db, event)

    def rate_limited(self, retry_after: str | None, *, index: int = 0,
                     event: Reservation | None = None) -> float:
        """Publish the cooldown and remove a rejected reservation atomically."""
        try:
            delay = max(1.0, float(retry_after or 60))
            if not math.isfinite(delay):
                delay = 60.0
        except (TypeError, ValueError):
            delay = 60.0
        path = event.path if event is not None else _database
        with self._lock, _ledger(path, write=True) as db:
            if event is not None:
                index = event.index
                self._release(db, event)
            if db is None:
                self._cooldowns[index] = max(self._cooldowns[index], time.monotonic() + delay)
            else:
                db.execute('INSERT INTO budget_cooldowns(identity, until) VALUES (?, ?) '
                           'ON CONFLICT(identity) DO UPDATE SET until=max(until, excluded.until)',
                           (self._ids[index], time.time() + delay))
        return delay

    def available(self) -> bool:
        path = _database
        with self._lock, _ledger(path, write=False) as db:
            if path is None:
                return min(self._cooldowns) <= time.monotonic()
            if db is None:
                return True
            now = time.time()
            return any(not db.execute('SELECT 1 FROM budget_cooldowns WHERE identity=? AND until>?',
                                      (identity, now)).fetchone() for identity in self._ids)

    def _read(self, path: Path | None, indices: range) -> list[_Usage]:
        with self._lock, _ledger(path, write=False) as db:
            if path is not None and db is None:
                return [_Usage(0, [], 0.0) for _ in indices]
            now = time.time() if db else time.monotonic()
            return [self._usage(db, index, now, reporting=True) for index in indices]

    def snapshot(self, *, path: str | Path) -> list[dict[str, int | float | None]]:
        usages = self._read(Path(path).absolute(), range(len(self)))
        return [dict(key_index=index, cooldown_seconds=usage.cooldown, rpm=self.rpm,
                     tpm=self.tpm, rpd=self.rpd, requests_minute=len(usage.minute),
                     tokens_minute=usage.tokens, requests_day=usage.day)
                for index, usage in enumerate(usages)]

    def remaining(self, index: int) -> str:
        usage, = self._read(_database, range(index, index + 1))

        def left(limit: int | None, used: int) -> str:
            return 'unbegrenzt' if limit is None else str(max(0, limit - used))

        return (f'RPM={left(self.rpm, len(usage.minute))} TPM={left(self.tpm, usage.tokens)} '
                f'RPD={left(self.rpd, usage.day)}')
