"""Rolling LLM quotas, local by default or shared across jobs via SQLite."""

import hashlib
import json
import math
import sqlite3
import threading
import time
from collections import deque
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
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


class QuotaExhausted(RuntimeError):
    """No eligible project can currently accept a reservation."""


class DailyLimitReached(QuotaExhausted):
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


def _identity(base_url: str, model: str, key: str | tuple[str, str]) -> bytes:
    url = urlsplit(base_url.strip())
    port = url.port or (443 if url.scheme == 'https' else 80)
    parts = (url.scheme, url.hostname, port, url.path.rstrip('/'), model.strip(), key)
    return hashlib.sha256(json.dumps(parts).encode()).digest()


@dataclass
class _Bucket:
    events: deque[Reservation] = field(default_factory=deque)
    until: float = 0.0


# Configured pools can overlap across endpoints and live snapshot revisions.
_project_buckets: dict[bytes, _Bucket] = {}
_project_lock = threading.Lock()


class BudgetPool:
    """Reserve on the least loaded eligible key, rotating ties within a pool."""

    def __init__(self, base_url: str, model: str, keys: tuple[str, ...], *,
                 projects: tuple[str, ...] | None = None,
                 rpm: int | None = None, tpm: int | None = None, rpd: int | None = None):
        self.rpm, self.tpm, self.rpd = rpm, tpm, rpd
        unique = tuple(dict.fromkeys(keys or ('',)))
        legacy = tuple(_identity(base_url, model, key) for key in unique)
        if projects == () and unique == ('',):
            self._ids = (_identity(base_url, model, ('anonymous', '')),)
            self._legacy = ((legacy[0], self._ids[0]),)
        elif projects is not None:
            if len(unique) != len(projects) or not all(p.strip() for p in projects):
                raise ValueError('Provide one project per distinct credential')
            self._ids = tuple(_identity(base_url, model, ('project', p)) for p in projects)
            self._legacy = tuple(zip(legacy, self._ids))
        else:
            self._ids = legacy
            self._legacy = ()
        self._bound_path: Path | None = None
        groups: dict[bytes, list[int]] = {}
        for index, identity in enumerate(self._ids):
            groups.setdefault(identity, []).append(index)
        self._groups = tuple(groups.values())
        self._indices = tuple(group[0] for group in self._groups)
        self.parallelism = len(self._groups)
        self._memory = _project_buckets if projects is not None else {}
        self._next_group = 0
        self._next_key = [0] * self.parallelism
        self._lock = threading.Lock()

    def _guard(self, path: Path | None):
        return _project_lock if path is None and self._legacy else self._lock

    def _bucket(self, index: int) -> _Bucket:
        identity = self._ids[index]
        if identity not in self._memory:
            self._memory[identity] = _Bucket()
        return self._memory[identity]

    @contextmanager
    def _reservation_ledger(self, path: Path | None) -> Iterator[sqlite3.Connection | None]:
        with _ledger(path, write=True) as db:
            if db is not None and self._legacy and self._bound_path != path:
                for old, new in self._legacy:
                    db.execute('UPDATE budget_events SET identity=? WHERE identity=?', (new, old))
                    db.execute('INSERT INTO budget_cooldowns(identity, until) '
                               'SELECT ?, until FROM budget_cooldowns WHERE identity=? '
                               'ON CONFLICT(identity) DO UPDATE SET until=max(until, excluded.until)',
                               (new, old))
                    db.execute('DELETE FROM budget_cooldowns WHERE identity=?', (old,))
            yield db
        # Only mark a migration complete after a successful COMMIT.
        self._bound_path = path

    def __len__(self) -> int:
        return len(self._ids)

    def label(self, index: int) -> str:
        return f'Decisions Key {index}' if len(self) > 1 else 'Decisions'

    def _usage(self, db: sqlite3.Connection | None, index: int, now: float, *,
               reporting: bool = False) -> _Usage:
        need_minute = reporting or self.rpm or self.tpm
        if db is None:
            bucket = self._bucket(index)
            events = bucket.events
            while events and events[0][0] <= now - 86400:
                events.popleft()
            minute = []
            if need_minute:
                for stamp, cost in reversed(events):
                    if stamp <= now - 60:
                        break
                    minute.append((stamp, int(cost)))
                minute.reverse()
            return _Usage(len(events), minute, max(0.0, bucket.until - now))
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
                log: Callable[[str], None] | None = None, exclude: frozenset[int] = frozenset(),
                ) -> tuple[int, Reservation]:
        path = _database
        scope = 'shared' if path else 'process-local'
        tokens = max(1, int(estimated_tokens))
        if self.tpm and tokens > self.tpm:
            if not wait:
                raise QuotaExhausted(f"Endpoint's {scope} token-per-minute limit reached")
            tokens = self.tpm
        last_wait = None
        while True:
            with self._guard(path), self._reservation_ledger(path) as db:
                now = time.time() if db else time.monotonic()
                capacity = None
                for offset in range(self.parallelism):
                    group = (self._next_group + offset) % self.parallelism
                    members = self._groups[group]
                    for step in range(len(members)):
                        position = (self._next_key[group] + step) % len(members)
                        other = members[position]
                        if other not in exclude:
                            break
                    else:
                        continue
                    candidate = self._usage(db, other, now)
                    choice = self._capacity(candidate, now, tokens)
                    if capacity is None or choice[:2] < capacity[:2]:
                        chosen, cursor = group, position
                        index, usage, capacity = other, candidate, choice
                        if choice[:2] == (0, 0):
                            break
                if capacity is None:
                    raise QuotaExhausted('No eligible credentials')
                delay, _, reason = capacity
                if not delay:
                    event = Reservation(now, tokens, index, path)
                    if db is None:
                        self._bucket(index).events.append(event)
                    else:
                        event.row_id = db.execute(
                            'INSERT INTO budget_events(identity, stamp, tokens) VALUES (?, ?, ?)',
                            (self._ids[index], now, tokens)).lastrowid
                    self._next_group = (chosen + 1) % self.parallelism
                    self._next_key[chosen] = (cursor + 1) % len(self._groups[chosen])
                    return index, event
            # A denied first reservation must still commit the legacy merge.
            if reason == 'RPD':
                raise DailyLimitReached(f"Endpoint's {scope} daily request limit reached")
            if not wait:
                if reason == 'HTTP 429 Cooldown':
                    raise QuotaExhausted('Endpoint is temporarily rate-limited')
                kind = 'request' if reason == 'RPM' else 'token'
                raise QuotaExhausted(f"Endpoint's {scope} {kind}-per-minute limit reached")
            # Re-evaluate token reservations at the first expiry.
            poll_after = usage.minute[0][0] + 60 - now if reason == 'TPM' else delay
            if log is not None and last_wait != (index, reason):
                log(f'{self.label(index)} {reason}: Wartezeit {max(0.2, delay):.2f} s')
                last_wait = (index, reason)
            time.sleep(max(0.2, min(poll_after, 5.0)))

    def record_tokens(self, event: Reservation, tokens: int) -> None:
        if tokens > 0:
            with self._guard(event.path), _ledger(event.path, write=True) as db:
                if db is not None:
                    db.execute('UPDATE budget_events SET tokens=? WHERE id=?', (tokens, event.row_id))
                event[1] = float(tokens)

    def _release(self, db: sqlite3.Connection | None, event: Reservation) -> None:
        if db is not None:
            db.execute('DELETE FROM budget_events WHERE id=?', (event.row_id,))
        else:
            events = self._bucket(event.index).events
            for i in range(len(events) - 1, -1, -1):
                if events[i] is event:
                    del events[i]
                    return

    def release(self, event: Reservation) -> None:
        with self._guard(event.path), _ledger(event.path, write=True) as db:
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
        with self._guard(path), _ledger(path, write=True) as db:
            if event is not None:
                index = event.index
                self._release(db, event)
            if db is None:
                bucket = self._bucket(index)
                bucket.until = max(bucket.until, time.monotonic() + delay)
            else:
                db.execute('INSERT INTO budget_cooldowns(identity, until) VALUES (?, ?) '
                           'ON CONFLICT(identity) DO UPDATE SET until=max(until, excluded.until)',
                           (self._ids[index], time.time() + delay))
        return delay

    def available(self) -> bool:
        path = _database
        with self._guard(path), _ledger(path, write=False) as db:
            if path is None:
                now = time.monotonic()
                return any(self._bucket(index).until <= now for index in range(len(self)))
            if db is None:
                return True
            now = time.time()
            return any(not db.execute('SELECT 1 FROM budget_cooldowns WHERE identity=? AND until>?',
                                      (self._ids[index], now)).fetchone() for index in self._indices)

    def _read(self, path: Path | None, indices: range | tuple[int, ...]) -> list[_Usage]:
        with self._guard(path), _ledger(path, write=False) as db:
            if path is not None and db is None:
                return [_Usage(0, [], 0.0) for _ in indices]
            now = time.time() if db else time.monotonic()
            return [self._usage(db, index, now, reporting=True) for index in indices]

    def snapshot(self, *, path: str | Path | None = None) -> list[dict[str, int | float | None]]:
        indices = self._indices
        usages = self._read(Path(path).absolute() if path is not None else _database, indices)
        return [dict(key_index=index, cooldown_seconds=usage.cooldown, rpm=self.rpm,
                     tpm=self.tpm, rpd=self.rpd, requests_minute=len(usage.minute),
                     tokens_minute=usage.tokens, requests_day=usage.day)
                for index, usage in zip(indices, usages)]

    def remaining(self, index: int) -> str:
        usage, = self._read(_database, range(index, index + 1))

        def left(limit: int | None, used: int) -> str:
            return 'unbegrenzt' if limit is None else str(max(0, limit - used))

        return (f'RPM={left(self.rpm, len(usage.minute))} TPM={left(self.tpm, usage.tokens)} '
                f'RPD={left(self.rpd, usage.day)}')
