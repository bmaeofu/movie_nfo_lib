"""Process-local Ollama admission control shared by threads and asyncio loops."""

from __future__ import annotations

import asyncio
import threading
from contextlib import asynccontextmanager, contextmanager
from typing import AsyncIterator, Iterator
from urllib.parse import urlsplit


class OllamaBusy(RuntimeError):
    """The configured server did not become available within the queue timeout."""


class _Gate:
    def __init__(self) -> None:
        self.condition = threading.Condition()
        self.waiters: set[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = set()
        self.model = ''
        self.limits: list[int] = []

    def try_enter(self, model: str, limit: int) -> bool:
        # Called with the condition held. Notifications never reserve capacity:
        # a cancelled waiter cannot leave behind an acquired slot.
        # A newer snapshot cannot raise the cap of a still-running request.
        if self.limits and (self.model != model or len(self.limits) >= min(limit, min(self.limits))):
            return False
        self.model = model
        self.limits.append(limit)
        return True

    async def enter_async(self, model: str, limit: int, timeout: float) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while True:
            with self.condition:
                if self.try_enter(model, limit):
                    return
                if loop.time() >= deadline:
                    raise OllamaBusy('Ollama server busy')
                event = asyncio.Event()
                waiter = (loop, event)
                self.waiters.add(waiter)
            timer = loop.call_at(deadline, event.set)
            try:
                await event.wait()
            finally:
                timer.cancel()
                with self.condition:
                    self.waiters.discard(waiter)
            if loop.time() >= deadline:
                raise OllamaBusy('Ollama server busy')

    def leave(self, limit: int) -> None:
        with self.condition:
            self.limits.remove(limit)
            self.condition.notify_all()
            for loop, event in self.waiters:
                loop.call_soon_threadsafe(event.set)
            self.waiters.clear()


_gates: dict[tuple[str, int], _Gate] = {}
_registry_lock = threading.Lock()


def _address(url: str) -> tuple[str, int] | None:
    if not url:
        return None
    try:
        parsed = urlsplit(url.strip())
        if not parsed.hostname or parsed.scheme not in ('http', 'https'):
            return None
        port = parsed.port
    except ValueError:
        return None
    return parsed.hostname, port if port is not None else (443 if parsed.scheme == 'https' else 80)


def _gate_for(base_url: str) -> _Gate | None:
    address = _address(base_url)
    if address is None:
        return None
    with _registry_lock:
        if address not in _gates:
            _gates[address] = _Gate()
        return _gates[address]


@contextmanager
def slot(base_url: str, model: str, *, max_parallel: int = 1, queue_timeout: float = 3) -> Iterator[None]:
    gate = _gate_for(base_url)
    if gate is None:
        yield
        return
    model = model.removesuffix(':latest')
    with gate.condition:
        if not gate.condition.wait_for(lambda: gate.try_enter(model, max_parallel), queue_timeout):
            raise OllamaBusy('Ollama server busy')
    try:
        yield
    finally:
        gate.leave(max_parallel)


@asynccontextmanager
async def async_slot(base_url: str, model: str, *, max_parallel: int = 1,
                     queue_timeout: float = 3) -> AsyncIterator[None]:
    gate = _gate_for(base_url)
    if gate is None:
        yield
        return
    await gate.enter_async(model.removesuffix(':latest'), max_parallel, queue_timeout)
    try:
        yield
    finally:
        gate.leave(max_parallel)
