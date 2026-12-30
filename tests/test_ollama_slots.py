import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from movie_metadata.ollama_slots import OllamaBusy, async_slot, slot


FIRST = 'http://one:11434/v1'
SECOND = 'https://two:443/v1/'


def test_distinct_servers_and_ports():
    with slot(FIRST, 'plot'), slot(SECOND, 'regex'):
        with pytest.raises(OllamaBusy), slot('https://TWO', 'regex', queue_timeout=0):
            pytest.fail('second server exceeded default capacity')
        with slot('http://one:9999', 'plot'):
            with pytest.raises(OllamaBusy) as exc, slot('http://user:secret@one:11434', 'epg', queue_timeout=0):
                pytest.fail('credentials bypassed physical host limit')
            assert 'secret' not in str(exc.value)
            assert 'one:11434' not in str(exc.value)


@pytest.mark.parametrize('caps', [(2, 4), (4, 2)])
def test_overlapping_snapshots_respect_active_capacity_and_model(caps):
    with slot(FIRST, 'a', max_parallel=caps[0]):
        with pytest.raises(OllamaBusy), slot(FIRST, 'b', max_parallel=4, queue_timeout=0):
            pytest.fail('different models overlapped')
        with slot('http://ONE:11434/', 'a:latest', max_parallel=caps[1]):
            with pytest.raises(OllamaBusy), slot(FIRST, 'a', max_parallel=4, queue_timeout=0):
                pytest.fail('capacity exceeded')
        with pytest.raises(OllamaBusy), slot(FIRST, 'b', queue_timeout=0):
            pytest.fail('last active request lost its slot')
    with slot(FIRST, 'b', max_parallel=2), slot(FIRST, 'b', max_parallel=2):
        with pytest.raises(OllamaBusy), slot(FIRST, 'b', max_parallel=2, queue_timeout=0):
            pytest.fail('new snapshot capacity exceeded')


def test_thread_contention_and_exception_release():
    def request():
        with slot(FIRST, 'a', queue_timeout=0):
            raise ValueError('provider failed')

    with ThreadPoolExecutor(max_workers=1) as pool:
        with slot(FIRST, 'a'), pytest.raises(OllamaBusy):
            pool.submit(request).result(timeout=2)
        with pytest.raises(ValueError, match='provider failed'):
            pool.submit(request).result(timeout=2)
        with slot(FIRST, 'b'), pytest.raises(OllamaBusy):
            pool.submit(request).result(timeout=2)


def test_positive_timeout_does_not_consume_capacity():

    async def contend():
        async with async_slot(FIRST, 'a'):
            with pytest.raises(OllamaBusy), slot(FIRST, 'b', queue_timeout=0.01):
                pytest.fail('sync timeout ignored')
            with pytest.raises(OllamaBusy):
                async with async_slot(FIRST, 'b', queue_timeout=0.01):
                    pytest.fail('async timeout ignored')
        async with async_slot(FIRST, 'b'):
            with pytest.raises(OllamaBusy), slot(FIRST, 'a', queue_timeout=0):
                pytest.fail('timeout freed the active slot')

    asyncio.run(contend())


def test_thread_release_wakes_async_waiter():
    held, release = Event(), Event()

    def hold():
        with slot(FIRST, 'a'):
            held.set()
            assert release.wait(5)

    async def contend():
        started = asyncio.Event()

        async def wait_for_host():
            started.set()
            async with async_slot(FIRST, 'b'):
                return release.is_set()

        task = asyncio.create_task(wait_for_host())
        await started.wait()
        async with async_slot(SECOND, 'a'):
            assert not task.done()
            release.set()
        assert await asyncio.wait_for(task, 2)

    with ThreadPoolExecutor(max_workers=1) as pool:
        worker = pool.submit(hold)
        try:
            assert held.wait(2)
            asyncio.run(contend())
        finally:
            release.set()
        worker.result(timeout=2)


def test_cancellation_waiting_and_holding():

    async def contend():
        started, acquired = asyncio.Event(), asyncio.Event()

        async def request():
            started.set()
            async with async_slot(FIRST, 'b'):
                acquired.set()
                await asyncio.Event().wait()

        with slot(FIRST, 'a'):
            waiting = asyncio.create_task(request())
            await started.wait()
            waiting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiting
            assert not acquired.is_set()
        holding = asyncio.create_task(request())
        await asyncio.wait_for(acquired.wait(), 2)
        holding.cancel()
        with pytest.raises(asyncio.CancelledError):
            await holding
        with slot(FIRST, 'c'), pytest.raises(OllamaBusy):
            async with async_slot(FIRST, 'b', queue_timeout=0):
                pytest.fail('cancelled request corrupted capacity')

    asyncio.run(contend())
