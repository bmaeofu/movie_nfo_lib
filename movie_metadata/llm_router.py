"""Shared LLM routing. The calling task supplies labels, prompts and scoring."""

from __future__ import annotations

import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import cache
from itertools import islice
from pathlib import Path
from typing import Any, Callable, Generic, Iterable, Iterator, Mapping, Sequence, TypeVar

from . import llm_chat as chat
from . import llm_client
from .llm_budget import BudgetPool
from .llm_chat import Settings, RequestError
from .llm_provider import DECISION_PROTOCOLS, load_configured_endpoints

DECISION_MAX_QUESTIONS = 255
DECISION_ATTEMPTS = 4
Item = tuple[str, ...]
Assignments = dict[int, tuple[str, str]]
Result = TypeVar("Result")


@dataclass(frozen=True)
class ClassificationTask(Generic[Result]):
    """The task defines the meaning of an answer; the router owns provider order."""

    name: str
    choices: Sequence[str]
    unknown: str
    confidence_threshold: float
    key: Callable[[str], str]
    decision_text: Callable[[Item], str]
    questions: Callable[[int], Mapping[str, Any]]
    parse_decisions: Callable[[Any, int, float], Assignments]
    messages: Callable[[Sequence[Item]], Sequence[dict[str, str]]]
    parse_chat: Callable[[str, int], Assignments]
    make_result: Callable[[str, str], Result]
    category: Callable[[Result], str]
    load_cache: Callable[[str, str], dict[str, Result]]
    store_cache: Callable[[str, dict[str, Result], str], None]
    cache_name: str
    paid_cache_name: str
    display_name: Callable[[str], str] = str


def compare_plots(nfo: str, txt: str, cfg=None) -> tuple[float, str]:
    """Use the plot preflight selection and reuse exact comparisons, including in-flight work."""
    from . import llm
    llm.ensure_llm_preflight(llm.DEEPMODEL)
    return llm.smart_compare_cached(nfo, txt, cfg)


def _decision_endpoints() -> tuple[list[Any], list[str]]:
    """Keep every usable typed endpoint, even if its sibling is invalid."""
    try:
        endpoints, errors = _configured(os.environ)
    except Exception as exc:
        # Never log unexpected exception text: it can include a URL or key.
        return [], [type(exc).__name__]
    return [ep for ep in endpoints or () if ep.api in DECISION_PROTOCOLS], errors


def fixed_chat(catalog: llm_client.Catalog) -> llm_client.RemoteRoute | None:
    return next((route for route in catalog.tasks.get("chat", ())
                 if not route.typed and route.model != "auto"), None)


def _decision_cache_identity(endpoint: Any) -> str:
    return f"{endpoint.api}:{endpoint.model}"


def _decision_request(
    endpoint: Any,
    chunk: Sequence[tuple[str, ...]],
    task: ClassificationTask[Result],
    log: Callable[[str], None],
    *,
    can_fail_over: bool,
    remote: bool,
) -> Assignments:
    if not remote and can_fail_over and not endpoint.available():
        raise RuntimeError("HTTP 429 cooldown active for all keys")
    input_text = "\n".join(
        f"{index}. {task.decision_text(item)}"
        for index, item in enumerate(chunk, start=1)
    )
    questions = task.questions(len(chunk))
    answers = endpoint.decisions_batch(
        input_text,
        questions,
        wait=not remote,
        # When another model can answer, try each project but don't wait out
        # a provider cooldown. Local RPM/TPM pacing still applies.
        attempts=1 if remote or can_fail_over else DECISION_ATTEMPTS,
        log=log,
    )
    return task.parse_decisions(answers, len(chunk), task.confidence_threshold)


@dataclass
class _Response:
    assignments: Assignments
    logs: list[str]
    elapsed: float
    error: Exception | None = None
    quota: bool = False


def _width(route, remote: bool) -> int:
    projects = route.parallelism if remote else getattr(getattr(route, "budget", None), "parallelism", 1)
    return min(projects, 8)


def _batches(items: Iterable[Item], size: int) -> Iterator[list[Item]]:
    source = iter(items)
    while chunk := list(islice(source, size)):
        yield chunk


def _ordered(chunks, request, width: int, overlap: bool = False):
    """Run bounded windows. Only the consuming thread commits responses.

    A downstream independent stage may start its first batch before pulling
    the next upstream batch, even when both stages have just one project.
    """
    if width == 1 and not overlap:
        for chunk in chunks:
            yield chunk, request(chunk)
        return
    with ThreadPoolExecutor(max_workers=width) as pool:
        if not overlap:
            # Finish the whole window before advancing another stage which
            # might consume the same quota, including while pulling input.
            source = iter(chunks)
            while window := list(islice(source, width)):
                responses = list(pool.map(request, window))
                yield from zip(window, responses)
            return
        pending = []
        for chunk in chunks:
            if len(pending) == width:
                batch, future = pending.pop(0)
                yield batch, future.result()
            pending.append((chunk, pool.submit(request, chunk)))
        for batch, future in pending:
            yield batch, future.result()


def _classify_decisions(items, task, log, endpoints, verdicts, size, independent,
                        has_chat, remote, stale, stats):
    identities = [_decision_cache_identity(ep) for ep in endpoints]
    caches = {key: task.load_cache(key, task.cache_name) for key in dict.fromkeys(identities)}
    pending = []
    for item in items:
        key = task.key(item[0])
        for cache in caches.values():
            if key in cache and task.category(cache[key]) in task.choices:
                verdicts[key] = cache[key]
                break
        else:
            pending.append(item)
    prefix = f"LLM {task.name}"
    hits = len(items) - len(pending)
    if hits:
        log(f"{prefix} CACHE: {hits} verdict(s) reused ({', '.join(identities)})")
    if not pending:
        log(f"{prefix} ROUTE: all items resolved by decision cache; no model request")
        return

    size = min(size, max(1, DECISION_MAX_QUESTIONS // len(task.choices)))
    count = math.ceil(len(pending) / size)
    log(f"{prefix} ROUTE: model={endpoints[0].model} items={len(pending)} "
        f"reason=first configured decision model, cache miss; threshold={task.confidence_threshold:g}")
    log(f"{prefix} REQUEST: items={len(pending)} chunks={count} chunk_size={size} "
        f"model={', '.join(ep.model for ep in endpoints)} parallel={independent}")
    failed = unknown = rejected = fallbacks = 0

    def stage(index, source):
        nonlocal failed, unknown, rejected, fallbacks
        endpoint = endpoints[index]
        cache_id = identities[index]
        cache = caches[cache_id]

        def request(chunk):
            messages = []
            start = time.perf_counter()
            try:
                assignments = _decision_request(
                    endpoint, chunk, task, messages.append,
                    can_fail_over=index + 1 < len(endpoints) or has_chat, remote=remote,
                )
                return _Response(assignments, messages, time.perf_counter() - start)
            except Exception as exc:
                return _Response({}, messages, time.perf_counter() - start, exc)

        width = min(count, _width(endpoint, remote))
        results = _ordered(_batches(source, size), request, width, independent and index > 0)
        for number, (chunk, response) in enumerate(results, 1):
            label = f"chunk={number}/{count}"
            if index:
                fallbacks += 1
                label = f"fallback_chunk={fallbacks}"
                log(f"{prefix} ROUTE: {label} model={endpoint.model} items={len(chunk)} "
                    f"reason=unresolved by {endpoints[index - 1].model} (see UNKNOWN, REJECTED or ERROR)")
            for message in response.logs:
                log(f"{prefix} BUDGET: {label} model={endpoint.model} {message}")
            if response.error is not None:
                failed += 1
                error = response.error
                log(f"{prefix} DECISION ERROR: {label} model={endpoint.model} {type(error).__name__}")
                if isinstance(error, llm_client.ServiceError) and error.status_code == 404:
                    stale.setdefault(index, []).extend(chunk)
                elif isinstance(error, llm_client.ServiceError) and error.status_code == 422:
                    stats["failed_chunks"] += 1
                    stats["aborted"] = 1
                    return
                else:
                    yield from chunk
                continue
            unresolved = []
            low = invalid = 0
            for i, item in enumerate(chunk, 1):
                category, reason = response.assignments.get(i, (task.unknown, "missing answer"))
                stem = task.display_name(item[0])
                if category == task.unknown:
                    low += 1
                    unresolved.append(item)
                    log(f"{prefix} UNKNOWN: {stem} — {reason} ({endpoint.model})")
                elif category not in task.choices:
                    invalid += 1
                    unresolved.append(item)
                    log(f"{prefix} REJECTED: {stem} -> {category!r} is not an offered category")
                else:
                    key = task.key(item[0])
                    verdicts[key] = cache[key] = task.make_result(category, reason)
                    log(f"{prefix}: {stem} -> {category + (' — ' + reason if reason else '')} ({endpoint.model})")
            if len(unresolved) < len(chunk):
                task.store_cache(cache_id, cache, task.cache_name)
            unknown += low
            rejected += invalid
            log(f"{prefix} RESPONSE: {label} {response.elapsed:.2f}s answers={len(response.assignments)} "
                f"unknown={low} rejected={invalid} model={endpoint.model}")
            yield from unresolved

    source = pending
    for index in range(len(endpoints)):
        source = stage(index, source)
    yield from source
    log(f"{prefix} SUMMARY: chunks={count} fallback_chunks={fallbacks} failed_chunks={failed} "
        f"verdicts={len(verdicts)} unknown={unknown} rejected={rejected}")


def _classify_chat(items, task, log, route, verdicts, size, remote, stale, stats,
                   paid=None, refresh=None, reason=""):
    prefix = f"LLM {task.name}"
    cache = task.load_cache(route.model, task.cache_name)

    def misses():
        hits = 0
        for number, item in enumerate(items):
            if not number and reason:
                log(f"{prefix} ROUTE: chat model={route.model} reason={reason}; checking cache first")
            key = task.key(item[0])
            if key in cache and task.category(cache[key]) in task.choices:
                verdicts[key] = cache[key]
                hits += 1
            else:
                yield item
        if hits:
            log(f"{prefix} CACHE: {hits} verdict(s) reused ({route.model})")

    width = _width(route, remote)
    pooled = remote or bool(route.projects)
    interval = 0 if pooled or width > 1 else chat._request_interval(route)
    last_request = 0.0
    exhausted = False

    def request(chunk):
        nonlocal last_request
        started = time.perf_counter()
        messages = []
        if exhausted and not remote:
            return _Response({}, messages, 0, quota=True)
        for attempt in (1, 2):
            try:
                if remote:
                    result = route.complete(task.messages(chunk))
                    text = result["choices"][0]["message"]["content"]
                    if not isinstance(text, str):
                        raise ValueError("Invalid chat content")
                else:
                    if interval:
                        last_request = chat._pace(interval, last_request)
                    text = chat._ask(route, task.messages(chunk))
                    if len(text) > route.result_chars:
                        messages.append(f"{prefix} LONG ANSWER: {len(text)} chars > "
                                        f"{route.result_chars} (parsed in full)")
                return _Response(task.parse_chat(text, len(chunk)), messages, time.perf_counter() - started)
            except Exception as exc:
                quota = isinstance(exc, llm_client.ServiceError) and exc.status_code == 429
                if isinstance(exc, RequestError):
                    quota = exc.status == 429 and (pooled or exc.detail == "quota")
                    if not pooled and not quota and exc.status in chat.TRANSIENT_STATUS and attempt == 1:
                        messages.append(f"{prefix} RETRY: model={route.model} HTTP {exc.status} "
                                        "— transient error, retrying same model")
                        time.sleep(max(chat.RETRY_DELAY_SECONDS, interval))
                        continue
                return _Response({}, messages, time.perf_counter() - started, exc, quota)

    quota_items = []
    failed = count = unknown = rejected = 0
    batches = _batches(misses(), size)
    # A materialized input has a known number of misses; streamed Decisions
    # fallback must dispatch full batches without waiting for later Decisions.
    if isinstance(items, Sequence):
        batches = list(batches)
        if not batches:
            log(f"{prefix} ROUTE: model={route.model} all items resolved by chat cache; no chat request")
            return
        width = min(width, len(batches))
    for chunk, response in _ordered(batches, request, width):
        count += 1
        label = f"chunk={count}/{len(batches)}" if isinstance(batches, list) else f"chunk={count}"
        if count == 1:
            log(f"{prefix} REQUEST: chunk_size={size} model={route.model} api={route.api} choices={task.choices}")
        for message in response.logs:
            log(message)
        if response.quota:
            if not exhausted:
                log(f"{prefix} ABORT: quota exhausted at {label} model={route.model}")
            exhausted = True
            failed += 1
            quota_items.extend(chunk)
            continue
        if response.error is not None:
            error = response.error
            if isinstance(error, llm_client.ServiceError) and error.status_code == 404:
                stale.extend(chunk)
                continue
            failed += 1
            log(f"{prefix} ERROR: {label} model={route.model} {type(error).__name__} "
                f"— {len(chunk)} unresolved recording(s)")
            if isinstance(error, llm_client.ServiceError) and error.status_code == 422:
                stats["aborted"] = 1
                break
            continue
        low = invalid = 0
        for index, (category, reason) in sorted(response.assignments.items()):
            identifier = chunk[index - 1][0]
            stem = task.display_name(identifier)
            key = task.key(identifier)
            if category == task.unknown:
                low += 1
                verdicts[key] = task.make_result(task.unknown, reason)
                log(f"{prefix} UNKNOWN: {stem}" + (f" — {reason}" if reason else "") + " (stays in the queue)")
            elif category not in task.choices:
                invalid += 1
                log(f"{prefix} REJECTED: {stem} -> {category!r} is not an offered category")
            else:
                verdicts[key] = cache[key] = task.make_result(category, reason)
                log(f"{prefix}: {stem} -> {category + (' — ' + reason if reason else '')} ({route.model})")
        unknown += low
        rejected += invalid
        task.store_cache(route.model, cache, task.cache_name)
        log(f"{prefix} RESPONSE: {label} {response.elapsed:.2f}s answers={len(response.assignments)} "
            f"unknown={low} rejected={invalid} model={route.model}")
    log(f"{prefix} SUMMARY: chunks={count} failed_chunks={failed} verdicts={len(verdicts)} "
        f"unknown={unknown} rejected={rejected}")
    stats["failed_chunks"] += failed
    if exhausted and not stats["aborted"]:
        stats["aborted"] = 1
        if paid is not None:
            log(f"{prefix} FALLBACK: {route.model} -> {paid.model} after quota stop — "
                f"{len(quota_items)} remaining item(s), cache {task.paid_cache_name}")
            paid_stats = {"failed_chunks": 0, "aborted": 0}
            paid_task = replace(task, cache_name=task.paid_cache_name)
            paid_stale = []
            _classify_chat(quota_items, paid_task, log, paid, verdicts,
                           size if remote else paid.chunk_size, remote, paid_stale, paid_stats)
            if paid_stale:
                fresh = refresh() if refresh else None
                if fresh and fresh.paid and fresh.paid.id != paid.id:
                    paid = fresh.paid
                    retry = []
                    _classify_chat(paid_stale, paid_task, log, paid, verdicts, size, remote, retry, paid_stats)
                    paid_stale = retry
                if paid_stale:
                    paid_stats["failed_chunks"] += math.ceil(len(paid_stale) / size)
                    paid_stats["aborted"] = 1
            stats.update(fallback_failed_chunks=paid_stats["failed_chunks"], fallback_aborted=paid_stats["aborted"])
            if all(task.key(item[0]) in verdicts for item in quota_items):
                stats["failed_chunks"] -= math.ceil(len(quota_items) / size)
                stats["aborted"] = 0
                log(f"{prefix} FALLBACK COMPLETE: {len(quota_items)} verdict(s) recovered by {paid.model}")


def classify(
    items: Sequence[Item],
    task: ClassificationTask[Result],
    log: Callable[[str], None],
    *,
    settings: Settings | None = None,
    stats: dict[str, int] | None = None,
    fallback: Settings | None = None,
    use_paid_fallback: bool = True,
    remote_catalog: llm_client.Catalog | None = None,
) -> dict[str, Result]:
    """Route each distinct recording once per stage, preserving input order."""
    if not items or not task.choices:
        return {}
    stats = stats if stats is not None else {}
    stats.update(failed_chunks=0, aborted=0)
    unique = {}
    for item in items:
        unique.setdefault(task.key(item[0]), item)
    verdicts = {}

    @cache
    def refresh():
        try:
            return llm_client.discover()
        except (RuntimeError, ValueError):
            return None

    _route(list(unique.values()), task, log, settings, fallback, use_paid_fallback,
           remote_catalog, stats, verdicts, refresh=refresh if remote_catalog else None)
    return {key: verdicts[key] for key in unique if key in verdicts}


def _route(items, task, log, settings, fallback, use_paid, catalog, stats, verdicts, *, refresh):
    prefix = f"LLM {task.name}"
    remote = catalog is not None
    errors = []
    skip = ""
    if remote:
        endpoints = [route for route in catalog.tasks.get("decision", ()) if route.typed]
        settings = fixed_chat(catalog)
        fallback = catalog.paid
        independent = catalog.independent_quotas
        size = 20
        if not endpoints and not settings:
            stats["failed_chunks"] += 1
            stats["aborted"] = 1
            log(f"{prefix} ERROR: no classification model configured")
            return
    else:
        endpoints, errors = _decision_endpoints()
        for error in errors:
            log(f"{prefix} DECISION CONFIG ERROR: {error}")
        settings = settings or Settings.from_env()
        size = max(1, settings.chunk_size)
        if not settings.enabled():
            settings = None
        elif use_paid and fallback is None:
            fallback = Settings.for_paid()
            skip = chat._paid_skip_reason(settings, fallback)
            if skip:
                fallback = None
        independent = os.getenv("LLM_DECISION_INDEPENDENT_QUOTAS", "").strip().lower() in {
            "1", "true", "yes", "on",
        }
    if not use_paid or not settings:
        fallback = None
    chain = [f"decision {getattr(ep, 'role', i)}: {ep.model} ({ep.api})"
             for i, ep in enumerate(endpoints, 1)]
    chain.append(f"chat: {settings.model} ({settings.api})" if settings else "chat: disabled")
    chain.append(f"paid: {fallback.model} ({fallback.api})" if fallback else
                 "paid: disabled" + (f" ({skip})" if skip else ""))
    log(f"{prefix} PREFLIGHT: configured order (no network probe): " + " -> ".join(chain))

    stale = {}
    remaining = items
    if endpoints:
        remaining = _classify_decisions(items, task, log, endpoints, verdicts, size,
                                        independent, settings is not None, remote, stale, stats)
    chat_stale = []
    if settings:
        reason = ("unresolved after all usable decision models" if endpoints else
                  "decision configuration error" if errors else "no typed decision endpoint configured")
        _classify_chat(remaining, task, log, settings, verdicts, size, remote, chat_stale,
                       stats, fallback, refresh, reason)
    else:
        unresolved = sum(1 for _ in remaining)
        if unresolved:
            log(f"{prefix} ROUTE: chat disabled, items={unresolved} unresolved")

    if stats["aborted"] or (not stale and not chat_stale):
        return
    fresh = refresh() if refresh else None
    if fresh is None:
        stats["failed_chunks"] += 1
        stats["aborted"] = 1
        log(f"{prefix} ERROR: stale classification route")
        return
    # Only explicit 404s can be retried. Never replay a previous attempt
    # (including a timeout) or send chat misses back through Decisions.
    if chat_stale:
        stale[len(endpoints)] = chat_stale
    for index, batch in stale.items():
        tried = {ep.id for ep in endpoints[:index + 1]}
        routes = dict(fresh.tasks)
        if index == len(endpoints):
            routes["decision"] = ()
            replacement = fixed_chat(fresh)
            if replacement and replacement.id == settings.id:
                routes["chat"] = ()
        else:
            routes["decision"] = tuple(ep for ep in routes.get("decision", ()) if ep.id not in tried)
        _route(batch, task, log, None, None, use_paid, replace(fresh, tasks=routes),
               stats, verdicts, refresh=None)


def _configured(env: Mapping[str, str]):
    errors: list[str] = []
    endpoints = load_configured_endpoints(env, on_error=lambda role, message: errors.append(f"{role} skipped: {message}"))
    return endpoints or [], errors


def _local_models(env: Mapping[str, str]):
    primary = env.get("OLLAMA_MODEL", "").strip()
    for suffix, role in (("", "ollama"), ("_FALLBACK", "ollama_fallback")):
        url = env.get("OLLAMA_BASE_URL" + suffix, "").strip()
        model = env.get("OLLAMA_MODEL" + suffix, "").strip() or primary
        if url and model:
            yield role, url, model


def plot_models(env: Mapping[str, str]) -> dict[str, Any]:
    """Display metadata only: no probes, credentials or endpoint addresses."""
    endpoints, errors = _configured(env)
    models = [{"name": ep.model, "ollama": ep.api == "ollama"} for ep in endpoints]
    models.extend({"name": model, "ollama": True} for _, _, model in _local_models(env))
    return {"models": models, "error": "; ".join(errors) or None}


def budget_status(env: Mapping[str, str], path: str | Path) -> dict[str, Any]:
    """Describe configured, eligible routes from the local ledger, never the provider."""
    endpoints, errors = _configured(env)
    rows = []

    def append(role: str, api: str, model: str, pool: BudgetPool) -> None:
        for counters in pool.snapshot(path=path):
            rows.append({"role": role, "api": api, "model": model, **counters})

    for ep in endpoints:
        append(ep.role, ep.api, ep.model, ep.budget)
    for role, url, model in _local_models(env):
        append(role, "ollama", model, BudgetPool(url, model, ("ollama",)))
    settings = Settings.from_env(env)
    if settings.enabled():
        append("chat", settings.api, settings.model, settings.budget)
        paid = chat.fallback_settings(settings, env)
        if paid:
            append("paid", paid.api, paid.model, paid.budget)
    return {"budgets": rows, "errors": errors}
