"""Shared LLM routing. The calling task supplies labels, prompts and scoring."""

from __future__ import annotations

import math
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Generic, Mapping, Sequence, TypeVar

from . import llm_chat as chat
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


def _preflight(task, endpoints, settings: Settings, paid: Settings | None,
                     use_paid: bool, log: Callable[[str], None]) -> None:
    """Report configured routing without spending a request on cached items."""
    chain = [f"decision {getattr(ep, 'role', i)}: {ep.model} ({ep.api})"
             for i, ep in enumerate(endpoints, 1)]
    chain.append(f"chat: {settings.model} ({settings.api})" if settings.enabled() else "chat: disabled")
    if not use_paid or not settings.enabled():
        chain.append("paid: disabled")
    elif paid is not None:
        chain.append(f"paid: {paid.model} ({paid.api})")
    else:
        paid = Settings.for_paid()
        reason = chat._paid_skip_reason(settings, paid)
        chain.append(f"paid: disabled ({reason})" if reason else f"paid: {paid.model} ({paid.api})")
    log(f"LLM {task.name} PREFLIGHT: configured order (no network probe): " + " -> ".join(chain))


def _decision_cache_identity(endpoint: Any) -> str:
    return f"{endpoint.api}:{endpoint.model}"


def _decision_request(
    endpoint: Any,
    chunk: Sequence[tuple[str, ...]],
    task: ClassificationTask[Result],
    log: Callable[[str], None],
    *,
    can_fail_over: bool,
) -> dict[int, tuple[str, str]]:
    if can_fail_over and not endpoint.available():
        raise RuntimeError("HTTP 429 cooldown active for all keys")
    input_text = "\n".join(
        f"{index}. {task.decision_text(item)}"
        for index, item in enumerate(chunk, start=1)
    )
    questions = task.questions(len(chunk))
    answers = endpoint.decisions_batch(
        input_text,
        questions,
        wait=True,
        # When another model can answer, try each project but don't wait out
        # a provider cooldown. Local RPM/TPM pacing still applies.
        attempts=1 if can_fail_over else DECISION_ATTEMPTS,
        log=log,
    )
    return task.parse_decisions(answers, len(chunk), task.confidence_threshold)


def _classify_decisions(
    items: Sequence[tuple[str, ...]],
    task: ClassificationTask[Result],
    log: Callable[[str], None],
    endpoints: Sequence[Any],
    cache_name: str,
    settings: Settings,
    on_unresolved: Callable[[list[tuple[str, ...]]], None],
) -> dict[str, Result]:
    verdicts: dict[str, Result] = {}
    offered = task.choices
    cache_ids = [_decision_cache_identity(endpoint) for endpoint in endpoints]
    caches = {identity: task.load_cache(identity, cache_name) for identity in dict.fromkeys(cache_ids)}
    pending: list[tuple[str, ...]] = []
    for item in items:
        key = task.key(item[0])
        cached = None
        for cache in caches.values():
            candidate = cache.get(key)
            if candidate is not None and task.category(candidate) in offered:
                cached = candidate
                break
        if cached is not None:
            verdicts[key] = cached
        else:
            pending.append(tuple(item))
    if verdicts:
        log(f"LLM {task.name} CACHE: {len(verdicts)} verdict(s) reused "
            f"({', '.join(cache_ids)})")
    if not pending:
        log(f"LLM {task.name} ROUTE: all items resolved by decision cache; no model request")
        return verdicts

    log(f"LLM {task.name} ROUTE: model={endpoints[0].model} items={len(pending)} "
        f"reason=first configured decision model, cache miss; threshold={task.confidence_threshold:g}")
    max_chunk = max(1, DECISION_MAX_QUESTIONS // max(1, len(offered)))
    requested_chunk = int(getattr(settings, "chunk_size", 20) or 20)
    chunk_size = max(1, min(requested_chunk, max_chunk))
    primary_count = math.ceil(len(pending) / chunk_size)
    parallel = len(endpoints) > 1 and os.getenv("LLM_DECISION_INDEPENDENT_QUOTAS", "").strip().lower() in {
        "1", "true", "yes", "on",
    }
    models = ", ".join(endpoint.model for endpoint in endpoints)
    protocols = ",".join(dict.fromkeys(endpoint.api for endpoint in endpoints))
    log(f"LLM {task.name} REQUEST: items={len(pending)} chunks={primary_count} "
        f"chunk_size={chunk_size} model={models} api={protocols} parallel={parallel} choices={offered}")
    unknown = rejected = failed_chunks = 0
    # Only network/budget waits overlap. Serialize log output and cache writes:
    # both models share one cache file and each update reads then replaces it.
    lock = threading.Lock()

    def classify(endpoint_index: int, chunk: list[tuple[str, ...]], label: str) -> list[tuple[str, ...]]:
        nonlocal unknown, rejected, failed_chunks
        endpoint = endpoints[endpoint_index]
        cache_id = cache_ids[endpoint_index]

        def emit(message: str) -> None:
            with lock:
                log(f"LLM {task.name} BUDGET: {label} model={endpoint.model} {message}")

        started = time.perf_counter()
        try:
            assignments = _decision_request(
                endpoint, chunk, task, emit,
                can_fail_over=endpoint_index + 1 < len(endpoints) or settings.enabled(),
            )
        except Exception as exc:
            with lock:
                failed_chunks += 1
                log(f"LLM {task.name} DECISION ERROR: {label} model={endpoint.model} {exc}")
            return chunk
        elapsed = time.perf_counter() - started
        unresolved = []
        chunk_unknown = chunk_rejected = 0
        with lock:
            for index, (category, reason) in assignments.items():
                item = chunk[index - 1]
                stem = task.display_name(item[0])
                if category == task.unknown:
                    chunk_unknown += 1
                    unresolved.append(item)
                    log(f"LLM {task.name} UNKNOWN: {stem} — {reason} ({endpoint.model})")
                elif category not in offered:
                    chunk_rejected += 1
                    unresolved.append(item)
                    log(f"LLM {task.name} REJECTED: {stem} -> {category!r} is not an offered category")
                else:
                    key = task.key(item[0])
                    verdict = task.make_result(category, reason)
                    verdicts[key] = verdict
                    caches[cache_id][key] = verdict
                    log(f"LLM {task.name}: {stem} -> {category + (' — ' + reason if reason else '')} ({endpoint.model})")
            if len(unresolved) < len(chunk):
                task.store_cache(cache_id, caches[cache_id], cache_name)
            unknown += chunk_unknown
            rejected += chunk_rejected
            log(f"LLM {task.name} RESPONSE: {label} {elapsed:.2f}s answers={len(assignments)} "
                f"unknown={chunk_unknown} rejected={chunk_rejected} model={endpoint.model}")
        return unresolved

    fallback_count = 0
    backlog: list[tuple[str, ...]] = []
    with ThreadPoolExecutor(max_workers=1) if parallel else nullcontext() as worker:
        # At most one fallback in flight. Consume it on the scanning thread
        # before starting another, so chat and Decisions never race cache writes.
        previous = None
        for number, start in enumerate(range(0, len(pending), chunk_size), 1):
            chunk = pending[start:start + chunk_size]
            unresolved = classify(0, chunk, f"chunk={number}/{primary_count}")
            if len(endpoints) < 2:
                on_unresolved(unresolved)
                continue
            if previous is not None and previous.done():
                on_unresolved(previous.result())
                previous = None
            backlog.extend(unresolved)
            while len(backlog) >= chunk_size or (backlog and number == primary_count):
                batch, backlog = backlog[:chunk_size], backlog[chunk_size:]
                fallback_count += 1
                label = f"fallback_chunk={fallback_count}"
                with lock:
                    log(f"LLM {task.name} ROUTE: {label} model={endpoints[1].model} items={len(batch)} "
                        f"reason=unresolved by {endpoints[0].model} (see UNKNOWN, REJECTED or ERROR)")
                if worker is None:
                    on_unresolved(classify(1, batch, label))
                else:
                    if previous is not None:
                        on_unresolved(previous.result())
                    previous = worker.submit(classify, 1, batch, label)
        if previous is not None:
            on_unresolved(previous.result())
    log(f"LLM {task.name} SUMMARY: chunks={primary_count} fallback_chunks={fallback_count} "
        f"failed_chunks={failed_chunks} verdicts={len(verdicts)} unknown={unknown} rejected={rejected}")
    return verdicts


@dataclass
class _ChatSession:
    """One chat model's state across successive Decisions fallback batches."""

    cache: dict[str, Result]
    last_request: float = 0.0
    exhausted: bool = False


def _classify_chat(
    items: Sequence[Item],
    task: ClassificationTask[Result],
    log: Callable[[str], None],
    *,
    settings: Settings,
    cache_name: str,
    stats: dict[str, int],
    fallback: Settings | None,
    use_paid_fallback: bool,
    sessions: dict[str, _ChatSession],
) -> dict[str, Result]:
    offered = task.choices

    if cache_name not in sessions:
        sessions[cache_name] = _ChatSession(task.load_cache(settings.model, cache_name))
    session = sessions[cache_name]
    cache = session.cache
    verdicts: dict[str, Result] = {}
    pending: list[tuple[str, ...]] = []
    for item in items:
        key = task.key(item[0])
        cached = cache.get(key)
        if cached is not None and task.category(cached) in offered:
            verdicts[key] = cached
        else:
            pending.append(tuple(item))
    if verdicts:
        log(f"LLM {task.name} CACHE: {len(verdicts)} verdict(s) reused ({settings.model})")
    if not pending:
        log(f"LLM {task.name} ROUTE: model={settings.model} all items resolved by chat cache; no chat request")
        return verdicts

    chunks = [
        pending[i:i + settings.chunk_size]
        for i in range(0, len(pending), settings.chunk_size)
    ]
    interval = chat._request_interval(settings)
    action = "SKIP (quota exhausted)" if session.exhausted else "REQUEST"
    log(f"LLM {task.name} {action}: items={len(pending)} chunks={len(chunks)} "
        f"chunk_size={settings.chunk_size} rpm={settings.rpm} model={settings.model} "
        f"api={settings.api} choices={offered}")
    unknown = 0
    rejected = 0
    failed_chunks = 0
    for number, chunk in enumerate(chunks, start=1):
        started = time.perf_counter()
        assignments: dict[int, tuple[str, str]] = {}
        for attempt in (() if session.exhausted else (1, 2)):
            session.last_request = chat._pace(interval, session.last_request)
            try:
                answer = chat._ask(settings, task.messages(chunk))
                if len(answer) > settings.result_chars:
                    # Never cut the JSON in the middle: at chunk_size=40 a
                    # normal answer is ~5-6k characters and slicing at 4000
                    # cost the whole chunk (measured: char 3998, 40 items
                    # dropped). The threshold is informational now.
                    log(f"LLM {task.name} LONG ANSWER: {len(answer)} chars > "
                        f"{settings.result_chars} (parsed in full)")
                assignments = task.parse_chat(answer, len(chunk))
                break
            except RequestError as exc:
                if exc.status == 429 and any(
                    hint in exc.detail.lower() for hint in chat.QUOTA_HINTS
                ):
                    session.exhausted = True
                    metric = re.search(
                        r"quota exceeded for metric\s+([^,\n]+)", exc.detail, re.I
                    )
                    limit = re.search(r"limit[:=]\s*([0-9]+)", exc.detail, re.I)
                    log(f"LLM {task.name} QUOTA: metric={metric.group(1).strip() if metric else '?'} "
                        f"limit={limit.group(1) if limit else '?'} "
                        f"model={settings.model}")
                    break
                if exc.status in chat.TRANSIENT_STATUS and attempt == 1:
                    log(f"LLM {task.name} RETRY: chunk={number}/{len(chunks)} model={settings.model} "
                        f"{exc} — transient error, retrying same model")
                    # a rate limit needs at least one full interval, not just 2s
                    time.sleep(max(chat.RETRY_DELAY_SECONDS, interval))
                    continue
                assignments = {}
                failed_chunks += 1
                if stats is not None:
                    stats["failed_chunks"] += 1
                log(f"LLM {task.name} ERROR: chunk={number}/{len(chunks)} model={settings.model} "
                    f"{exc} — {len(chunk)} unresolved recording(s)")
                break
            except Exception as exc:  # noqa: BLE001 - the queue is the safe fallback
                assignments = {}
                failed_chunks += 1
                if stats is not None:
                    stats["failed_chunks"] += 1
                log(f"LLM {task.name} ERROR: chunk={number}/{len(chunks)} model={settings.model} "
                    f"{type(exc).__name__} — {len(chunk)} unresolved recording(s)")
                break
        elapsed = time.perf_counter() - started
        if session.exhausted:
            remaining = len(chunks) - number + 1
            if stats is not None:
                stats["aborted"] = 1
                stats["failed_chunks"] += remaining
            log(f"LLM {task.name} ABORT: quota exhausted at chunk={number}/{len(chunks)} — "
                f"{remaining} chunk(s) skipped, {len(verdicts)} verdict(s) cached, "
                "re-run later to continue")
            failed_chunks += remaining
            break

        chunk_unknown = 0
        chunk_rejected = 0
        for index, (category, reason) in assignments.items():
            identifier = chunk[index - 1][0]
            stem = task.display_name(identifier)
            key = task.key(identifier)
            if category == task.unknown:
                unknown += 1
                chunk_unknown += 1
                verdicts[key] = task.make_result(task.unknown, reason)  # never cached
                log(f"LLM {task.name} UNKNOWN: {stem}"
                    + (f" — {reason}" if reason else "")
                    + " (stays in the queue)")
                continue
            if category not in offered:
                rejected += 1
                chunk_rejected += 1
                log(f"LLM {task.name} REJECTED: {stem} -> {category!r} is not an offered category")
                continue
            verdicts[key] = task.make_result(category, reason)
            cache[key] = verdicts[key]
            log(f"LLM {task.name}: {stem} -> {category + (' — ' + reason if reason else '')} ({settings.model})")
        # Persist per chunk: a later failing chunk must not lose these verdicts.
        task.store_cache(settings.model, cache, cache_name)
        log(f"LLM {task.name} RESPONSE: chunk={number}/{len(chunks)} {elapsed:.2f}s "
            f"answers={len(assignments)} unknown={chunk_unknown} "
            f"rejected={chunk_rejected} model={settings.model}")

    log(f"LLM {task.name} SUMMARY: chunks={len(chunks)} failed_chunks={failed_chunks} "
        f"verdicts={len(verdicts)} unknown={unknown} rejected={rejected}")

    if use_paid_fallback and (failed_chunks or stats.get("aborted")):
        paid = fallback or chat.fallback_settings(settings)
        remaining = [
            item for item in items
            if task.key(item[0]) not in verdicts
        ]
        if paid is not None and remaining:
            log(f"LLM {task.name} FALLBACK: {settings.model} -> {paid.model} after chat failure or quota stop — "
                f"{len(remaining)} remaining item(s), cache "
                f"{task.paid_cache_name}")
            paid_stats: dict[str, int] = {}
            more = _classify_chat(
                remaining, task, log, settings=paid,
                cache_name=task.paid_cache_name, stats=paid_stats,
                fallback=None, use_paid_fallback=False, sessions=sessions,
            )
            verdicts.update(more)
            if stats is not None:
                stats["fallback_failed_chunks"] = paid_stats.get("failed_chunks", 0)
                stats["fallback_aborted"] = paid_stats.get("aborted", 0)
                if all(task.key(item[0]) in verdicts for item in remaining):
                    # The paid model finished the work; a caller must not treat
                    # this as a failed run.
                    stats["aborted"] = 0
                    stats["failed_chunks"] = 0
                    log(f"LLM {task.name} FALLBACK COMPLETE: {len(more)} verdict(s) "
                        f"recovered by {paid.model}")
    return verdicts


def classify(
    items: Sequence[Item],
    task: ClassificationTask[Result],
    log: Callable[[str], None],
    *,
    settings: Settings | None = None,
    stats: dict[str, int] | None = None,
    fallback: Settings | None = None,
    use_paid_fallback: bool = True,
) -> dict[str, Result]:
    """Route unresolved items through configured Decisions, chat, then paid chat."""
    if not items or not task.choices:
        return {}
    settings = settings or Settings.from_env()
    if stats is not None:
        stats["failed_chunks"] = 0
        stats["aborted"] = 0
    cache_name = task.cache_name

    endpoints, decision_errors = _decision_endpoints()
    for error in decision_errors:
        log(f"LLM {task.name} DECISION CONFIG ERROR: {error}")
    _preflight(task, endpoints, settings, fallback, use_paid_fallback, log)
    verdicts: dict[str, Result] = {}
    sessions: dict[str, _ChatSession] = {}

    def route_chat(remaining: Sequence[tuple[str, ...]]) -> None:
        if not remaining:
            return
        if endpoints:
            reason = "unresolved after all usable decision models"
        elif decision_errors:
            reason = "decision configuration error"
        else:
            reason = "no typed decision endpoint configured"
        if not settings.enabled():
            log(f"LLM {task.name} ROUTE: {reason}; chat disabled, items={len(remaining)} unresolved")
            return
        log(f"LLM {task.name} ROUTE: chat model={settings.model} items={len(remaining)} reason={reason}; "
            "checking cache first")
        batch_stats = {"failed_chunks": 0, "aborted": 0}
        verdicts.update(_classify_chat(
            remaining, task, log, settings=settings,
            cache_name=cache_name, stats=batch_stats, fallback=fallback,
            use_paid_fallback=use_paid_fallback, sessions=sessions,
        ))
        if stats is not None:
            for key, count in batch_stats.items():
                if key.endswith("aborted"):
                    stats[key] = max(stats.get(key, 0), count)
                else:
                    stats[key] = stats.get(key, 0) + count

    if not endpoints:
        route_chat(items)
        return verdicts

    # Keep small unresolved subsets pooled, but process full chat batches now,
    # without turning a temporary endpoint failure into a run-wide switch.
    pending_chat: list[tuple[str, ...]] = []
    chat_size = max(1, settings.chunk_size)

    def enqueue(batch: list[tuple[str, ...]]) -> None:
        pending_chat.extend(batch)
        if len(pending_chat) >= chat_size:
            route_chat(pending_chat[:chat_size])
            del pending_chat[:chat_size]

    decisions = _classify_decisions(
        items, task, log, endpoints, cache_name, settings, enqueue,
    )
    route_chat(pending_chat)
    verdicts.update(decisions)
    return verdicts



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
