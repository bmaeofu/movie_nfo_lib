"""Data-only classification contract shared by service and standalone callers."""

from __future__ import annotations

import json
import math
from typing import Any, Sequence

from . import llm_router as router

UNKNOWN = "unknown"

_REASON_KEYS = ("grund", "reason", "begruendung", "begründung", "rationale")


def _reason_of(item: dict[str, Any]) -> str:
    """First non-empty reason field of one assignment (the prompt asks 'grund')."""
    for key in _REASON_KEYS:
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return " ".join(value.split())[:200]
    return ""


def _parse_assignments(text: str, count: int) -> dict[int, tuple[str, str]]:
    """Lenient JSON parsing: documented shape, plain index map, optional reason."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in the answer")
    data = json.loads(cleaned[start:end + 1])
    if not isinstance(data, dict):
        raise ValueError("answer is not a JSON object")

    result: dict[int, tuple[str, str]] = {}
    assignments = data.get("assignments")
    if isinstance(assignments, list):
        for item in assignments:
            if not isinstance(item, dict):
                continue
            index, genre = item.get("index"), item.get("genre")
            if isinstance(index, int) and isinstance(genre, str):
                result[index] = (genre.strip().lower(), _reason_of(item))
    if not result:
        # Fallback shape: {"1": "dok", "2": "unknown"}
        for key, value in data.items():
            if isinstance(key, str) and key.isdigit() and isinstance(value, str):
                result[int(key)] = (value.strip().lower(), "")
    return {index: pair for index, pair in result.items() if 1 <= index <= count}



def _decision_genre_code(genre: str, offered: Sequence[str]) -> str:
    """Three-letter code; fall back to the full key only on collisions."""
    short = genre[:3]
    if sum(1 for other in offered if other[:3] == short) == 1:
        return short
    return genre


def _decision_question_key(
    index: int,
    genre: str,
    count: int,
    offered: Sequence[str],
) -> str:
    """Readable Decision ID; the entry prefix is needed only for multi-item chunks."""
    code = _decision_genre_code(genre, offered)
    return code if count == 1 else f"{index}_{code}"



def questions_for(specs: dict, count: int) -> dict:
    """Renumber the caller's question templates for each unresolved subset."""
    labels = list(specs)
    questions = {}
    for number in range(1, count + 1):
        for label, spec in specs.items():
            key = _decision_question_key(number, label, count, labels)
            question = {"type": "noul", "instructions": spec["instructions"].replace("{index}", str(number))}
            if "criteria" in spec:
                question["criteria"] = {k: v.replace("{index}", str(number)) for k, v in spec["criteria"].items()}
            questions[key] = question
    return questions


def _decision_probability(answer: Any) -> float | None:
    if not isinstance(answer, dict) or answer.get("type") != "noul":
        return None
    value = answer.get("noul")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    probability = float(value)
    if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
        return None
    return probability


def _decision_assignments(
    answers: Any,
    count: int,
    offered: Sequence[str],
    threshold: float,
) -> dict[int, tuple[str, str]]:
    if not isinstance(answers, dict):
        raise ValueError("Decisions response is not an object")
    assignments: dict[int, tuple[str, str]] = {}
    for index in range(1, count + 1):
        scored: list[tuple[float, int, str]] = []
        for genre_index, genre in enumerate(offered):
            key = _decision_question_key(index, genre, count, offered)
            probability = _decision_probability(answers.get(key))
            if probability is not None:
                scored.append((probability, -genre_index, genre))
        if not scored:
            raise ValueError(f"missing valid genre answer for entry {index}")
        best_probability, _negative_index, genre = max(scored)
        if best_probability < threshold:
            assignments[index] = (
                UNKNOWN,
                f"Decision max p={best_probability:.2f}",
            )
        else:
            assignments[index] = (genre, f"Decision p={best_probability:.2f}")
    return assignments



def _messages(system: str, menu: str, records: list[dict]) -> list[dict[str, str]]:
    payload = [dict(record, index=i) for i, record in enumerate(records, 1)]
    text = menu + "\n\nAufnahmen:\n" + json.dumps(payload, ensure_ascii=False, indent=1)
    return [{"role": "system", "content": system},
            {"role": "user", "content": text + "\n\nAntworte mit dem JSON-Objekt aus der Anweisung."}]


def _validate(payload: dict) -> None:
    if set(payload) != {"task", "threshold", "questions", "system", "menu", "items"}:
        raise ValueError("Invalid classification fields")
    if not isinstance(payload["system"], str) or not isinstance(payload["menu"], str):
        raise ValueError("Invalid classification instructions")
    if type(payload["threshold"]) not in (int, float) or not 0 <= payload["threshold"] <= 1:
        raise ValueError("Invalid threshold")
    specs = payload["questions"]
    if not isinstance(specs, dict) or not 1 <= len(specs) <= router.DECISION_MAX_QUESTIONS:
        raise ValueError("Invalid question count")
    for label, q in specs.items():
        if (not isinstance(label, str) or not label or not isinstance(q, dict)
                or set(q) - {"type", "instructions", "criteria"} or q.get("type") != "noul"
                or not isinstance(q.get("instructions"), str)):
            raise ValueError("Invalid question")
        criteria = q.get("criteria", {})
        if (not isinstance(criteria, dict) or set(criteria) - {"true_description", "false_description"}
                or not all(isinstance(value, str) for value in criteria.values())):
            raise ValueError("Invalid criteria")
    items = payload["items"]
    if not isinstance(items, list) or not 1 <= len(items) <= 100:
        raise ValueError("Expected 1 to 100 items")
    for item in items:
        if (not isinstance(item, dict) or set(item) - {"name", "text", "chat", "cached"}
                or not isinstance(item.get("name"), str) or not isinstance(item.get("text"), str)
                or not isinstance(item.get("chat"), dict)
                or not all(isinstance(v, str) for v in item["chat"].values())):
            raise ValueError("Invalid item")
        cached = item.get("cached", {})
        if not isinstance(cached, dict) or not all(
            isinstance(v, list) and len(v) == 2 and all(isinstance(s, str) for s in v)
            for v in cached.values()
        ):
            raise ValueError("Invalid cached answer")


def classify_payload(payload: dict) -> dict:
    """Run one bounded group. The caller owns persistence and recording paths."""
    _validate(payload)
    items = payload["items"]
    labels = list(payload["questions"])
    logs, stats = [], {}
    origins = {}

    def load(model, cache):
        results = {}
        for i, item in enumerate(items):
            hit = item.get("cached", {}).get(model)
            if hit and hit[0] in labels:
                results[str(i)] = tuple(hit)
                origins[str(i)] = (model, cache)
        return results

    def store(model, results, cache):
        for key in results:
            origins[key] = (model, cache)

    task = router.ClassificationTask(
        name="GENRE", choices=labels, unknown=UNKNOWN, confidence_threshold=payload["threshold"],
        key=lambda index: index, decision_text=lambda item: items[int(item[0])]["text"],
        questions=lambda n: questions_for(payload["questions"], n),
        parse_decisions=lambda answers, n, threshold: _decision_assignments(answers, n, labels, threshold),
        messages=lambda batch: _messages(payload["system"], payload["menu"],
                                         [items[int(item[0])]["chat"] for item in batch]),
        parse_chat=_parse_assignments, make_result=lambda label, reason: (label, reason),
        category=lambda result: result[0], load_cache=load, store_cache=store,
        cache_name="main", paid_cache_name="paid",
        display_name=lambda index: items[int(index)]["name"],
    )
    results = router.classify([(str(i),) for i in range(len(items))], task, logs.append, stats=stats)
    rows = []
    for key, (category, reason) in results.items():
        model, cache = origins.get(key, (None, None))
        rows.append(dict(index=int(key), category=category, reason=reason, model=model, paid=cache == "paid"))
    return {"results": rows, "stats": stats, "logs": logs}


def classify_remote(
    items: Sequence[tuple[str, ...]], *, task: router.ClassificationTask,
    questions: dict, system: str, menu: str, record, log, stats: dict[str, int] | None,
) -> dict:
    """Filter persistent cache hits on the client; send data, never local file names as paths."""
    from . import llm_client

    stats = stats if stats is not None else {}
    stats.update(failed_chunks=0, aborted=0)
    results = {}
    try:
        info = llm_client.request("models")["classification"]
        models = info["decisions"]
        primary, paid = info["chat"], info["paid"]
        size = min(100, max(1, int(info["chunk_size"])) * 4)
        if not isinstance(models, list) or not all(isinstance(m, str) for m in models):
            raise ValueError("Invalid model list")
        if not models and not primary:
            raise RuntimeError("No classification model configured")
    except (RuntimeError, ValueError, KeyError, TypeError):
        stats.update(failed_chunks=1, aborted=1)
        log("LLM GENRE ERROR: service unavailable or no genre model configured")
        return results
    caches = {(model, False): task.load_cache(model, task.cache_name) for model in models}
    for model, is_paid in ((primary, False), (paid, True)):
        if model:
            caches[model, is_paid] = task.load_cache(model, task.paid_cache_name if is_paid else task.cache_name)
    log("LLM GENRE PREFLIGHT: service order: " + " -> ".join([*models, *filter(None, [primary, paid])]))
    pending = {}
    for item in items:
        key = task.key(item[0])
        for model in models or [primary]:
            cached = caches[model, False].get(key)
            if cached is not None and task.category(cached) in task.choices:
                results[key] = cached
                break
        else:
            pending.setdefault(key, item)
    if results:
        log(f"LLM GENRE CACHE: {len(results)} verdict(s) reused without service inference")
    keys = list(pending)
    for start in range(0, len(keys), size):
        batch = keys[start:start + size]
        records = []
        for key in batch:
            item = pending[key]
            entry = record(item)
            cached = {}
            for model, is_paid in ((primary, False), (paid, True)):
                if model:
                    hit = caches[model, is_paid].get(key)
                    if hit is not None and task.category(hit) in task.choices:
                        cached[model] = [task.category(hit), hit.reason]
            records.append({"name": item[0], "text": task.decision_text(item), "chat": entry, "cached": cached})
        try:
            response = llm_client.request("classify", {
                "task": "genre", "threshold": task.confidence_threshold, "system": system,
                "menu": menu, "questions": questions, "items": records,
            })
            for line in response["logs"]:
                log(line)
            dirty = set()
            for row in response["results"]:
                index = row["index"]
                if type(index) is not int or not 0 <= index < len(batch):
                    raise ValueError("Invalid result index")
                key = batch[index]
                category, reason = row["category"], row["reason"]
                if category not in task.choices and category != task.unknown:
                    raise ValueError("Unexpected category")
                verdict = task.make_result(category, reason)
                results[key] = verdict
                source = (row["model"], row["paid"])
                if source in caches and category != task.unknown and caches[source].get(key) != verdict:
                    caches[source][key] = verdict
                    dirty.add(source)
            for model, is_paid in dirty:
                task.store_cache(model, caches[model, is_paid], task.paid_cache_name if is_paid else task.cache_name)
            for name in ("failed_chunks", "aborted", "fallback_failed_chunks", "fallback_aborted"):
                count = response["stats"].get(name, 0)
                stats[name] = max(stats.get(name, 0), count) if name.endswith("aborted") else stats.get(name, 0) + count
            if stats["aborted"]:
                break
        except (RuntimeError, ValueError, KeyError, TypeError):
            log("LLM GENRE ERROR: classification service request failed; remaining items stay unresolved")
            stats["failed_chunks"] += 1
            stats["aborted"] = 1
            break
    return results
