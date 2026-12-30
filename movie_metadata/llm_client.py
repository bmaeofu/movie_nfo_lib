"""Synchronous discovery and requests to the shared LLM gateway.

Requests are sent once. Only a decision refused with HTTP 429 is sent again,
because the gateway reports an empty quota without a time to resume.
"""

from __future__ import annotations

import math
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping
from urllib.parse import urlsplit

import requests

QUOTA_POLL_SECONDS = 10.0
QUOTA_WAIT_SECONDS = 300.0
# Routes whose quota did not return in time. They get no further wait until a
# request succeeds, so a spent daily limit cannot delay every single file.
_spent_routes: set[str] = set()
_spent_lock = threading.Lock()


class ServiceError(RuntimeError):
    """HTTP failure with only caller-safe policy information."""

    def __init__(self, status_code: int, message: str, *, field: str | None = None,
                 limit: int | float | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.field = field
        self.limit = limit


def _number(value: Any) -> bool:
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _http_error(operation: str, response: requests.Response) -> ServiceError:
    status = response.status_code
    message = f"LLM service {operation}: HTTP {status}"
    if status == 422:
        try:
            data = response.json()
        except ValueError:
            data = None
        detail = data.get("detail", data) if isinstance(data, dict) else None
        if isinstance(detail, dict):
            field, limit = detail.get("field"), detail.get("limit")
            if field in ("temperature", "max_tokens") and _number(limit):
                return ServiceError(status, f"{message} ({field} limit: {limit})", field=field, limit=limit)
    return ServiceError(status, message)


def enabled() -> bool:
    return bool(os.environ.get("LLM_SERVICE_URL", "").strip())


def request(operation: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    metadata = operation in {"tasks", "models", "budgets"}
    if not metadata and operation not in {"decisions", "chat/completions"}:
        raise ValueError("Unknown LLM operation")
    if metadata and payload:
        raise ValueError("Metadata operations do not accept a payload")
    base = os.environ.get("LLM_SERVICE_URL", "").strip().rstrip("/")
    try:
        parsed = urlsplit(base)
        port = parsed.port
    except ValueError:
        raise RuntimeError("Invalid LLM_SERVICE_URL") from None
    if (parsed.scheme not in {"http", "https"} or not parsed.hostname or port == 0
            or parsed.username is not None or parsed.query or parsed.fragment):
        raise RuntimeError("Invalid LLM_SERVICE_URL")
    url = f"{base}/v1/{operation}"
    try:
        if metadata:
            response = requests.get(url, timeout=(5, 15), allow_redirects=False)
        else:
            # Even a timed-out POST may have consumed provider quota.
            response = requests.post(url, json=payload or {}, timeout=(5, 600), allow_redirects=False)
        if response.status_code != 200:
            raise _http_error(operation, response)
        data = response.json()
    except requests.RequestException as exc:
        raise RuntimeError(f"LLM service {operation}: {type(exc).__name__}") from None
    except ValueError:
        raise RuntimeError(f"LLM service {operation}: invalid JSON") from None
    if not isinstance(data, dict):
        raise RuntimeError(f"LLM service {operation}: invalid response")
    return data


@dataclass(frozen=True)
class RemoteRoute:
    id: str
    api: str
    model: str
    typed: bool = False
    timeout_seconds: float = 60
    parallelism: int = 1
    max_output_tokens: int | None = None
    allow_queries: bool = False
    max_tokens: int | None = None

    def decisions_response(self, input_text: str, questions: Mapping[str, Any]) -> dict[str, Any]:
        """Wait out an empty quota (429); any other failure is raised at once."""
        payload = {"id": self.id, "input_text": input_text, "questions": questions}
        deadline = None
        while True:
            try:
                result = request("decisions", payload)
                break
            except ServiceError as exc:
                if exc.status_code != 429:
                    raise
                now = time.monotonic()
                with _spent_lock:
                    if deadline is not None and now >= deadline:
                        _spent_routes.add(self.id)
                    if self.id in _spent_routes:
                        raise
                if deadline is None:
                    deadline = now + QUOTA_WAIT_SECONDS
                    print(f"LLM QUOTA: {self.model}: Kontingent leer, warte bis zu "
                          f"{QUOTA_WAIT_SECONDS:.0f} s", flush=True)
                time.sleep(QUOTA_POLL_SECONDS)
        with _spent_lock:
            _spent_routes.discard(self.id)
        if not isinstance(result.get("answers"), dict):
            raise RuntimeError("LLM service decisions: invalid answers")
        return result

    def decisions_batch(
        self, input_text: str, questions: Mapping[str, Any], *, wait: bool = False,
        attempts: int = 1, log: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """Match the local batch interface; `wait` and `attempts` apply only to direct providers."""
        return self.decisions_response(input_text, questions)["answers"]

    def complete(
        self, messages: list[dict[str, Any]], *, temperature: float | None = None,
        max_tokens: int | None = None, response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"model": self.id, "messages": messages}
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if response_format is not None:
            payload["response_format"] = response_format
        return request("chat/completions", payload)


@dataclass(frozen=True)
class Catalog:
    revision: int
    independent_quotas: bool
    tasks: dict[str, tuple[RemoteRoute, ...]]
    paid: RemoteRoute | None = None


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _route(data: Any, kind: str) -> RemoteRoute:
    if not isinstance(data, dict):
        raise RuntimeError("LLM service tasks: invalid route")
    api, typed = data.get("api"), data.get("typed")
    parallelism, timeout = data.get("parallelism"), data.get("timeout_seconds")
    cap, queries = data.get("max_output_tokens"), data.get("allow_queries")
    # Older catalogs advertised only a ceiling. An explicit null leaves
    # generation to the provider, even if the context window limits requests.
    start = data.get("max_tokens", cap)
    if (not _text(data.get("id")) or not _text(data.get("model"))
            or api not in ("decisions", "systemone", "openai", "ollama")
            or typed is not (api in ("decisions", "systemone")) or (kind == "chat" and typed)
            or type(parallelism) is not int or parallelism < 1
            or not _number(timeout) or timeout <= 0
            or (cap is not None and (type(cap) is not int or cap < 1))
            or (start is not None and (type(start) is not int or start < 1 or (cap is not None and start > cap)))
            or not isinstance(queries, bool)):
        raise RuntimeError("LLM service tasks: invalid route")
    return RemoteRoute(data["id"], api, data["model"], typed, timeout, parallelism, cap, queries, start)


def discover() -> Catalog:
    """Read an ordered snapshot for this job; callers decide when to refresh stale IDs."""
    data = request("tasks")
    revision, independent = data.get("revision"), data.get("independent_quotas")
    if (type(revision) is not int or revision < 0 or not isinstance(independent, bool)
            or not isinstance(data.get("tasks"), list)):
        raise RuntimeError("LLM service tasks: invalid catalog")
    tasks = {}
    for task in data["tasks"]:
        if (not isinstance(task, dict) or not _text(task.get("id")) or task["id"] in tasks
                or not _text(task.get("name")) or task.get("kind") not in ("decision", "chat")
                or not isinstance(task.get("steps"), list)):
            raise RuntimeError("LLM service tasks: invalid task")
        steps = tuple(_route(step, task["kind"]) for step in task["steps"])
        if len({step.id for step in steps}) != len(steps):
            raise RuntimeError("LLM service tasks: duplicate route")
        tasks[task["id"]] = steps
    paid = data.get("paid")
    return Catalog(revision, independent, tasks, _route(paid, "chat") if paid is not None else None)
