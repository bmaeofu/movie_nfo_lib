"""LLM client, model probes, comparison, and caching for movie_metadata.

Extracted from add_rating.py on add_rating_mod branch.
"""

import hashlib
import json
import os
import re
import sys
import threading
import time
from collections.abc import Iterator, Mapping
from concurrent.futures import Future
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from importlib.resources import files
from pathlib import PurePosixPath
from types import MappingProxyType, SimpleNamespace
from urllib.parse import urlsplit, urlunsplit
from typing import Any, Callable

import requests
from openai import OpenAI

from movie_metadata import llm_client, llm_provider, ollama_slots
from movie_metadata.llm_budget import BudgetPool
from movie_metadata.config import (
    DEBUG_LLM_SELECTION,
    DEEPMODEL,
    FASTMODEL,
    LLM_REASONING_EFFORT,
    OLLAMA_NUM_CTX,
    LLM_TIMEOUT,
    RunConfig,
    max_tokens_deep_expl,
    max_tokens_fast,
)
from movie_metadata.text_utils import (
    extract_description,
    has_min_words,
    original_title_from_brackets,
    parse_runtime,
    read_text,
    similarity,
    strip_quality_tags,
)
from movie_metadata.metadata import (
    COUNTRY_HINT_PATTERN,
    TXT_META_PATTERN,
    TYPE2_GENRE_COUNTRY_YEAR_PATTERN,
    _extract_description_from_log_lines,
    _is_type1_log,
    _slice_log_lines_for_metadata,
    canonical_country_keys,
    extract_log_meta_year_and_countries,
    extract_txt_meta_year_and_countries,
    split_country_list,
)
from movie_metadata.llm_provider import ConfiguredEndpoint, DECISION_PROTOCOLS, DECISION_QUESTION, load_configured_endpoints

# ---------------------------------------------------------------------------
# Client meta info for probes and selection
# ---------------------------------------------------------------------------
PREFERRED: str = "ollama_instance"
FALLBACK: str = "fallback_ollama_instance"
LOCAL_PREFERRED: str = "local_ollama_instance"
LOCAL_FALLBACK: str = "local_fallback_ollama_instance"


def _plot_clients(env: Mapping[str, str]) -> dict[str, dict[str, Any]]:
    """Bind the plot chain once at startup without contacting any provider."""
    clients: dict[str, dict[str, Any]] = {}
    errors: dict[str, str] = {}
    endpoints = load_configured_endpoints(env, on_error=errors.__setitem__)
    if endpoints is not None:
        by_role = {ep.role: ep for ep in endpoints}
        for role, key in (("primary", PREFERRED), ("fallback", FALLBACK)):
            endpoint = by_role.get(role)
            if endpoint is not None:
                clients[key] = dict(base_url=endpoint.base_url, model=endpoint.model,
                                    client=endpoint, endpoint=endpoint)
            else:
                clients[key] = dict(base_url="", model=None, client=None, disabled=True)
                if role in errors:
                    clients[key]["config_error"] = errors[role]

    primary, fallback = (PREFERRED, FALLBACK) if endpoints is None else (LOCAL_PREFERRED, LOCAL_FALLBACK)

    for suffix, key in (("", primary), ("_FALLBACK", fallback)):
        url = env.get("OLLAMA_BASE_URL" + suffix, "")
        model = env.get("OLLAMA_MODEL" + suffix, "")
        if endpoints is not None:
            url = url.strip()
            model = model.strip() or env.get("OLLAMA_MODEL", "").strip()
            if not url or not model:
                continue
        clients[key] = dict(base_url=url, model=model or None, api_key="ollama")
    return clients


CLIENTS = _plot_clients({} if llm_client.enabled() else os.environ)


def _candidate_client_keys() -> tuple[str, ...]:
    """Configured endpoint keys in preflight order.

    With only legacy Ollama variables this is the historical preferred/fallback
    pair. Both explicit endpoints precede the local Ollama chain.
    """
    ordered: list[str] = []
    for key in (PREFERRED, FALLBACK, LOCAL_PREFERRED, LOCAL_FALLBACK):
        if key in CLIENTS and key not in ordered:
            ordered.append(key)
    for key in CLIENTS:
        if key not in ordered:
            ordered.append(key)
    return tuple(ordered)


_remote_preflight: dict[str, Any] | None = None
_remote_result: ContextVar[dict[str, Any] | None] = ContextVar("plot_result", default=None)


def _provenance(key: str | None) -> dict[str, Any]:
    if key and llm_client.enabled():
        for data in (_remote_result.get(), _remote_preflight):
            if data and data.get("client_key") == key:
                return data
    return {}


def _plot_log(message: str) -> None:
    print(message, flush=True)


def model_for_client(client_key: str | None, requested_model: str | None = None) -> str | None:
    """Modell für eine Instanz: instanz-eigenes Modell, sonst das angeforderte.

    Jede Ollama-Instanz kann ein anderes Modell hosten: `ollama_instance` nutzt
    `OLLAMA_MODEL`, `fallback_ollama_instance` optional `OLLAMA_MODEL_FALLBACK`.
    Ist kein Instanzmodell gesetzt, gilt das angeforderte (Rollen-)Modell — das
    bisherige Verhalten bleibt damit unverändert.
    """
    info = _provenance(client_key) or CLIENTS.get(client_key or "") or {}
    return info.get("model") or requested_model


def _client_url_for_log(client_key: str | None) -> str:
    """Return the configured endpoint without URL credentials or query secrets."""
    info = _provenance(client_key) or CLIENTS.get(client_key or "") or {}
    if llm_client.enabled():
        return "-"
    base_url = str(info.get("url") or info.get("base_url") or "").strip()
    if not base_url:
        return "-"
    parsed = urlsplit(base_url)
    if not parsed.netloc:
        return base_url.partition("?")[0].partition("#")[0]
    safe_netloc = parsed.netloc.rsplit("@", 1)[-1]
    return urlunsplit((parsed.scheme, safe_netloc, parsed.path, "", ""))


def _route_label(key: str | None, api: str, model: str | None) -> str:
    role = {PREFERRED: "Primär", FALLBACK: "Fallback",
            LOCAL_PREFERRED: "Lokal", LOCAL_FALLBACK: "Lokal-Fallback"}.get(key, "Modell")
    name = model or "-"
    if not name.isprintable() or "://" in name:
        name = "[verborgen]"
    return f"{role} ({api}, {name})"


def describe_llm_models(requested_model: str | None = None) -> str:
    """Instanz → Modell als Text für Logs und Diagnose."""
    if llm_client.enabled():
        if not _remote_preflight:
            return "LLM service"
        return _route_label(_remote_preflight["client_key"], _remote_preflight["api"], _remote_preflight["model"])
    return ", ".join(
        f"{key}={model_for_client(key, requested_model) or '-'}" for key in CLIENTS
    )


def describe_llm_instances(requested_model: str | None = None, timeout: float = LLM_TIMEOUT) -> str:
    """Je Instanz: URL, Modell, Erreichbarkeit und ob das Modell dort vorhanden ist.

    Damit ist im Log nachvollziehbar, warum eine Instanz gewählt oder verworfen
    wurde (z. B. bevorzugte Instanz nicht erreichbar oder Modell fehlt).
    """
    if llm_client.enabled():
        return describe_llm_models(requested_model)
    parts = []
    for key, info in CLIENTS.items():
        instance_model = model_for_client(key, requested_model)
        endpoint = info.get("endpoint")
        if isinstance(endpoint, ConfiguredEndpoint):
            parts.append(
                f"{key} (api={endpoint.api} url={_client_url_for_log(key)} "
                f"model={instance_model or '-'}): configured=True available={endpoint.available()}"
            )
            continue
        if info.get("disabled"):
            parts.append(f"{key}: configured=False")
            continue
        probe = check_ollama_instance_and_model(
            info.get("base_url", ""),
            model=instance_model,
            api_key=info.get("api_key"),
            timeout=timeout,
        )
        parts.append(
            f"{key} (url={_client_url_for_log(key)} model={instance_model or '-'}): "
            f"reachable={probe.get('instance_available', False)} "
            f"model_found={probe.get('model_available', False)} "
            f"latency={float(probe.get('latency_s', 0.0)):.3f}s "
            f"models={probe.get('models', [])}"
        )
    return " | ".join(parts)

# Instantiate OpenAI client objects from the base_url/api_key entries
for _k, _info in list(CLIENTS.items()):
    if llm_client.enabled():
        _info.update(client=None, disabled=True)
    elif "client" not in _info:
        try:
            _info["client"] = OpenAI(base_url=_info.get("base_url"), api_key=_info.get("api_key"), max_retries=0)
        except Exception:
            _info["client"] = None

# Default client alias for embedding / non-LLM usage
client = CLIENTS[PREFERRED].get("client")

if DEBUG_LLM_SELECTION:
    logging.basicConfig(level=logging.DEBUG)

# Active client and model are selected once per job/process.
active_client_key: str | None = None
_active_client_model: str | None = None
#: Wird auf False gesetzt, wenn das Modell `reasoning_effort` ablehnt (HTTP 400).
_REASONING_EFFORT_SUPPORTED: bool = True
_active_client_lock: threading.RLock = threading.RLock()
UNAVAILABLE_MODELS_BY_CLIENT: dict[str, set[str]] = {}
VERIFIED_MODELS_BY_CLIENT: dict[str, set[str]] = {}
SMART_COMPARE_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}
_smart_compare_cache_lock: threading.RLock = threading.RLock()
_pending_comparisons: dict[tuple[Any, ...], Future[dict[str, Any]]] = {}
_comparison_client: ContextVar[str | None] = ContextVar("comparison_client", default=None)
_on_fallback: ContextVar[Callable[[], None] | None] = ContextVar("on_fallback", default=None)
_before_write: ContextVar[Callable[[], None] | None] = ContextVar("before_write", default=None)


def independent_decisions_enabled() -> bool:
    """Enable independent quotas only for an explicitly configured Decisions pair."""
    if llm_client.enabled():
        return bool(_remote_preflight and _remote_preflight.get("independent"))
    if os.environ.get("LLM_DECISION_INDEPENDENT_QUOTAS", "").strip().lower() not in {
        "1", "true", "yes", "on",
    }:
        return False
    for key in (PREFERRED, FALLBACK):
        info = CLIENTS.get(key, {})
        endpoint = info.get("endpoint")
        if info.get("disabled") or not isinstance(endpoint, ConfiguredEndpoint) or endpoint.api not in DECISION_PROTOCOLS:
            return False
    return True


@contextmanager
def plot_comparison_scope(
    on_fallback: Callable[[], None], before_write: Callable[[], None],
) -> Iterator[None]:
    """Bind recording-local fallback notification, write barrier and provenance."""
    client = _comparison_client.set(None)
    provenance = _remote_result.set(None)
    notification = _on_fallback.set(on_fallback)
    barrier = _before_write.set(before_write)
    try:
        yield
    finally:
        _before_write.reset(barrier)
        _on_fallback.reset(notification)
        _comparison_client.reset(client)
        _remote_result.reset(provenance)


def comparison_client_key() -> str | None:
    """Return the last comparison's actual endpoint in this context, including hits."""
    return _comparison_client.get()


def before_plot_write() -> None:
    """Wait for this recording's turn to write, if an ordered scan is active."""
    barrier = _before_write.get()
    if barrier is not None:
        barrier()


# ---------------------------------------------------------------------------
# Model name helpers
# ---------------------------------------------------------------------------

def _normalize_model_name(model: str | None) -> str:
    return (model or "").strip().lower()


def _is_model_not_found_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return "model" in text and ("not found" in text or "not_found_error" in text)


def _extract_model_name(model_entry: Any) -> str:
    if isinstance(model_entry, dict):
        return (model_entry.get("id") or model_entry.get("name") or "").strip()
    if isinstance(model_entry, str):
        return model_entry.strip()
    return ""


def _extract_models_from_payload(payload: Any):
    """Extract model entries from common Ollama/OpenAI-compatible /models payloads."""
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        # OpenAI style: {"object": "list", "data": [...]}
        # Other servers: {"models": [...]} or {"model": [...]}
        return payload.get("data") or payload.get("models") or payload.get("model")
    return None


def _model_matches_in_entries(model: str | None, model_entries: Any) -> bool:
    wanted = _normalize_model_name(model)
    if not wanted:
        return True
    if not model_entries:
        return False
    for entry in model_entries:
        candidate = _normalize_model_name(_extract_model_name(entry))
        if not candidate:
            continue
        if wanted == candidate or wanted in candidate:
            return True
    return False


def _mark_model_unavailable(client_key: str | None, model: str | None) -> None:
    normalized_model = _normalize_model_name(model)
    if not client_key or not normalized_model:
        return
    UNAVAILABLE_MODELS_BY_CLIENT.setdefault(client_key, set()).add(normalized_model)
    VERIFIED_MODELS_BY_CLIENT.get(client_key, set()).discard(normalized_model)
    if DEBUG_LLM_SELECTION:
        logging.debug(f"marked model unavailable for client={client_key} model={normalized_model}")


def _mark_model_verified(client_key: str | None, model: str | None) -> None:
    normalized_model = _normalize_model_name(model)
    if not client_key or not normalized_model:
        return
    VERIFIED_MODELS_BY_CLIENT.setdefault(client_key, set()).add(normalized_model)
    UNAVAILABLE_MODELS_BY_CLIENT.get(client_key, set()).discard(normalized_model)
    if DEBUG_LLM_SELECTION:
        logging.debug(f"marked model verified for client={client_key} model={normalized_model}")


def _verify_model_on_instance(client_key: str, model: str | None, timeout: float = LLM_TIMEOUT) -> bool:
    normalized_model = _normalize_model_name(model)
    if not normalized_model:
        return True
    if normalized_model in VERIFIED_MODELS_BY_CLIENT.get(client_key, set()):
        return True
    client_obj = (CLIENTS.get(client_key) or {}).get("client")
    if client_obj is None:
        return False
    try:
        _chat_completion(client_obj, client_key, model, None, "ping", 1, False, timeout)
        _mark_model_verified(client_key, model)
        return True
    except Exception as exc:
        if _is_model_not_found_error(exc):
            _mark_model_unavailable(client_key, model)
        if DEBUG_LLM_SELECTION:
            logging.debug(f"model verification failed for client={client_key}: {_preflight_error(exc)}")
        return False


# ---------------------------------------------------------------------------
# Instance probing and client selection
# ---------------------------------------------------------------------------

def probe_instance(base_url: str, api_key: str | None = None, timeout: float = LLM_TIMEOUT):
    """Probe the Ollama/OpenAI-style server for available models.

    Returns (reachable: bool, models: list|None, latency_s: float)
    """
    url = base_url.rstrip("/") + "/models"
    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    t0 = time.perf_counter()
    try:
        r = requests.get(url, headers=headers, timeout=timeout)
        latency = time.perf_counter() - t0
        if r.status_code == 200:
            try:
                data = r.json()
            except Exception:
                if DEBUG_LLM_SELECTION:
                    logging.debug("probe_instance returned non-json payload status=200")
                return True, None, latency
            models = _extract_models_from_payload(data)
            if DEBUG_LLM_SELECTION:
                logging.debug("probe_instance reachable")
            return True, models, latency
        return False, None, time.perf_counter() - t0
    except Exception:
        if DEBUG_LLM_SELECTION:
            logging.debug("probe_instance exception during probe")
        return False, None, time.perf_counter() - t0


def check_ollama_instance_and_model(base_url: str, model: str | None = None, api_key: str | None = None, timeout: float = LLM_TIMEOUT):
    """Simple check for instance and model availability via /models.

    Returns dict:
      {
        "instance_available": bool,
        "model_available": bool,
        "models": list[str],
        "latency_s": float,
      }
    """
    reachable, model_entries, latency = probe_instance(base_url, api_key=api_key, timeout=timeout)
    model_names = []
    if model_entries:
        for entry in model_entries:
            name = _extract_model_name(entry)
            if name:
                model_names.append(name)
    if model is None:
        model_available = reachable
    else:
        model_available = _model_matches_in_entries(model, model_entries)
    return {
        "instance_available": bool(reachable),
        "model_available": bool(model_available),
        "models": model_names,
        "latency_s": float(latency),
    }


def is_instance_available(client_key: str, model: str | None, timeout: float = LLM_TIMEOUT) -> bool:
    info = CLIENTS.get(client_key)
    if not info or info.get("disabled"):
        return False
    endpoint = info.get("endpoint")
    if isinstance(endpoint, ConfiguredEndpoint):
        return endpoint.available()
    # Instanz-eigenes Modell prüfen, nicht das Rollen-Modell.
    model = model_for_client(client_key, model)
    normalized_model = _normalize_model_name(model)
    if normalized_model and normalized_model in UNAVAILABLE_MODELS_BY_CLIENT.get(client_key, set()):
        if DEBUG_LLM_SELECTION:
            logging.debug(f"is_instance_available: cached unavailable model for key={client_key} model={normalized_model}")
        return False
    if normalized_model and normalized_model in VERIFIED_MODELS_BY_CLIENT.get(client_key, set()):
        return True
    probe = check_ollama_instance_and_model(
        info["base_url"],
        model=model,
        api_key=info.get("api_key"),
        timeout=timeout,
    )
    reachable = probe.get("instance_available", False)
    models = probe.get("models") or []
    if DEBUG_LLM_SELECTION:
        logging.debug(
            f"is_instance_available check for key={client_key} model={model} "
            f"reachable={reachable} model_available={probe.get('model_available')}"
        )
    if not reachable:
        return False
    # If caller doesn't request a specific model, server reachability is sufficient
    if model is None:
        return True

    # If the /models endpoint didn't return a model list, assume the server
    # can load models on demand. In that case, verify the selected model with
    # a tiny real completion request before accepting the instance.
    if not models:
        if DEBUG_LLM_SELECTION:
            logging.debug(f"is_instance_available: no model list from {client_key}, verifying model via small completion request")
        return _verify_model_on_instance(client_key, model, timeout=timeout)

    # Use the unified /models matching result for positive caching.
    if probe.get("model_available", False):
        _mark_model_verified(client_key, model)
        return True
    return False


_PREFLIGHT_HTTP = re.compile(r"Decisions API returned HTTP ([45][0-9]{2})")
_PREFLIGHT_REASONS = MappingProxyType({
    "Endpoint's process-local daily request limit reached": "Tageslimit erreicht (RPD)",
    "Endpoint's process-local request-per-minute limit reached": "Anfragelimit erreicht (RPM)",
    "Endpoint's process-local token-per-minute limit reached": "Tokenlimit erreicht (TPM)",
    "Endpoint is temporarily rate-limited": "Cooldown aktiv",
    "Decisions API rate limited (429)": "HTTP 429 (Anfragelimit, Cooldown)",
    "Invalid Decisions API response": "ungültige Antwort",
    "Decisions request failed (Timeout)": "Zeitüberschreitung",
    "Decisions request failed (ConnectTimeout)": "Zeitüberschreitung",
    "Decisions request failed (ReadTimeout)": "Zeitüberschreitung",
    "Decisions request failed (ConnectionError)": "Verbindungsfehler",
})


def _preflight_log(message: str) -> None:
    _plot_log(f"LLM PREFLIGHT: {message}")


def _preflight_label(key: str, model: str | None) -> str:
    info = CLIENTS.get(key) or {}
    endpoint = info.get("endpoint")
    role = "Fallback" if key in (FALLBACK, LOCAL_FALLBACK) else "Primary"
    if info.get("config_error"):
        return f"{role} (deaktiviert: {info['config_error']})"
    if info.get("disabled"):
        return f"{role} (deaktiviert)" if key in (PREFERRED, FALLBACK) else f"Lokal {role} (deaktiviert)"
    if isinstance(endpoint, ConfiguredEndpoint):
        api = endpoint.api
    else:
        role = f"Lokal {role}"
        api = "ollama"
    name = model_for_client(key, model) or "-"
    if not name.isprintable() or "://" in name:
        name = "[verborgen]"
    return f"{role} ({api}, {name})"


def _preflight_error(exc: Exception) -> str:
    """Only emit fixed diagnostics or a numeric status, never provider text."""
    status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
    if isinstance(status, int) and 400 <= status <= 599:
        return f"HTTP {status}"
    if isinstance(exc, (TimeoutError, requests.Timeout)):
        return "Zeitüberschreitung"
    if isinstance(exc, (ConnectionError, requests.ConnectionError)):
        return "Verbindungsfehler"
    message = str(exc)
    match = _PREFLIGHT_HTTP.fullmatch(message)
    if match:
        return f"HTTP {match[1]}"
    return _PREFLIGHT_REASONS.get(message.replace("Endpoint's shared ", "Endpoint's process-local "), "Anfrage fehlgeschlagen")


def _preflight_failure(client_key: str, model: str | None, timeout: float) -> str | None:
    """Return a safe reason on failure, or None if the existing probe succeeds."""
    endpoint = CLIENTS[client_key].get("endpoint")
    if not isinstance(endpoint, ConfiguredEndpoint):
        if not is_instance_available(client_key, model, timeout=timeout):
            return "Ollama-Instanz oder Modell nicht verfügbar"
        return None
    if not endpoint.available():
        return "Cooldown aktiv"
    effective_model = model_for_client(client_key, model) or endpoint.model
    if endpoint.api in DECISION_PROTOCOLS:
        endpoint.decisions("preflight")
    else:
        result = _chat_completion(endpoint, client_key, effective_model, None, "ping", 1, False, endpoint.timeout)
        if not getattr(result, "choices", None):
            return "leere Antwort"
    return None


def select_client(
    preferred_key: str = PREFERRED,
    fallback_key: str = FALLBACK,
    model: str | None = None,
    timeout: float = LLM_TIMEOUT,
    *,
    keys: tuple[str, ...] | list[str] | None = None,
    preflight: bool = False,
):
    """Return the first healthy key; report attempts only during explicit preflight."""
    candidates = keys if keys is not None else (preferred_key, fallback_key)
    for client_key in candidates:
        info = CLIENTS.get(client_key) or {}
        if info.get("disabled"):
            if preflight:
                _preflight_log(f"Übersprungen: {_preflight_label(client_key, model)}")
            continue
        if preflight:
            label = _preflight_label(client_key, model)
            try:
                _prompt_for_client(client_key, model)
            except PromptConfigurationError:
                _preflight_log(f"Übersprungen: {label}: Prompt fehlt")
                continue
            _preflight_log(f"Prüfe {label}")
            try:
                reason = _preflight_failure(client_key, model, timeout)
            except Exception as exc:
                reason = _preflight_error(exc)
            if reason:
                _preflight_log(f"Fehlgeschlagen: {label}: {reason}")
                continue
            _preflight_log(f"OK: {label}")
            return client_key
        try:
            available = is_instance_available(client_key, model, timeout=timeout)
        except Exception:
            available = False
        if available:
            if DEBUG_LLM_SELECTION:
                logging.debug(f"select_client: choosing {client_key} for model={model}")
            return client_key
    if DEBUG_LLM_SELECTION:
        logging.debug(f"select_client: no client available for model={model}")
    return None


def get_client_for_call(model: str | None = None, timeout: float = LLM_TIMEOUT):
    """Return the client selected for this run, probing only on first selection."""
    global active_client_key, _active_client_model
    with _active_client_lock:
        if active_client_key is None or _active_client_model != model:
            active_client_key = select_client(model=model, timeout=timeout, keys=_candidate_client_keys())
            _active_client_model = model
            if DEBUG_LLM_SELECTION:
                logging.debug(f"get_client_for_call: selected {active_client_key} for run model={model}")
        key = active_client_key
        if key is None:
            raise RuntimeError(f"No available LLM instance found for model {model!r}")
        if DEBUG_LLM_SELECTION:
            logging.debug(f"get_client_for_call: returning run client key={key} for model={model}")
        return CLIENTS[key]["client"], key


def ensure_llm_preflight(model: str | None, timeout: float = LLM_TIMEOUT) -> str:
    """Preflight the configured chain and pin the first functional instance.

    Try the explicit primary and fallback before either local Ollama instance.
    Report order, probe outcomes and selection on stdout without extra requests.
    If no model works, abort the run with ``RuntimeError``.
    """
    global active_client_key, _active_client_model, _remote_preflight
    if llm_client.enabled():
        with _active_client_lock:
            identity = (os.environ.get("LLM_SERVICE_URL"), model)
            if _remote_preflight and _remote_preflight["identity"] == identity:
                return _remote_preflight["client_key"]
            _remote_preflight = None
            _remote_result.set(None)
            try:
                selection = _discover_plot(identity)
                _remote_preflight, _, _ = _dispatch_plot(selection)
            except RuntimeError as exc:
                _preflight_log(f"Abbruch: Kein Kandidat hat die Prüfung bestanden. {_preflight_error(exc)}")
                raise RuntimeError(f"No available LLM instance on service: {_preflight_error(exc)}") from None
            return _remote_preflight["client_key"]
    with _active_client_lock:
        keys = _candidate_client_keys()
        if active_client_key is not None and _active_client_model == model:
            _preflight_log(f"{_preflight_label(active_client_key, model)} bereits gewählt; keine erneute Prüfung")
            return active_client_key
        _preflight_log("Reihenfolge: " + " -> ".join(_preflight_label(key, model) for key in keys))
        has_explicit_chain = any(
            isinstance((CLIENTS.get(key) or {}).get("endpoint"), ConfiguredEndpoint)
            for key in keys
        ) or any(key in CLIENTS for key in (LOCAL_PREFERRED, LOCAL_FALLBACK))

        def require_prompt(key: str) -> None:
            try:
                _prompt_for_client(key, model)
            except PromptConfigurationError:
                _preflight_log(f"Abbruch: Prompt fehlt für {_preflight_label(key, model)}")
                raise

        if not has_explicit_chain:
            # Legacy Ollama keeps validating both prompt mappings up front.
            for client_key in keys:
                if not (CLIENTS.get(client_key) or {}).get("disabled"):
                    require_prompt(client_key)
        selected = select_client(
            PREFERRED, FALLBACK, model=model, timeout=timeout,
            keys=keys, preflight=True,
        )
        if selected is None:
            _preflight_log("Abbruch: Kein Kandidat hat die Prüfung bestanden.")
            raise RuntimeError(f"No available LLM instance found for model {model!r}")
        # Custom/mocked selectors must still fail on an unprompted selected model.
        if has_explicit_chain:
            require_prompt(selected)
        active_client_key = selected
        _active_client_model = model
        _preflight_log(f"Gewählt: {_preflight_label(selected, model)} (erster erfolgreicher Kandidat)")
        return selected



def _fallback_candidates(client_key: str | None) -> list[str]:
    """Remaining preflight candidates after ``client_key``, skipping disabled."""
    order = list(_candidate_client_keys())
    if client_key in order:
        index = order.index(client_key)
        candidates = [
            key for key in order[index + 1:]
            if not (CLIENTS.get(key) or {}).get("disabled")
        ]
        if candidates:
            return candidates
        if (order == [PREFERRED, FALLBACK] and client_key == FALLBACK
                and not CLIENTS[PREFERRED].get("disabled") and not independent_decisions_enabled()):
            return [PREFERRED]
        return []
    other = FALLBACK if client_key == PREFERRED else PREFERRED
    return [other] if other in CLIENTS else []


def _llm_call_with_client_fallback(client_obj, client_key: str, model: str | None, call_fn, caller_name: str = ""):
    """Execute one LLM call and retry along the remaining preflight chain.

    `call_fn(client_obj, model)` erhält das **instanz-eigene** Modell; beim
    Wechsel auf eine Alternativ-Instanz wird es erneut aufgelöst, damit dort das
    passende Modell verwendet wird. Independent quotas preserve the preflight
    selection; each endpoint's pool reserves quota before network I/O.
    """
    global active_client_key
    independent = independent_decisions_enabled()

    def invoke(key: str, client: Any, requested: str | None) -> Any:
        _comparison_client.set(key)
        return call_fn(client, requested)

    label = f" in {caller_name}" if caller_name else ""
    try:
        return invoke(client_key, client_obj, model)
    except Exception as e:
        _plot_log(f"LLM call failed on {client_key}{label}: {_preflight_error(e)}. Trying fallback...")
        if _is_model_not_found_error(e):
            _mark_model_unavailable(client_key, model)
        last_exc = e
        for alt_key in _fallback_candidates(client_key):
            alt_info = CLIENTS.get(alt_key) or {}
            if alt_info.get("disabled"):
                continue
            try:
                if not is_instance_available(alt_key, model, timeout=LLM_TIMEOUT):
                    continue
            except Exception:
                continue
            alt_client = alt_info.get("client")
            if alt_client is None:
                last_exc = RuntimeError(f"No client object available for fallback key {alt_key}")
                continue
            alt_model = model_for_client(alt_key, model) or model
            try:
                response = invoke(alt_key, alt_client, alt_model)
                if not independent:
                    with _active_client_lock:
                        active_client_key = alt_key
                return response
            except Exception as e2:
                if _is_model_not_found_error(e2):
                    _mark_model_unavailable(alt_key, alt_model)
                _plot_log(f"Fallback failed{label} on {alt_key}: {_preflight_error(e2)}")
                last_exc = e2
        raise last_exc


# Do not probe Ollama during module import. The CLI preflight selects the run client;
# direct library callers select it lazily on their first LLM request.


# ---------------------------------------------------------------------------
# Choice content extraction
# ---------------------------------------------------------------------------

def _choice_content(choice_or_response):
    """Safely extract `message.content` from a choice or response object/dict."""
    try:
        obj = choice_or_response
        if hasattr(obj, "choices"):
            obj = obj.choices[0]
        content = getattr(getattr(obj, "message", None), "content", None)
        if content is None and isinstance(obj, dict):
            msg = obj.get("message") or {}
            if isinstance(msg, dict):
                content = msg.get("content")
        return (content or "").strip()
    except Exception:
        try:
            if isinstance(choice_or_response, dict):
                choices = choice_or_response.get("choices", [])
                if choices:
                    msg = choices[0].get("message", {}) or {}
                    return (msg.get("content") or "").strip()
        except Exception:
            pass
    return ""


# ---------------------------------------------------------------------------
# LLM Prompts
# ---------------------------------------------------------------------------

SYSTEM_PROMPT_INITIAL = """
You are an expert in semantic text comparison.

Compare the NFO and TXT content.

Return ONLY a single float number between 0 and 1.

0 = completely different meaning
1 = identical meaning

Output format example:
0.83
"""

FAST_PROMPT = """
You are a precise semantic validator for a global movie database. 
Your task is to determine whether two descriptions are about the EXACT SAME MOVIE, even if the wording, focus, detail level, or language (German vs. English) differ.

Analyze the texts step-by-step using the following criteria:
1. Core Plot & Conflict: What is the main storyline/inciting incident?
2. Character Dynamics: Do the main characters, names, or roles match?
3. Setting & Genre: Do the time period, location, and overall genre align?

Rules:
- Ignore stylistic differences or if one text is much shorter than the other (treat the shorter one as a potential summary/subset of the longer one).
- Translation variance: Keep in mind that German translations of titles or terms might differ from English originals.

Output requirements:
- Score: a float between 0.0 and 1.0
- Explanation: concise reasoning (~100 tokens) explaining why you gave this score
- Maximum 100 tokens
- Format exactly:
Score: <float>
Explanation: <text>
"""

DEEP_PROMPT = FAST_PROMPT


class PromptConfigurationError(RuntimeError):
    """Raised when the selected model has no specific or default prompt."""


@lru_cache(maxsize=1)
def _load_score_prompt_config() -> tuple[
    str | None,
    Mapping[str, str],
    Mapping[str, str],
    tuple[tuple[str, str], ...],
]:
    config = json.loads(
        files("movie_metadata").joinpath("llm_prompts.json").read_text(encoding="utf-8")
    )
    if not isinstance(config, dict):
        raise ValueError("llm_prompts.json must contain a JSON object")

    default_prompt = config.get("default_prompt")
    if default_prompt is None or (
        isinstance(default_prompt, str) and not default_prompt.strip()
    ):
        default_prompt = None
    elif not isinstance(default_prompt, str):
        raise ValueError("llm_prompts.json default_prompt must be a prompt key or empty")
    prompt_files = config.get("prompt_files")
    models = config.get("models")
    if not isinstance(prompt_files, dict):
        raise ValueError("llm_prompts.json prompt_files must map keys to text-file paths")

    prompts: dict[str, str] = {}
    for prompt_id, prompt_file in prompt_files.items():
        if not isinstance(prompt_id, str) or not isinstance(prompt_file, str):
            raise ValueError("llm_prompts.json prompt_files entries must be strings")
        path = PurePosixPath(prompt_file)
        if (
            path.is_absolute()
            or len(path.parts) != 2
            or path.parts[0] != "prompts"
            or "\\" in prompt_file
            or path.suffix != ".txt"
        ):
            raise ValueError(f"llm_prompts.json has an invalid prompt-file path: {prompt_file!r}")
        prompt_text = (
            files("movie_metadata")
            .joinpath(*path.parts)
            .read_text(encoding="utf-8")
            .rstrip("\r\n")
        )
        if not prompt_text.strip():
            raise ValueError(f"Prompt file {prompt_file!r} must not be empty")
        prompts[prompt_id] = prompt_text

    if default_prompt is not None and default_prompt not in prompts:
        raise ValueError(f"llm_prompts.json default_prompt {default_prompt!r} is not defined")
    if not isinstance(models, dict):
        raise ValueError("llm_prompts.json models must map model names to prompt keys")

    model_prompt_ids: dict[str, str] = {}
    model_prefixes: list[tuple[str, str]] = []
    for model, prompt_id in models.items():
        normalized_model = _normalize_model_name(model) if isinstance(model, str) else ""
        if not normalized_model or not isinstance(prompt_id, str) or prompt_id not in prompts:
            raise ValueError(f"llm_prompts.json has an invalid model prompt mapping: {model!r}")
        if "*" in normalized_model:
            if not normalized_model.endswith("*") or normalized_model.count("*") != 1 or len(normalized_model) == 1:
                raise ValueError(f"llm_prompts.json has an invalid model prefix mapping: {model!r}")
            model_prefixes.append((normalized_model[:-1], prompt_id))
        else:
            model_prompt_ids[normalized_model] = prompt_id

    return (
        default_prompt,
        MappingProxyType(prompts),
        MappingProxyType(model_prompt_ids),
        tuple(model_prefixes),
    )


_DEFAULT_SCORE_PROMPT, _SCORE_PROMPTS, _PROMPT_ID_BY_MODEL, _PROMPT_PREFIXES = _load_score_prompt_config()
DEEP_PROMPT_SCORE_ONLY = (
    _SCORE_PROMPTS[_DEFAULT_SCORE_PROMPT]
    if _DEFAULT_SCORE_PROMPT is not None
    else None
)


def _deep_prompt_for_model(model: str | None) -> str:
    """Resolve exact, longest-prefix, then default prompt; raise if none is configured."""
    normalized_model = _normalize_model_name(model)
    prompt_id = _PROMPT_ID_BY_MODEL.get(normalized_model)
    if prompt_id is None:
        match = max(
            (item for item in _PROMPT_PREFIXES if normalized_model.startswith(item[0])),
            key=lambda item: len(item[0]),
            default=None,
        )
        if match is not None:
            prompt_id = match[1]
        elif _DEFAULT_SCORE_PROMPT is not None:
            prompt_id = _DEFAULT_SCORE_PROMPT
        else:
            raise PromptConfigurationError(
                f"No score prompt is configured for model {model!r}; add an exact or prefix "
                "mapping in llm_prompts.json or configure a default_prompt"
            )
    return _SCORE_PROMPTS[prompt_id]


def _prompt_for_client(client_key: str, model: str | None) -> str:
    endpoint = CLIENTS[client_key].get("endpoint")
    if isinstance(endpoint, ConfiguredEndpoint) and endpoint.api in DECISION_PROTOCOLS:
        return DECISION_QUESTION
    return _deep_prompt_for_model(model_for_client(client_key, model))


def _resolve_system_prompt(
    system_prompt: str | Callable[[str | None], str], model: str | None
) -> str:
    return system_prompt(model) if callable(system_prompt) else system_prompt


# ---------------------------------------------------------------------------
# Score extraction
# ---------------------------------------------------------------------------

_SCORE = re.compile(r"Score:\s*([0-9.]+(?:[Ee][+-]?[0-9]+)?)")


def extract_score_and_expl(text):
    score_match = _SCORE.search(text)
    score = float(score_match.group(1)) if score_match else 0.0

    expl_match = re.search(r"Explanation:\s*(.+)", text, re.DOTALL)
    explanation = expl_match.group(1).strip() if expl_match else ""

    return score, explanation


# ---------------------------------------------------------------------------
# LLM execution
# ---------------------------------------------------------------------------

def _native_ollama_chat(
    client_obj: Any,
    model: str | None,
    system_prompt: str | Callable[[str | None], str] | None,
    prompt: str,
    max_tokens: int,
    use_reasoning_effort: bool,
    timeout: float = 120,
) -> Any:
    base_url = str(getattr(client_obj, "base_url", "")).rstrip("/")
    parsed_url = urlsplit(base_url)
    path = parsed_url.path.rstrip("/")
    if path.endswith("/v1"):
        path = path[:-3]
    chat_url = urlunsplit((parsed_url.scheme, parsed_url.netloc, f"{path}/api/chat", "", ""))
    if not parsed_url.scheme or not parsed_url.netloc:
        raise RuntimeError(f"Invalid Ollama base URL: {base_url!r}")

    messages = []
    if system_prompt is not None:
        messages.append({"role": "system", "content": _resolve_system_prompt(system_prompt, model)})
    messages.append({"role": "user", "content": prompt})
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": 0,
            "num_predict": max_tokens,
        },
    }
    if OLLAMA_NUM_CTX is not None:
        body["options"]["num_ctx"] = OLLAMA_NUM_CTX
    if use_reasoning_effort and LLM_REASONING_EFFORT:
        body["think"] = False if LLM_REASONING_EFFORT == "none" else LLM_REASONING_EFFORT

    with ollama_slots.slot(base_url, model or ""):
        response = requests.post(chat_url, json=body, timeout=timeout)
    if not response.ok:
        reason = "model does not support thinking" if (
            response.status_code == 400 and "does not support thinking" in response.text.lower()
        ) else f"Ollama /api/chat HTTP {response.status_code}"
        raise requests.HTTPError(reason, response=response)
    result = response.json()
    message = result.get("message")
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        raise RuntimeError("Ollama /api/chat response has no message content")

    eval_tokens = int(result.get("eval_count") or 0)
    finish_reason = result.get("done_reason")
    if not isinstance(finish_reason, str):
        finish_reason = "length" if eval_tokens >= max_tokens else ("stop" if result.get("done") else None)
    tokens_used = int(result.get("prompt_eval_count") or 0) + eval_tokens
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=message["content"]),
                finish_reason=finish_reason,
            )
        ],
        usage=SimpleNamespace(total_tokens=tokens_used),
    )


@lru_cache(maxsize=8)
def _legacy_budget(url: str, model: str) -> BudgetPool:
    return BudgetPool(url, model, ("ollama",))


def _chat_completion(client, key, model, system_prompt, prompt, max_tokens, reasoning, timeout=None):
    """Meter exactly one wire request (including probes and truncation retries)."""
    endpoint = client if isinstance(client, ConfiguredEndpoint) else None
    if endpoint:
        client = endpoint.client
        timeout = endpoint.timeout
        budget = endpoint.budget
    else:
        url = CLIENTS.get(key, {}).get("base_url") or str(getattr(client, "base_url", ""))
        budget = _legacy_budget(url, model or "")
    ollama = not endpoint or endpoint.api == "ollama"
    system = _resolve_system_prompt(system_prompt, model) if system_prompt is not None else None
    estimated = (len(str(prompt)) + len(system or "")) // 3 + max_tokens
    _, event = budget.acquire(estimated, wait=False)
    try:
        if ollama and OLLAMA_NUM_CTX is not None:
            result = _native_ollama_chat(client, model, system, prompt, max_tokens, reasoning,
                                         timeout=timeout if timeout is not None else 120)
        else:
            options = {}
            if timeout is not None:
                options["timeout"] = timeout
            if ollama and reasoning and LLM_REASONING_EFFORT:
                options["reasoning_effort"] = LLM_REASONING_EFFORT
            messages = [{"role": "system", "content": system}] if system is not None else []
            messages.append({"role": "user", "content": prompt})
            result = client.chat.completions.create(
                model=model, temperature=0, max_tokens=max_tokens, messages=messages, **options,
            )
    except Exception as exc:
        response = getattr(exc, "response", None)
        status = getattr(exc, "status_code", None) or getattr(response, "status_code", None)
        if status == 429:
            headers = getattr(response, "headers", {}) or {}
            budget.rate_limited(headers.get("Retry-After"), event=event)
        else:
            budget.release(event)
        raise
    usage = getattr(result, "usage", None)
    tokens = usage.get("total_tokens") if isinstance(usage, dict) else getattr(usage, "total_tokens", None)
    if type(tokens) is int:
        budget.record_tokens(event, tokens)
    if system is not None and endpoint:
        choice = result.choices[0]
        if getattr(choice, "finish_reason", None) == "stop":
            match = _SCORE.search(_choice_content(choice))
            if match is None or not 0 <= float(match.group(1)) <= 1:
                raise ValueError("invalid score")
    return result


def run_llm(
    model,
    system_prompt: str | Callable[[str | None], str],
    prompt,
    max_tokens=400,
):
    """Run a plot request, reporting the actual model even after a non-sticky fallback."""
    global _REASONING_EFFORT_SUPPORTED
    reasoning = _REASONING_EFFORT_SUPPORTED
    _comparison_client.set(None)
    t0 = time.perf_counter()
    # Reuse the instance selected for this run; only actual request failures trigger fallback.
    client_obj, client_key = get_client_for_call(model=model, timeout=LLM_TIMEOUT)
    # Modell der gewählten Instanz verwenden (z. B. anderes Modell auf der Fallback-Instanz).
    effective_model = model_for_client(client_key, model) or model
    if system_prompt is _deep_prompt_for_model:
        _prompt_for_client(client_key, model)

    def _call(use_reasoning_effort: bool):
        def call_fn(c, m):
            key = comparison_client_key() or client_key
            if isinstance(c, ConfiguredEndpoint) and c.api in DECISION_PROTOCOLS:
                if client_key == PREFERRED and key == FALLBACK and independent_decisions_enabled():
                    return c.decisions(prompt, on_request=_on_fallback.get())
                return c.decisions(prompt)
            return _chat_completion(c, key, m, system_prompt, prompt, max_tokens,
                                    use_reasoning_effort and reasoning)

        return _llm_call_with_client_fallback(
            client_obj,
            client_key,
            effective_model,
            call_fn,
            caller_name="run_llm",
        )

    try:
        response = _call(use_reasoning_effort=True)
    except PromptConfigurationError:
        raise
    except Exception as e:
        # Nicht-Thinking-Modelle (z. B. llama3:8b-instruct) lehnen `reasoning_effort`
        # mit HTTP 400 ab. Dann den Parameter global abschalten und einmal ohne ihn
        # wiederholen — so bleibt OLLAMA_REASONING_EFFORT gefahrlos setzbar.
        if LLM_REASONING_EFFORT and reasoning and "does not support thinking" in str(e).lower():
            _REASONING_EFFORT_SUPPORTED = False
            _plot_log(
                f"WARN Modell {effective_model!r} unterstützt kein Thinking — "
                f"OLLAMA_REASONING_EFFORT={LLM_REASONING_EFFORT!r} wird für diesen Lauf ignoriert"
            )
            try:
                response = _call(use_reasoning_effort=False)
            except PromptConfigurationError:
                raise
            except Exception as e2:
                elapsed = time.perf_counter() - t0
                return "", f"error: {_preflight_error(e2)}", 0, elapsed, effective_model
        else:
            elapsed = time.perf_counter() - t0
            return "", f"error: {_preflight_error(e)}", 0, elapsed, effective_model

    try:
        choice = response.choices[0]
        content = _choice_content(choice)
        finish_reason = getattr(choice, "finish_reason", None)
    except Exception:
        elapsed = time.perf_counter() - t0
        _plot_log(f"LLM response parsing failed (elapsed {elapsed:.3f}s)")
        return "", "error: Invalid response", 0, elapsed, effective_model

    # extract token usage if available
    tokens_used = None
    try:
        usage = getattr(response, "usage", None)
        if usage is None and isinstance(response, dict):
            usage = response.get("usage")
        if usage is not None:
            tokens_used = getattr(usage, "total_tokens", None) if not isinstance(usage, dict) else usage.get("total_tokens")
            if tokens_used is not None:
                tokens_used = int(tokens_used)
    except Exception:
        tokens_used = None

    elapsed = time.perf_counter() - t0
    deep_score = None
    if finish_reason == "length":
        _plot_log(f"Warning: Response was cut off due to max_tokens limit (model: {model}, max_tokens: {max_tokens})")
        content += " [TRUNCATED]"
    elif finish_reason == "stop":
        deep_score, _ = extract_score_and_expl(content)
    used = comparison_client_key() or client_key
    effective_model = model_for_client(used, model) or effective_model
    location = f"url={_client_url_for_log(used)}"
    _plot_log(f"LLM model={effective_model} (requested={model}) used={used} {location} elapsed={elapsed:.3f}s tokens passed={max_tokens} tokens used={tokens_used} finish={finish_reason} result={deep_score}")
    return content, finish_reason, (tokens_used or 0), elapsed, effective_model


def run_llm_with_retries(
    model,
    system_prompt: str | Callable[[str | None], str],
    prompt,
    step=100,
    max_tokens_cap=2000,
    max_tokens_deep=100,
    cfg: RunConfig | None = None,
    *,
    complete: Callable[[int], tuple[str, str, int]] | None = None,
):
    """Call `run_llm` and if the model response is cut off (finish_reason == 'length'),
    retry with increased token limit until the response is not truncated or the cap
    is reached. Returns tuple (raw_content, finish_reason, tokens_used).
    """
    cfg = cfg or RunConfig()

    # Determine starting token budget in order of precedence:
    # 1. cfg.max_tokens_deep if cfg provided
    # 2. provided max_tokens_deep parameter or fallback 100
    if cfg is not None and getattr(cfg, "max_tokens_deep", None) is not None:
        try:
            current = int(cfg.max_tokens_deep)
        except Exception:
            current = int(max_tokens_deep or 100)
    else:
        current = int(max_tokens_deep or 100)

    if complete is not None:
        current = min(current, max_tokens_cap)
    attempt = 1
    while True:
        if complete is None:
            try:
                _, call_client_key = get_client_for_call(model=model, timeout=LLM_TIMEOUT)
            except RuntimeError:
                call_client_key = None
            call_model = model_for_client(call_client_key, model) or model
            _plot_log(f"Calling LLM {call_model} on {call_client_key} with max_tokens={current}")
            raw, finish, tokens_used, elapsed_call, _ = run_llm(model, system_prompt, prompt, max_tokens=current)
        else:
            started = time.perf_counter()
            raw, finish, tokens_used = complete(current)
            elapsed_call = time.perf_counter() - started
        last_tokens = current
        # propagate unexpected None
        if raw is None and finish is None:
            return "", None, current

        # If run_llm reported an error, stop retrying and propagate it
        if isinstance(finish, str) and finish.startswith("error:"):
            return raw, finish, current

        # If the response was truncated (finish == 'length'), update cfg accordingly
        if finish == "length":
            try:
                # Wachstum schrittweise um `step`, gedeckelt durch `max_tokens_cap`.
                # `tokens_used` ist die Gesamtzahl (Prompt + Completion) und taugt
                # daher NICHT als Basis: bei langen Prompts (NFO + TXT) sprang die
                # frühere 2/3-Heuristik sofort auf den Cap und der Retry entfiel.
                schritt = int(step) if int(step) > 0 else 50
                naechstes = min(int(current) + schritt, int(max_tokens_cap))
                if complete is None:
                    cfg.max_tokens_deep = int(naechstes)
            except Exception:
                naechstes = int(current)

            # Grenze erreicht: die erhöhte Grenze wurde bereits verwendet.
            if naechstes <= current:
                return raw, finish, (tokens_used or current)

            # use increased tokens and retry
            _plot_log(f"Retrying llm model {model} attempt={attempt+1} with increased max_tokens: {naechstes} (previous finish_reason: {finish}, last_call_elapsed={elapsed_call:.3f}s, last_tokens={last_tokens})")
            attempt += 1
            current = int(naechstes)
            continue

        # Not truncated -> return the result
        return raw, finish, (tokens_used or current)


# ---------------------------------------------------------------------------
# Smart compare
# ---------------------------------------------------------------------------

def _plot_prompt(nfo: str, txt: str) -> str | None:
    if not has_meaningful_content(nfo, 10) or not has_meaningful_content(txt, 10):
        return None
    return f"""
    NFO:
    {nfo}

    TXT:
    {txt}
    """


def _plot_cap(cfg: RunConfig) -> int:
    return max(1000, int(cfg.max_tokens_deep or max_tokens_deep_expl) * 2)


def _plot_score(raw, finish, used_tokens, passed, started, instance, model):
    if isinstance(finish, str) and finish.startswith("error:"):
        return 0.0, f"LLM error: {finish}"
    score, explanation = extract_score_and_expl(raw)
    source = _provenance(instance)
    origin = f"Deep API used: {source['api']}" if source else f"Deep instance used: {instance}"
    return score, (
        f"Deep model used: {model}\n"
        f"{origin}\n"
        f"Deep model tokens_passed: {passed}\n"
        f"Deep model explanation: {explanation}\n"
        f"Deep model finish reason: {finish}\n"
        f"Deep model tokens_used: {used_tokens}\n"
        f"Time deepcompare: {time.perf_counter() - started:.3f}s\n"
    )


def smart_compare(nfo, txt, cfg: RunConfig | None = None):
    """Compare plots using the responding model's prompt and the gateway's budget in service mode."""
    if llm_client.enabled():
        return _remote_compare(nfo, txt)
    cfg = cfg or RunConfig()
    _comparison_client.set(None)
    prompt = _plot_prompt(nfo, txt)
    if prompt is None:
        return 0.0, "Insufficient content in one or both texts"
    try:
        started = time.perf_counter()
        reply = run_llm_with_retries(
            DEEPMODEL, _deep_prompt_for_model, prompt, step=100, max_tokens_cap=_plot_cap(cfg), cfg=cfg,
        )
        instance = comparison_client_key()
        return _plot_score(*reply, cfg.max_tokens_deep, started, instance, model_for_client(instance, DEEPMODEL))
    except PromptConfigurationError:
        raise
    except Exception as exc:
        return 0.0, f"LLM error: {_preflight_error(exc)}"


@dataclass(frozen=True)
class _PlotStep:
    key: str
    route: llm_client.RemoteRoute

    def prompt(self) -> str:
        return DECISION_QUESTION if self.route.typed else _deep_prompt_for_model(self.route.model)

    def label(self) -> str:
        return _route_label(self.key, self.route.api, self.route.model)


def _discover_plot(identity, previous=None):
    catalog = llm_client.discover()
    decisions = catalog.tasks.get("decision", ())
    local = catalog.tasks.get("plot_local", ())
    steps = tuple(_PlotStep(FALLBACK if i else PREFERRED, route) for i, route in enumerate(decisions))
    steps += tuple(_PlotStep(LOCAL_FALLBACK if i else LOCAL_PREFERRED, route) for i, route in enumerate(local))
    if previous:
        # A stale fallback must not resurrect an earlier failed Decision.
        if previous["client_key"] in (LOCAL_PREFERRED, LOCAL_FALLBACK):
            steps = steps[len(decisions):]
        elif previous["client_key"] == FALLBACK:
            start = next((i for i, route in enumerate(decisions) if route.id == previous["id"]),
                         min(previous["index"], len(decisions)))
            steps = steps[start:]
    return {"identity": identity, "revision": catalog.revision, "steps": steps,
            "independent": catalog.independent_quotas and len(decisions) > 1}


def _remote_reply(step: _PlotStep, prompt: str | None) -> tuple[str, tuple[str, str, int, int] | None]:
    """Use each chat route's advertised budget; typed decisions have no generation limit."""
    route = step.route
    system = step.prompt()
    if route.typed:
        data = route.decisions_response(prompt or "preflight", llm_provider.same_movie_questions())
        tokens = (data.get("usage") or {}).get("total_tokens", 0)
        choice = llm_provider.same_movie_response(data["answers"], tokens).choices[0]
        return data.get("model") or route.model, (
            choice.message.content, choice.finish_reason, tokens, 0,
        )
    cap = route.max_output_tokens
    if cap is None:
        raise RuntimeError("Missing plot output limit")
    if prompt is None:
        data = route.complete([{"role": "user", "content": "ping"}], max_tokens=1)
        if not data.get("choices"):
            raise ValueError("Empty probe")
        return data.get("model") or route.model, None

    messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    model = route.model
    passed = 0

    def complete(limit):
        nonlocal model, passed
        passed = limit
        data = route.complete(messages, temperature=0, max_tokens=limit)
        model = data.get("model") or route.model
        choice = data["choices"][0]
        finish = choice["finish_reason"]
        if finish not in ("stop", "length"):
            raise ValueError("Invalid finish reason")
        return choice["message"]["content"], finish, (data.get("usage") or {}).get("total_tokens", 0)

    budget = RunConfig(max_tokens_deep=route.max_tokens or cap)
    reply = run_llm_with_retries(route.model, system, prompt, max_tokens_cap=cap, cfg=budget, complete=complete)
    raw, finish, _ = reply
    match = _SCORE.search(raw)
    if finish != "stop" or match is None or not 0 <= float(match[1]) <= 1:
        raise ValueError("Invalid plot response")
    return model, (*reply, passed)


def _dispatch_plot(selection: dict[str, Any], prompt: str | None = None) -> tuple[
    dict[str, Any], dict[str, Any] | None, tuple[str, str, int, int] | None
]:
    """Walk only the caller's plot chain. Refresh removed route IDs at most once."""
    probe = prompt is None
    attempted = set()
    refreshed = False
    notified = False
    while True:
        steps = selection["steps"]
        if probe:
            _preflight_log("Reihenfolge: " + " -> ".join(step.label() for step in steps))
        for index, step in enumerate(steps):
            route = step.route
            if route.id in attempted:
                continue
            attempted.add(route.id)
            if probe:
                _preflight_log(f"Prüfe {step.label()}")
            elif (step.key == FALLBACK and selection["independent"] and not notified
                  and steps[0].key == PREFERRED):
                notified = True
                notify = _on_fallback.get()
                if notify:
                    notify()
            try:
                model, reply = _remote_reply(step, prompt)
            except (RuntimeError, ValueError, TypeError, KeyError, IndexError) as exc:
                log = _preflight_log if probe else _plot_log
                reason = "Prompt fehlt" if isinstance(exc, PromptConfigurationError) else _preflight_error(exc)
                log(f"Fehlgeschlagen: {step.label()}: {reason}")
                if isinstance(exc, llm_client.ServiceError):
                    if exc.status_code == 422:
                        raise
                    if exc.status_code == 404 and not refreshed:
                        refreshed = True
                        selection = _discover_plot(selection["identity"], None if probe else selection)
                        break
                continue
            source = {"client_key": step.key, "id": route.id, "model": model, "api": route.api}
            if probe:
                _preflight_log(f"Gewählt: {step.label()} (erster erfolgreicher Kandidat)")
                # Local primary is deliberately retried on each new comparison.
                start = index if step.key in (PREFERRED, FALLBACK) else next(
                    i for i, item in enumerate(steps) if item.key == LOCAL_PREFERRED
                )
                return {**selection, **source, "index": index, "steps": steps[start:]}, None, None
            return selection, source, reply
        else:
            raise RuntimeError("No working plot route")


def _remote_compare(nfo: str, txt: str) -> tuple[float, str]:
    global _remote_preflight
    _comparison_client.set(None)
    _remote_result.set(None)
    prompt = _plot_prompt(nfo, txt)
    if prompt is None:
        return 0.0, "Insufficient content in one or both texts"
    try:
        if not _remote_preflight or _remote_preflight["identity"][0] != os.environ.get("LLM_SERVICE_URL"):
            ensure_llm_preflight(DEEPMODEL)
        selection = _remote_preflight
        started = time.perf_counter()
        actual, source, reply = _dispatch_plot(selection, prompt)
        if actual is not selection:
            with _active_client_lock:
                if _remote_preflight is selection:
                    # Pin the start of the refreshed chain, not a transient fallback.
                    first = actual["steps"][0]
                    _remote_preflight = {**actual, "client_key": first.key, "id": first.route.id,
                                         "model": first.route.model, "api": first.route.api,
                                         "index": selection["index"]}
        _comparison_client.set(source["client_key"])
        _remote_result.set({**source, "revision": actual["revision"]})
        return _plot_score(*reply, started, source["client_key"], source["model"])
    except RuntimeError as exc:
        return 0.0, f"LLM error: {_preflight_error(exc)}"


def _smart_compare_cache_key(nfo: str | None, txt: str | None, cfg: RunConfig | None = None) -> tuple[Any, ...]:
    """Build a stable key for smart_compare reuse.

    The key intentionally includes model+prompt+token budget and SHA256 hashes.
    Cache hits are additionally guarded by exact raw-text equality checks.
    """
    cfg = cfg or RunConfig()
    nfo_text = nfo or ""
    txt_text = txt or ""
    nfo_hash = hashlib.sha256(nfo_text.encode("utf-8", errors="surrogatepass")).hexdigest()
    txt_hash = hashlib.sha256(txt_text.encode("utf-8", errors="surrogatepass")).hexdigest()
    if llm_client.enabled():
        selection = _remote_preflight or {}
        prompts = []
        for step in selection.get("steps", ()):
            try:
                prompt = step.prompt()
            except PromptConfigurationError:
                prompt = None
            route = step.route
            prompts.append((route.id, route.model, prompt, route.max_tokens, route.max_output_tokens))
        return ("service", os.environ.get("LLM_SERVICE_URL"), selection.get("revision"),
                tuple(prompts), nfo_hash, txt_hash)
    client_keys = tuple(
        key for key in _candidate_client_keys()
        if not (CLIENTS.get(key) or {}).get("disabled")
    )
    prompt_parts: list[str] = []
    for key in client_keys:
        try:
            prompt_parts.append(_prompt_for_client(key, DEEPMODEL))
        except PromptConfigurationError:
            prompt_parts.append(f"<missing-prompt:{key}>")
    prompt_hash = hashlib.sha256(
        "\0".join(prompt_parts).encode("utf-8")
    ).hexdigest()
    endpoint_identity = tuple(
        (
            info["endpoint"].api,
            info["endpoint"].base_url,
        )
        for info in (CLIENTS.get(key) or {} for key in client_keys)
        if isinstance(info.get("endpoint"), ConfiguredEndpoint)
    )
    model_identity = tuple(
        (key, model_for_client(key, DEEPMODEL)) for key in client_keys
    )
    return (
        DEEPMODEL,
        model_identity,
        prompt_hash,
        endpoint_identity,
        int(getattr(cfg, "max_tokens_deep", max_tokens_deep_expl) or max_tokens_deep_expl),
        nfo_hash,
        len(nfo_text),
        txt_hash,
        len(txt_text),
    )


def smart_compare_cached(nfo, txt, cfg: RunConfig | None = None):
    """Share identical in-flight comparisons and reuse successful scores with provenance."""
    cfg = cfg or RunConfig()
    nfo_text = nfo or ""
    txt_text = txt or ""
    key = _smart_compare_cache_key(nfo_text, txt_text, cfg)

    pending_key = (key, nfo_text, txt_text)
    with _smart_compare_cache_lock:
        cached = SMART_COMPARE_CACHE.get(key)
        if cached is not None and cached["nfo_text"] == nfo_text and cached["txt_text"] == txt_text:
            _comparison_client.set(cached["client_key"])
            source = cached.get("source")
            _remote_result.set(dict(source, cached=True) if source else None)
            return cached["score"], cached["explanation"]
        pending = _pending_comparisons.get(pending_key)
        owner = pending is None
        if pending is None:
            pending = Future()
            _pending_comparisons[pending_key] = pending

    if not owner:
        result = pending.result()
        _comparison_client.set(result["client_key"])
        source = result.get("source")
        _remote_result.set(dict(source, cached=True) if source else None)
        return result["score"], result["explanation"]

    try:
        score, explanation = smart_compare(nfo_text, txt_text, cfg)
        if llm_client.enabled() and _remote_result.get() and _remote_result.get()["revision"] != key[2]:
            # Lazy preflight or a stale ID changed the catalog used by this call.
            key = _smart_compare_cache_key(nfo_text, txt_text, cfg)
        result = {
            "nfo_text": nfo_text,
            "txt_text": txt_text,
            "score": score,
            "explanation": explanation,
            "client_key": comparison_client_key(),
            "source": _remote_result.get(),
        }
        if not (isinstance(explanation, str) and explanation.startswith("LLM error:")):
            with _smart_compare_cache_lock:
                SMART_COMPARE_CACHE[key] = result
        pending.set_result(result)
        return score, explanation
    except BaseException as exc:
        pending.set_exception(exc)
        raise
    finally:
        with _smart_compare_cache_lock:
            del _pending_comparisons[pending_key]


# ---------------------------------------------------------------------------
# Content quality check
# ---------------------------------------------------------------------------

def has_meaningful_content(text, min_words=10):

    if not text:
        return False

    words = text.split()

    # 1. Mindestlänge
    if len(words) < min_words:
        return False

    # 3. Buchstabenanteil
    alpha_ratio = sum(c.isalpha() for c in text) / max(len(text), 1)
    if alpha_ratio < 0.6:
        return False

    return True


# ---------------------------------------------------------------------------
# Plot comparison file writer
# ---------------------------------------------------------------------------

def write_plot_comparison_file(FASTMODEL=None, DEEPMODEL=None, base_path=None, plot_nfo=None, plot_txt=None, similarity_score=None, explanation=None, score=None, txt_year=None, nfo_year=None, file_type=None, info_line=None, txt_country_list=None, txt_country_keys=None, log_meta_line=None, description_meta_line=None, used_instance=None, used_model=None):
    """Write <nfo>.plot.txt after any recording-local write barrier has passed."""
    if not base_path:
        return
    plot_file_path = base_path + ".plot.txt"
    similarity_text = ""
    year_diff = None
    direct = used_instance and not llm_client.enabled()
    inst_text = f" Used Instance: {used_instance}" if direct else ""
    url_text = f" Used URL: {_client_url_for_log(used_instance)}" if direct else ""
    endpoint = (CLIENTS.get(used_instance) or {}).get("endpoint")
    api = _provenance(used_instance).get("api") or getattr(endpoint, "api", None)
    api_text = f" Used API: {api}" if api else ""
    model_text = f" Used Model: {used_model}" if used_model else ""
    if FASTMODEL:
        header = "Datum: " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + " Fast Model: " + (FASTMODEL or "") + " Requested Deep Model: " + (DEEPMODEL or "") + inst_text + url_text + api_text + model_text + "\n"
    else:
        header = "Datum: " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + " Requested Deep Model: " + (DEEPMODEL or "") + inst_text + url_text + api_text + model_text + "\n"

    if similarity_score is not None:
        try:
            similarity_text = f"{float(similarity_score):.4f}"
        except (ValueError, TypeError):
            similarity_text = str(similarity_score)

    explanation_text = "" if explanation is None else str(explanation)
    if score is None:
        score_text = "N/A"
    else:
        try:
            score_text = f"{float(score):.4f}"
        except (TypeError, ValueError):
            score_text = "N/A"

    before_plot_write()
    try:
        with open(plot_file_path, "w", encoding="utf-8") as f:
            f.write(header)
            f.write("#####\n")
            if plot_nfo is not None:
                f.write("NFO:\n")
                f.write((plot_nfo or "").strip())
            else:
                f.write("NFO:None\n")
            f.write("\n")
            f.write("______\n")
            f.write("\n")
            if plot_txt is not None:
                f.write("TXT:\n")
                f.write((plot_txt or "").strip())
            else:
                f.write("TXT:None\n")
            f.write("\n#####\n")
            f.write("\nEnd of Plot\n\n")
            f.write("similarity_score:")
            f.write(similarity_text)
            f.write("\n")
            f.write("explanation:")
            f.write(explanation_text)
            f.write("\n")
            f.write("Score:")
            f.write(f"{score_text}\n")
            if txt_year is None:
                f.write("txt_year:None\n")
            else:
                f.write(f"txt_year: {txt_year}\n")
            if nfo_year is None:
                f.write("nfo_year:None\n")
            else:
                f.write(f"nfo_year: {nfo_year}\n")
            if txt_year is not None and nfo_year is not None:
                try:
                    year_diff = abs(float(txt_year) - float(nfo_year))
                    f.write(f"year_diff: {year_diff}\n")
                except (TypeError, ValueError):
                    year_diff = None

            # Additional context requested: file type, recognized Info= line, and canonical TXT countries
            try:
                f.write(f"file_type: {file_type}\n")
            except Exception:
                pass
            try:
                if file_type == "log":
                    f.write("recognized_meta_line:")
                    if log_meta_line:
                        f.write(" " + ((log_meta_line or "") + "\n"))
                    else:
                        f.write("None\n")
                elif file_type == "txt":
                    f.write("recognized_meta_line:")
                    # prefer a concise description meta line (from Description=|...|)
                    if description_meta_line:
                        f.write(" " + (description_meta_line or "") + "\n")
                    elif info_line:
                        f.write(" " + (info_line or "") + "\n")
                    else:
                        f.write("None\n")
            except Exception:
                pass
            try:
                if file_type == "log":
                    f.write(f"meta_line_present: {bool(log_meta_line)}\n")
                elif file_type == "txt":
                    # consider present when either Info= or a Description meta segment was found
                    f.write(f"meta_line_present: {bool(info_line or description_meta_line)}\n")
            except Exception:
                pass
            try:
                contains_year = False
                if file_type == "log":
                    # require a whitespace OR a slash before the year (user requested)
                    contains_year = bool(re.search(r"(?:(?<=\s)|(?<=/))(?:19|20)\d{2}\b", log_meta_line or ""))
                if file_type == "txt" and (info_line or description_meta_line):
                    # require a whitespace OR a slash before the year (user requested)
                    candidate = description_meta_line or info_line
                    contains_year = bool(re.search(r"(?:(?<=\s)|(?<=/))(?:19|20)\d{2}\b", candidate or ""))
                f.write(f"meta_line_contains_year: {contains_year}\n")
            except Exception:
                pass
            try:
                f.write("recognized_txt_countries_canonical:")
                if txt_country_keys:
                    if isinstance(txt_country_keys, (set, list, tuple)):
                        f.write(", ".join(sorted(list(txt_country_keys))) + "\n")
                    else:
                        f.write(" " + str(txt_country_keys) + "\n")
                else:
                    f.write("None\n")
            except Exception:
                pass

            sim_val = None
            if similarity_score is not None:
                try:
                    sim_val = float(similarity_score)
                except (TypeError, ValueError):
                    sim_val = None

            nfo_plot_ok = has_min_words(plot_nfo, 10)
            txt_plot_ok = has_min_words(plot_txt, 10)

            if (
                year_diff is not None
                and year_diff > 2
                and (nfo_plot_ok and txt_plot_ok)
                and sim_val is not None
                and sim_val <= 0.6
            ):
                f.write("Rescrape: True\n")
    except Exception as e:
        print(f"ERROR writing plot comparison file {plot_file_path}: {e}")


# ---------------------------------------------------------------------------
# NFO comparison with external sources
# ---------------------------------------------------------------------------

def compare_nfo_with_external(
    nfo_root,
    base_path,
    outfile,
    log_file,
    cfg: RunConfig | None = None,
    precomputed_plot_similarity_score=None,
    precomputed_plot_similarity_explanation=None,
    precomputed_plot_similarity_status: str | None = None,
    plot_report_used_instance: str | None = None,
    plot_report_used_model: str | None = None,
    plot_report_used_time: str | None = None,
):
    """
    Vergleicht NFO mit externer Datei (.txt, .log, .mkv.log)
    Score nach Kriterien:
    Jahr +2, Laufzeit +2, Schauspieler +3, Rollen +1, Land +1
    Titel-Similarity: gestaffelt abhängig von Datei-Typ
    Plot reports prefer provenance from the comparison, not the run's selection.
    """
    cfg = cfg or RunConfig()

    # use module-level country normalization helpers (canonical_country_keys, split_country_list, etc.)

    generic_roles = {"mann", "frau", "kind", "mädchen", "junge", "polizist", "arzt", "actress", "actor", "schauspieler", "schauspielerin", "protagonist", "antagonist", "hauptrolle", "nebenrolle", "maid", "servant", "driver", "officer", "boss", "chef", "lehrer", "schüler", "student", "freundin", "freund", "partner", "kollege", "kollegin"}
    score = 0
    txt_path = base_path + ".txt"
    filmlog_path = None
    content_text = ""

    # --- Match Flags für Kombinationswertung ---
    year_match = False
    year_diff = None
    runtime_match = False
    actor_match = False
    role_match = False
    country_match = False
    title_match = False

    txt_year = None
    nfo_year = nfo_root.findtext("year") or None
    bracketed_text_from_infoline = None
    filename = os.path.splitext(os.path.basename(base_path))[0]
    # Qualitäts-Tags ("(1080p)", "(HD, ac3)") sind kein Originaltitel.
    filename = strip_quality_tags(filename)
    bracketed_text_match = re.search(r"\s*\(([^)]*)\)$", filename)
    bracketed_text = bracketed_text_match.group(1) if bracketed_text_match else None
    if bracketed_text is not None:
        filename = re.sub(r"\s*\([^)]*\)$", "", filename)

    filename = re.sub(r"[^\w\s]", " ", filename)
    filename = re.sub(r"\s+", " ", filename).strip()

    if "Mary" in filename:
        print("Debug: Filename:", filename)
        print("Debug: Bracketed text:", bracketed_text)

    # ------------------- Vergleich mit .txt -------------------
    if os.path.exists(txt_path):
        try:
            lines = read_text(txt_path)
        except Exception:
            msg = f"Fehler beim Lesen der TXT-Datei: {txt_path}"
            print(msg)
            return score, None, year_diff, "error", msg

        txt_year, txt_country_list, txt_country_keys, info_line, description_meta_line = extract_txt_meta_year_and_countries(lines, strict=True, unmatched_container=None)
        # If strict extraction yielded fewer canonical keys than raw tokens,
        # try a non-strict pass as a fallback (handles cases like
        # 'Uruguay / Deutschland / Argentinien' where strict matching can miss aliases).
        try:
            if txt_country_list and (not txt_country_keys or len(txt_country_keys) < len([t for t in txt_country_list if t])):
                fb = canonical_country_keys(txt_country_list, strict=False, unmatched=None)
                if fb:
                    txt_country_keys = fb
        except Exception:
            pass

        # If requested, print recognized meta-data and which source appears to have produced it.
        if cfg.print_recognized_meta_data:
            source = None
            # Prefer Info= if it clearly matches the meta patterns
            candidate_info = (info_line or "").strip()
            candidate_desc = (description_meta_line or "").strip()
            if candidate_info:
                if TXT_META_PATTERN.search(re.sub(r"^\s*FSK\s*\d+\s*", "", candidate_info, flags=re.IGNORECASE)):
                    source = "Info"
                elif TYPE2_GENRE_COUNTRY_YEAR_PATTERN.search(candidate_info):
                    source = "Info"
            if not source and candidate_desc:
                if TXT_META_PATTERN.search(re.sub(r"^\s*FSK\s*\d+\s*", "", candidate_desc, flags=re.IGNORECASE)):
                    source = "Description"
                elif TYPE2_GENRE_COUNTRY_YEAR_PATTERN.search(candidate_desc):
                    source = "Description"
            # If still no clear source, check whether a timer-like name produced year/countries
            if not source and txt_year and txt_country_list:
                source = "MetaCandidate"
            if not source:
                source = "NoneDetected"

            msg = (
                f"RECOGNIZED META: {txt_path} -> year={txt_year!r} countries={txt_country_list!r} "
                f"canonical={sorted(list(txt_country_keys))!r} source={source} \n"
                f"  Info=<{candidate_info}> \n  DescriptionMeta=<{candidate_desc}>"
            )
            print(msg)
            outfile.write(msg + "\n")
            log_file.write(msg + "\n")

        bracketed_text_match_from_infoline = re.search(r"\s*\(([^)]*)\)$", info_line)
        if bracketed_text_match_from_infoline:
            bracketed_text_from_infoline = bracketed_text_match_from_infoline.group(1)

        description_line = next((l for l in lines if l.startswith("Description=")), "")

        duration_line_raw = next((l for l in lines if l.startswith("Duration=")), "")
        duration_line = duration_line_raw.replace("Duration=", "", 1) if duration_line_raw else ""

        content_text = extract_description(description_line or "").lower()
        meta_fallback_line = description_meta_line
        meta_candidates = []
        if info_line:
            meta_candidates.append(info_line)
        if meta_fallback_line:
            meta_candidates.append(meta_fallback_line)

        # Jahr nur aus Meta-Zeilen entnehmen (Land + Jahr),
        # nicht aus beliebigem Fließtext wie "Sommer 1989".
        year_diff = abs(int(nfo_year) - int(txt_year)) if txt_year and nfo_year else None
        if year_diff is not None:
            if year_diff == 0:
                score += 3
            elif year_diff == 1:
                score += 1.5
            year_match = year_diff <= 1
        # Land - alle Länder aus NFO auslesen
        nfo_countries = [c.text.lower() for c in nfo_root.findall("country") if c.text]
        if not nfo_countries:
            nfo_countries = [(nfo_root.findtext("country") or "").lower()]

        # Länderliste aus TXT-Metazeilen (inkl. Mehrfachländer wie D/A/CH)
        if not txt_country_list:
            for meta_candidate in meta_candidates:
                m_meta = TXT_META_PATTERN.search((meta_candidate or "").strip())
                if m_meta:
                    txt_country_list = split_country_list(m_meta.group(1))
                    break

        nfo_country_keys = canonical_country_keys(nfo_countries)
        # txt_country_keys obtained from extractor
        matched_countries = nfo_country_keys & txt_country_keys

        if matched_countries:
            match_count = len(matched_countries)
            if match_count >= 3:
                score += 7
            elif match_count == 2:
                score += 4
            elif match_count == 1:
                score += 1
            country_match = True

        # Laufzeit
        nfo_runtime = nfo_root.findtext("runtime") or ""
        m = re.match(r"(\d{2}):(\d{2}):(\d{2})", duration_line)
        if m and nfo_runtime:
            dur_txt_min = int(m.group(1)) * 60 + int(m.group(2))
            try:
                nfo_runtime_int = int(nfo_runtime)
                if nfo_runtime_int > 0:
                    percentage_diff = abs(nfo_runtime_int - dur_txt_min) / nfo_runtime_int * 100
                    if percentage_diff <= 3:
                        score += 2
                        runtime_match = True
                    elif percentage_diff <= 7:
                        score += 1
                        runtime_match = True
            except (ValueError, TypeError):
                pass

        # Schauspieler / Rollen
        actors = [a.text.lower() for a in nfo_root.findall("actor/name") if a.text]
        roles = [r.text.lower() for r in nfo_root.findall("actor/role") if r.text]

        # Track bereits gesuchte Namen um Mehrfachsuche zu vermeiden
        searched_actors = set()
        actor_matches = 0

        for actor in actors:
            if actor not in searched_actors and re.search(r"\b" + re.escape(actor) + r"\b", content_text.lower()):
                searched_actors.add(actor)
                actor_matches += 1

        # gestaffelte Bewertung
        if actor_matches == 1:
            score += 4
            actor_match = True
        elif actor_matches == 2:
            score += 7   # 4 + 3
            actor_match = True
        elif actor_matches >= 3:
            score += 9   # 4 + 3 + 2
            actor_match = True

        # Rollen: pro Rolle genau einmal werten
        # Erst kompletter Rollenname (+2), sonst Nachname (+1), sonst Vorname (+1)
        searched_role_parts = set()
        for role in roles:
            role = role.lower()
            role_word_count = len(role.split())

            if role not in searched_role_parts and re.search(r"\b" + re.escape(role) + r"\b", content_text):
                if role_word_count <= 1:
                    score += 1
                else:
                    score += 3
                role_match = True
                searched_role_parts.add(role)
                continue

            parts = role.split()
            if len(parts) > 1:
                last_name = parts[-1]
                first_name = parts[0]

                # generische Rollen ignorieren
                if last_name not in generic_roles and len(last_name) > 3:
                    if last_name not in searched_role_parts and re.search(r"\b" + re.escape(last_name) + r"\b", content_text):
                        score += 1
                        role_match = True
                        searched_role_parts.add(last_name)
                        continue

                # Vorname als weitere Fallback-Option
                if first_name not in generic_roles and len(first_name) > 3:
                    if first_name not in searched_role_parts and re.search(r"\b" + re.escape(first_name) + r"\b", content_text):
                        score += 1
                        role_match = True
                        searched_role_parts.add(first_name)

        file_type = "txt"

    else:
        for ext in [".log", ".mkv.log"]:
            candidate = base_path + ext
            if os.path.exists(candidate):
                filmlog_path = candidate
                break

        file_type = "log" if filmlog_path else "none"

        if filmlog_path:
            try:
                lines = read_text(filmlog_path)
            except Exception:
                msg = f"Fehler beim Lesen der LOG-Datei: {filmlog_path}"
                print(msg)
                return score, None, year_diff, "error", msg

            description_source_lines = _slice_log_lines_for_metadata(lines)
            is_type1_log = _is_type1_log(description_source_lines)

            _log_res = extract_log_meta_year_and_countries(
                lines,
                split_country_list_func=split_country_list,
                cfg=cfg,
                file_path=filmlog_path,
            )
            if _log_res is None:
                txt_year, txt_country_list, txt_country_keys, _txt_genre, bracketed_text_from_log, log_meta_line = (None, [], set(), None, None, None)
            else:
                txt_year, txt_country_list, txt_country_keys, _txt_genre, bracketed_text_from_log, log_meta_line = _log_res
            if bracketed_text_from_log:
                bracketed_text_from_infoline = bracketed_text_from_log

            runtime_minutes = None
            for line in lines[:5]:
                if ".." in line:
                    m = re.match(r"(\d+:\d+)\.\.(\d+:\d+)", line)
                    if m:
                        t1 = parse_runtime(m.group(1))
                        t2 = parse_runtime(m.group(2))
                        if t1 is not None and t2 is not None:
                            if t2 < t1:
                                t2 += 24 * 60
                            runtime_minutes = t2 - t1
                        break

            time_range_idx = None
            for idx, line in enumerate(description_source_lines):
                if re.match(r"^\d{1,2}:\d{2}\.\.\d{1,2}:\d{2}$", (line or "").strip()):
                    time_range_idx = idx
                    break

            content_text = _extract_description_from_log_lines(
                description_source_lines,
                time_range_idx,
                is_type1=is_type1_log,
            ) or ""

            actors = [a.text.lower() for a in nfo_root.findall("actor/name") if a.text]
            roles = [r.text.lower() for r in nfo_root.findall("actor/role") if r.text]

            year_diff = abs(int(nfo_year) - int(txt_year)) if txt_year and nfo_year else None
            if year_diff is not None:
                if year_diff == 0:
                    score += 3
                elif year_diff == 1:
                    score += 1.5
                year_match = year_diff <= 1

            # Land - alle Länder aus NFO auslesen
            nfo_countries = [c.text.lower() for c in nfo_root.findall("country") if c.text]
            if not nfo_countries:
                nfo_countries = [(nfo_root.findtext("country") or "").lower()]

            nfo_country_keys = canonical_country_keys(nfo_countries)
            txt_country_keys = canonical_country_keys(txt_country_list)
            matched_countries = nfo_country_keys & txt_country_keys

            if matched_countries:
                match_count = len(matched_countries)
                if match_count >= 3:
                    score += 7
                elif match_count == 2:
                    score += 4
                elif match_count == 1:
                    score += 1
                country_match = True

            nfo_runtime = nfo_root.findtext("runtime") or ""
            if nfo_runtime and runtime_minutes:
                try:
                    nfo_runtime_int = int(nfo_runtime)
                    if nfo_runtime_int > 0:
                        percentage_diff = abs(nfo_runtime_int - runtime_minutes) / nfo_runtime_int * 100
                        if percentage_diff <= 3:
                            score += 2
                            runtime_match = True
                        elif percentage_diff <= 7:
                            score += 1
                            runtime_match = True
                except (ValueError, TypeError):
                    pass

            # Track bereits gesuchte Namen um Mehrfachsuche zu vermeiden
            searched_actors = set()
            actor_matches = 0

            for actor in actors:
                if actor not in searched_actors and re.search(r"\b" + re.escape(actor) + r"\b", content_text):
                    searched_actors.add(actor)
                    actor_matches += 1

            # gestaffelte Bewertung
            if actor_matches == 1:
                score += 4
                actor_match = True
            elif actor_matches == 2:
                score += 7   # 4 + 3
                actor_match = True
            elif actor_matches >= 3:
                score += 9   # 4 + 3 + 2
                actor_match = True

            # Rollen: pro Rolle genau einmal werten
            # Erst kompletter Rollenname (+2), sonst Nachname (+1), sonst Vorname (+1)
            searched_role_parts = set()
            for role in roles:
                role = role.lower()
                role_word_count = len(role.split())

                if role not in searched_role_parts and re.search(r"\b" + re.escape(role) + r"\b", content_text):
                    if role_word_count <= 1:
                        score += 1
                    else:
                        score += 3
                    role_match = True
                    searched_role_parts.add(role)
                    continue

                parts = role.split()
                if len(parts) > 1:
                    last_name = parts[-1]
                    first_name = parts[0]

                    # generische Rollen ignorieren
                    if last_name not in generic_roles and len(last_name) > 3:
                        if last_name not in searched_role_parts and re.search(r"\b" + re.escape(last_name) + r"\b", content_text):
                            score += 1
                            role_match = True
                            searched_role_parts.add(last_name)
                            continue

                    # Vorname als weitere Fallback-Option
                    if first_name not in generic_roles and len(first_name) > 3:
                        if first_name not in searched_role_parts and re.search(r"\b" + re.escape(first_name) + r"\b", content_text):
                            score += 1
                            role_match = True
                            searched_role_parts.add(first_name)

        file_type = "log"

    # ------------------- Titel-Similarity -------------------
    title = nfo_root.findtext("title") or ""
    originaltitle = nfo_root.findtext("originaltitle") or ""
    plot_nfo = nfo_root.findtext("plot") or ""
    plot_txt = content_text or ""

    sim_ratio = max(
        similarity(bracketed_text, title),
        similarity(bracketed_text, originaltitle),
        similarity(bracketed_text_from_infoline, title),
        similarity(bracketed_text_from_infoline, originaltitle),
        similarity(filename, title),
        similarity(filename, originaltitle),
    )

    if sim_ratio >= 0.7:
        title_match = True

    if file_type == "txt":
        if sim_ratio >= 0.95:
            score += 3.5
        elif sim_ratio >= 0.9:
            score += 3
        elif sim_ratio >= 0.8:
            score += 2.5
        elif sim_ratio >= 0.7:
            score += 2
        elif sim_ratio >= 0.6:
            score += 1
    elif file_type == "log":
        if sim_ratio >= 0.95:
            score += 3.5
        elif sim_ratio >= 0.9:
            score += 3
        elif sim_ratio >= 0.8:
            score += 2.5
        elif sim_ratio >= 0.7:
            score += 2
        elif sim_ratio >= 0.6:
            score += 1
    else:
        if sim_ratio >= 0.95:
            score += 9
        elif sim_ratio >= 0.9:
            score += 8
        elif sim_ratio >= 0.8:
            score += 7
        elif sim_ratio >= 0.7:
            score += 6
        elif sim_ratio >= 0.6:
            score += 5

    # ------------------- Kombinations-Bewertung -------------------
    # (hier kannst du später beliebig erweitern)
    # sehr starke Kombinationen
    if year_match and runtime_match:
        score += 2

    if actor_match and role_match:
        score += 3

    # Titel-Kombinationen (Similarity abhängig)
    if title_match and year_match:
        score += 0.5 + sim_ratio * 1.5

    plot_similarity_score = None
    days_diff = 0
    plot_sim_score_last_updated = nfo_root.findtext("plot_sim_score_date")
    try:
        if plot_sim_score_last_updated is not None:
            last_date = datetime.strptime(plot_sim_score_last_updated, "%Y-%m-%d").date()
            today = datetime.now().date()
            days_diff = (today - last_date).days
        else:
            days_diff = 0
        if cfg.max_days_plot is not None and days_diff < cfg.max_days_plot:
            # msg = f'{base_path} - using stored plot similarity score in NFO {plot_similarity_score:.4f} aktualisiert vor {days_diff} Tagen (max_days_plot={cfg.max_days_plot}) '
            # print(msg)
            # outfile.write(msg + '\n')
            # log_file.write(msg + '\n')
            marker_tag = "plot_sim_score"
            last_plot_sim_score = nfo_root.findtext(marker_tag)
            if last_plot_sim_score is not None:
                plot_similarity_score = float(last_plot_sim_score)
        else:
            plot_similarity_score = None

    except ValueError:
        # Ungültiges Datumsformat, trotzdem verarbeiten
        pass

    used_model = None
    used_instance = None
    explanation = "Plot similarity comparison not executed"
    plot_similarity_status = "not-run"
    if score < cfg.low_score_threshold and cfg.use_plot_similarity:
        if plot_similarity_score is not None:
            # msg = f'Found existing plot similarity score in NFO: {plot_similarity_score:.4f} for {base_path}'
            plot_similarity_status = "cached"
            used_model = nfo_root.findtext("plot_sim_score_model") or plot_report_used_model
            used_instance = plot_report_used_instance
            if cfg.print_score:
                msg = f"{base_path} - score low, using existing plot similarity score {plot_similarity_score:.4f} in NFO aktualisiert vor {days_diff} Tagen (max_days_plot={cfg.max_days_plot}) "
                print(msg)
                outfile.write(msg + "\n")
                log_file.write(msg + "\n")
            if plot_report_used_model or plot_report_used_instance:
                model_note = f" with model {plot_report_used_model}" if plot_report_used_model else ""
                explanation = f"Reusing plot similarity score from an earlier comparison in this run{model_note}"
            else:
                explanation = "Using plot similarity score stored in .nfo file from previous comparison"
            if plot_report_used_time:
                explanation += f"; Time deepcompare: {plot_report_used_time}"
            if plot_sim_score_last_updated is not None:
                explanation = explanation + " dated " + plot_sim_score_last_updated
        else:
            # Only invoke the LLM for plot comparison if the preliminary nfo score
            # is above the configured minimum for LLM candidates. Otherwise skip
            # the expensive LLM call and treat as no plot similarity.
            if score < cfg.llm_candidate_min_score:
                plot_similarity_status = "skipped-low-score"
                explanation = f"LLM skipped: nfo_score {score:.1f} < llm_candidate_min_score {cfg.llm_candidate_min_score}"
                if cfg.print_score:
                    msg = f'"{base_path}" score low: {score:.4f} < llm_candidate_min_score {cfg.llm_candidate_min_score} - skipping LLM plot comparison'
                    print(msg)
                    outfile.write(msg + "\n")
                    log_file.write(msg + "\n")
            else:
                plot_similarity_status = "llm"
                if cfg.print_score:
                    msg = f'"{base_path}" score low: {score:.4f} starting plot similarity comparison...'
                    print(msg)
                    outfile.write(msg + "\n")
                    log_file.write(msg + "\n")

                precomputed = precomputed_plot_similarity_score is not None or precomputed_plot_similarity_explanation is not None
                if precomputed:
                    plot_similarity_score = precomputed_plot_similarity_score
                    explanation = precomputed_plot_similarity_explanation or ""
                    if precomputed_plot_similarity_status:
                        plot_similarity_status = precomputed_plot_similarity_status
                else:
                    plot_similarity_score, explanation = smart_compare_cached(plot_nfo, plot_txt, cfg)
                instance_match = re.search(r"^Deep instance used: (\S+)$", explanation or "", re.MULTILINE)
                if llm_client.enabled():
                    used_instance = plot_report_used_instance or comparison_client_key()
                elif instance_match:
                    used_instance = instance_match.group(1)
                elif independent_decisions_enabled():
                    used_instance = plot_report_used_instance if precomputed else comparison_client_key()
                else:
                    used_instance = active_client_key
                model_match = re.search(r"^Deep model used: (.+)$", explanation or "", re.MULTILINE)
                used_model = model_match.group(1) if model_match else model_for_client(used_instance, DEEPMODEL)
                if isinstance(explanation, str):
                    if explanation.startswith("LLM error:"):
                        plot_similarity_status = explanation
                        plot_similarity_score = None
                    elif "response was cut off" in explanation.lower():
                        plot_similarity_status = "llm response cut off error"
                        plot_similarity_score = None

        if plot_similarity_status not in ("not-run", "skipped-low-score"):
            source = _provenance(used_instance)
            cached = plot_similarity_status == "cached" or source.get("cached")
            parts = ["LLM Plotvergleich"]
            if cached:
                parts.append("Cache")
            if used_instance:
                endpoint = CLIENTS.get(used_instance, {}).get("endpoint")
                api = source.get("api") or getattr(endpoint, "api", "-" if llm_client.enabled() else "ollama")
                parts.append(_route_label(used_instance, api, used_model))
                url = _client_url_for_log(used_instance)
                if url != "-":
                    parts.append(f"url={url}")
            elif used_model and cached:
                parts.append(f"Modell={used_model}")
            if plot_similarity_score is None:
                parts.append(f"kein Ergebnis ({plot_similarity_status})")
            elif explanation == "Insufficient content in one or both texts":
                parts.append("übersprungen: zu wenig Text")
            else:
                parts.append(f"plot_score={plot_similarity_score:.4f}")
            if not cached:
                timing = re.search(r"Time deepcompare:\s*([0-9.]+s)", explanation or "")
                if timing:
                    parts.append(f"Dauer={timing.group(1)}")
            message = " · ".join(parts)
            print(message)
            for stream in (outfile, log_file):
                if stream:
                    stream.write(message + "\n")

        if plot_similarity_score is not None:
            # if cfg.print_score:
            #     print(f"Debug: Plot similarity score: {plot_similarity_score:.4f}")
            # print(f"Debug: Event similarity score: {event_similarity_score:.4f}")
            if plot_similarity_score >= 0.9:
                score += 8
            elif plot_similarity_score >= 0.8:
                score += 7
            elif plot_similarity_score >= 0.7:
                score += 6
        else:
            if cfg.print_score:
                print("Debug: Plot similarity score: None")

    if score >= 20:
        confidence = "sehr sicher"
    elif score >= 14:
        confidence = "wahrscheinlich"
    elif score >= 9:
        confidence = "unsicher"
    else:
        confidence = "kein Match"

    if cfg.print_score:
        msg = f"{base_path} - final score: {score:.4f} ({confidence})"
        print(msg)
        outfile.write(msg + "\n")
        log_file.write(msg + "\n")

    if cfg.write_plot_comparison_data:
        # Prepare safe args in case some variables are not defined in all branches
        info_line_arg = info_line if "info_line" in locals() and info_line is not None else ""
        txt_country_list_arg = txt_country_list if "txt_country_list" in locals() else None
        txt_country_keys_arg = txt_country_keys if "txt_country_keys" in locals() else None
        file_type_arg = file_type if "file_type" in locals() else None
        # Determine best available log meta line to report when file_type == 'log'
        log_meta_line_arg = None
        # prefer a candidate that contains BOTH a year and a country hint
        year_re = re.compile(r"(?:(?<=\s)|(?<=/))(?:19|20)\d{2}\b")
        country_re = re.compile(r"\b(?:" + COUNTRY_HINT_PATTERN + r")\b", re.IGNORECASE)
        candidates = []
        if "log_meta_line" in locals() and log_meta_line:
            candidates.append(log_meta_line)
        if "bracketed_text_from_log" in locals() and bracketed_text_from_log:
            candidates.append(bracketed_text_from_log)
        if "bracketed_text_from_infoline" in locals() and bracketed_text_from_infoline:
            candidates.append(bracketed_text_from_infoline)
        # also consider the plain info_line if present
        if "info_line" in locals() and info_line:
            candidates.append(info_line)

        for cand in candidates:
            try:
                if cand and year_re.search(cand) and country_re.search(cand):
                    log_meta_line_arg = cand
                    break
            except Exception:
                continue
        # fallback to first available candidate if none contain both
        if log_meta_line_arg is None and candidates:
            log_meta_line_arg = candidates[0]
        write_plot_comparison_file(
            FASTMODEL,
            DEEPMODEL,
            base_path,
            plot_nfo,
            plot_txt,
            plot_similarity_score,
            explanation,
            score,
            txt_year,
            nfo_year,
            file_type=file_type_arg,
            info_line=info_line_arg,
            txt_country_list=txt_country_list_arg,
            txt_country_keys=txt_country_keys_arg,
            log_meta_line=log_meta_line_arg,
            description_meta_line=description_meta_line if "description_meta_line" in locals() else None,
            used_model=used_model or plot_report_used_model,
            used_instance=used_instance or plot_report_used_instance,
        )

    return score, plot_similarity_score, year_diff, plot_similarity_status, explanation
