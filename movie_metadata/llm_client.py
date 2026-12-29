"""HTTP client for the five operations of the shared LLM service."""

from __future__ import annotations

import os
from typing import Any
from urllib.parse import urlsplit

import requests


def enabled() -> bool:
    return bool(os.environ.get("LLM_SERVICE_URL", "").strip())


def request(operation: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    if operation not in {"preflight", "plot", "classify", "models", "budgets"}:
        raise ValueError("Unknown LLM operation")
    base = os.environ.get("LLM_SERVICE_URL", "").strip().rstrip("/")
    parsed = urlsplit(base)
    if (parsed.scheme not in {"http", "https"} or not parsed.hostname
            or parsed.username is not None or parsed.query or parsed.fragment):
        raise RuntimeError("Invalid LLM_SERVICE_URL")
    url = f"{base}/v1/{operation}"
    try:
        if operation in {"models", "budgets"}:
            response = requests.get(url, timeout=(5, 15), allow_redirects=False)
        else:
            # Classification may include a rolling quota wait. Never automatically
            # repeat a POST: the service may already have consumed provider quota.
            response = requests.post(url, json=payload or {}, timeout=(5, 600), allow_redirects=False)
        if response.status_code != 200:
            raise RuntimeError(f"LLM service {operation}: HTTP {response.status_code}")
        data = response.json()
    except requests.RequestException as exc:
        raise RuntimeError(f"LLM service {operation}: {type(exc).__name__}") from None
    except ValueError:
        raise RuntimeError(f"LLM service {operation}: invalid JSON") from None
    if not isinstance(data, dict):
        raise RuntimeError(f"LLM service {operation}: invalid response")
    return data
