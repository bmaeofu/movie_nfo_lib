"""Synchronous LLM service operations. Paths and credentials belong to the service."""

from __future__ import annotations

import os
from typing import Any

from . import llm_chat, llm_router
from .llm_classification import classify_payload


def _models() -> dict:
    endpoints, errors = llm_router._configured(os.environ)
    models = [{"name": ep.model, "ollama": ep.api == "ollama"} for ep in endpoints]
    models.extend({"name": model, "ollama": True}
                  for _, _, model in llm_router._local_models(os.environ))
    chat = llm_chat.Settings.from_env()
    paid = llm_chat.fallback_settings(chat) if chat.enabled() else None
    return {
        "models": models, "error": "; ".join(errors) or None,
        "classification": {
            "decisions": [llm_router._decision_cache_identity(ep) for ep in endpoints
                          if ep.api in llm_router.DECISION_PROTOCOLS],
            "chat": chat.model if chat.enabled() else None,
            "paid": paid.model if paid else None,
            "chunk_size": chat.chunk_size,
        },
    }


def _review(payload: dict) -> dict:
    messages = payload.get("messages")
    if (set(payload) != {"task", "messages"} or not isinstance(messages, list) or not messages
            or any(not isinstance(m, dict) or set(m) != {"role", "content"}
                   or m["role"] not in ("system", "user") or not isinstance(m["content"], str)
                   for m in messages)):
        raise ValueError("Invalid review messages")
    settings = llm_chat.Settings.from_env()
    if not settings.enabled():
        raise RuntimeError("Chat not configured")
    session = llm_chat.ChatSession(settings)
    logs = []
    try:
        answer = session.ask(messages, logs.append)
    except Exception:
        raise RuntimeError("Review request failed") from None
    return {"answer": answer, "model": session.active.model, "logs": logs}


def handle(operation: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Handle a trusted internal API operation; never accept provider config from clients."""
    if not isinstance(payload, dict):
        raise ValueError("Expected an object")
    if operation == "models" and not payload:
        return _models()
    if operation == "budgets" and not payload:
        path = os.environ.get("LLM_BUDGET_DB")
        if not path:
            raise RuntimeError("LLM_BUDGET_DB must be configured on the service")
        return llm_router.budget_status(os.environ, path)
    if operation in ("preflight", "plot"):
        from .llm import handle_plot
        return handle_plot(operation, payload)
    if operation == "classify":
        if payload.get("task") == "review":
            return _review(payload)
        if payload.get("task") == "genre":
            return classify_payload(payload)
    raise ValueError("Invalid operation or request fields")
