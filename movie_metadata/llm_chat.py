"""Chat model selection, request pacing and budgeted OpenAI/Ollama transport."""

from __future__ import annotations

import json
import math
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from .llm_budget import BudgetPool, DailyLimitReached

USER_AGENT = "movie-metadata/llm-chat"
TRANSIENT_STATUS = frozenset({429, 500, 502, 503, 504})
RETRY_DELAY_SECONDS = 2.0
QUOTA_HINTS = ("quota", "billing", "rate-limits")


@dataclass
class Settings:
    """One chat endpoint, including its own credentials and limits."""

    api: str = "openai"
    base_url: str = field(default="", repr=False)
    model: str = ""
    api_key: str = field(default="", repr=False)
    num_ctx: int | None = None
    reasoning: str = ""
    timeout: float = 15.0
    slow_timeout: float = 45.0
    result_chars: int = 4000
    rpm: int = 10
    chunk_size: int = 20
    tpm: int | None = None
    rpd: int | None = None
    budget: BudgetPool = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.budget = BudgetPool(self.base_url, self.model, (self.api_key,),
                                 rpm=self.rpm if self.rpm > 0 else None,
                                 tpm=self.tpm, rpd=self.rpd)

    def enabled(self) -> bool:
        return bool(self.base_url.strip() and self.model.strip())

    def fallback_ready(self) -> bool:
        return self.enabled() and bool(self.api_key.strip())

    @classmethod
    def for_paid(cls, env: Mapping[str, str] | None = None) -> Settings:
        """Inherit tuning, never the chat endpoint, model or credentials."""
        source = os.environ if env is None else env
        values = {}
        for name in ("API", "BASE_URL", "MODEL", "API_KEY", "NUM_CTX", "REASONING_EFFORT",
                     "RESULT_CHARS", "RPM", "TPM", "RPD", "CHUNK_SIZE", "TIMEOUT_SECONDS",
                     "SLOW_TIMEOUT_SECONDS"):
            value = source.get(f"LLM_CHAT_PAID_{name}", "").strip()
            if not value and name not in ("API", "BASE_URL", "MODEL", "API_KEY"):
                value = source.get(f"LLM_CHAT_{name}", "")
            values[name] = value
        return cls.from_env(values, prefix="")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None, prefix: str = "LLM_CHAT_") -> Settings:
        source = os.environ if env is None else env

        def text(name: str) -> str:
            return (source.get(prefix + name) or "").strip()

        def number(name: str, default: float) -> float:
            try:
                value = float(text(name))
            except ValueError:
                return default
            return value if math.isfinite(value) else default

        def limit(name: str) -> int | None:
            value = int(number(name, 0))
            return value if value > 0 else None

        return cls(
            api=(text("API") or "openai").lower(), base_url=text("BASE_URL"),
            model=text("MODEL"), api_key=text("API_KEY"), num_ctx=limit("NUM_CTX"),
            reasoning=text("REASONING_EFFORT").lower(), timeout=number("TIMEOUT_SECONDS", 15),
            slow_timeout=number("SLOW_TIMEOUT_SECONDS", 45), result_chars=int(number("RESULT_CHARS", 4000)),
            rpm=int(number("RPM", 10)), tpm=limit("TPM"), rpd=limit("RPD"),
            chunk_size=max(1, min(50, int(number("CHUNK_SIZE", 20)))),
        )


def _paid_skip_reason(chat: Settings, paid: Settings) -> str:
    if not paid.fallback_ready():
        return "requires LLM_CHAT_PAID_BASE_URL, LLM_CHAT_PAID_MODEL and LLM_CHAT_PAID_API_KEY"
    if paid.model == chat.model:
        return f"same model as chat: {chat.model}"
    return ""


def fallback_settings(settings: Settings, env: Mapping[str, str] | None = None) -> Settings | None:
    paid = Settings.for_paid(env)
    return None if _paid_skip_reason(settings, paid) else paid


def describe_paid_fallback(log: Callable[[str], None], env: Mapping[str, str] | None = None) -> Settings:
    settings = Settings.for_paid(env)
    reason = _paid_skip_reason(Settings.from_env(env), settings)
    if reason:
        log(f"LLM PAID SELECTION: disabled ({reason})")
    else:
        log(f"LLM PAID SELECTION: {settings.model} — configured, standby only")
    return settings


def _request_interval(settings: Settings) -> float:
    return 60.0 / settings.rpm if settings.rpm > 0 else 0.0


def _pace(interval: float, last_request: float) -> float:
    if interval > 0 and last_request:
        wait = interval - (time.monotonic() - last_request)
        if wait > 0:
            time.sleep(wait)
    return time.monotonic()


def _endpoint_base(settings: Settings) -> str:
    base = settings.base_url.rstrip("/")
    if settings.api == "ollama":
        return base.removesuffix("/v1")
    return base + "/v1" if base.count("/") <= 2 else base


class RequestError(RuntimeError):
    """Keep provider details for quota detection, never in the log message."""

    def __init__(self, status: int, detail: str, retry_after: str | None = None) -> None:
        super().__init__(f"HTTP {status}")
        self.status = status
        self.detail = detail
        self.retry_after = retry_after


def _http_post(url: str, payload: dict[str, Any], headers: dict[str, str],
               timeout: float) -> tuple[int, str]:
    request = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), method="POST",
                                     headers={"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        with exc:
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            raise RequestError(exc.code, exc.read().decode("utf-8", "replace"), retry_after) from None
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, TimeoutError):
            raise TimeoutError from None
        raise


def _tokens(data: dict[str, Any], ollama: bool, estimate: int) -> int:
    usage = data if ollama else data.get("usage")
    if not isinstance(usage, dict):
        return estimate
    total = usage.get("total_tokens")
    if type(total) is int and total > 0:
        return total
    names = ("prompt_eval_count", "eval_count") if ollama else ("prompt_tokens", "completion_tokens")
    incoming, outgoing = (usage.get(name) for name in names)
    if type(incoming) is int and type(outgoing) is int and min(incoming, outgoing) >= 0:
        return incoming + outgoing or estimate
    return estimate


def _ask(settings: Settings, messages: Sequence[dict[str, str]]) -> str:
    """One turn; each timeout or optional-field retry reserves independently."""
    headers = {"User-Agent": USER_AGENT}
    if settings.api_key:
        headers["Authorization"] = f"Bearer {settings.api_key}"
    ollama = settings.api == "ollama"
    url = _endpoint_base(settings) + ("/api/chat" if ollama else "/chat/completions")
    payload: dict[str, Any] = {"model": settings.model, "messages": messages}
    if ollama:
        payload.update(stream=False, options={"temperature": 0})
        if settings.num_ctx:
            payload["options"]["num_ctx"] = settings.num_ctx
        if settings.reasoning:
            payload["think"] = settings.reasoning != "none"
    else:
        payload["temperature"] = 0
        if settings.reasoning:
            payload["reasoning_effort"] = settings.reasoning

    prompt_chars = sum(len(item["content"]) for item in messages)
    estimate = max(1, (prompt_chars + settings.result_chars) // 3)
    timeout = settings.timeout
    budget = settings.budget
    while True:
        try:
            _, event = budget.acquire(estimate, wait=True)
        except DailyLimitReached as exc:
            raise RequestError(429, "daily quota exhausted") from exc
        try:
            status, body = _http_post(url, payload, headers, timeout)
            if not 200 <= status < 300:
                raise RequestError(status, body)
            data = json.loads(body)
            message = data["message"] if ollama else data["choices"][0]["message"]
            if not isinstance(message, dict):
                raise ValueError("Invalid chat response message")
            content = str(message.get("content") or "")
        except RequestError as exc:
            if exc.status == 429:
                budget.rate_limited(exc.retry_after, event=event)
            else:
                budget.release(event)
            if exc.status == 400 and "reasoning_effort" in payload:
                # Some OpenAI-compatible endpoints reject the optional field.
                payload = {k: v for k, v in payload.items() if k != "reasoning_effort"}
                timeout = settings.timeout
                continue
            if settings.api_key:
                exc.detail = exc.detail.replace(settings.api_key, "[redacted]")
            exc.detail = exc.detail[:300]
            raise
        except TimeoutError:
            budget.release(event)
            if timeout >= settings.slow_timeout:
                raise
            timeout = settings.slow_timeout
            continue
        except BaseException:
            # Even interruption must not leave a phantom in-flight request.
            budget.release(event)
            raise
        used = _tokens(data, ollama, max(1, (prompt_chars + len(content)) // 3))
        budget.record_tokens(event, used)
        return content


class ChatSession:
    """Pace successive turns, retry transient failures once and use eligible paid fallback."""

    def __init__(self, settings: Settings):
        self.primary = self.active = settings
        self.paid = fallback_settings(settings)
        self._last_request: dict[str, float] = {}
        self._exhausted: set[str] = set()

    def ask(self, messages: Sequence[dict[str, str]], log: Callable[[str], None]) -> str:
        for settings in (self.primary, self.paid):
            if settings is None or settings.model in self._exhausted:
                continue
            self.active = settings
            if settings is self.paid:
                log(f"FALLBACK: {settings.model}")
            interval = _request_interval(settings)
            for attempt in range(2):
                self._last_request[settings.model] = _pace(interval, self._last_request.get(settings.model, 0))
                try:
                    return _ask(settings, messages)
                except RequestError as exc:
                    if exc.status == 429 and any(hint in exc.detail.lower() for hint in QUOTA_HINTS):
                        self._exhausted.add(settings.model)
                    elif not attempt and exc.status in TRANSIENT_STATUS and settings is self.primary:
                        log(f"RETRY: {exc}")
                        time.sleep(max(RETRY_DELAY_SECONDS, interval))
                        continue
                    elif not attempt:
                        raise
                    if settings is self.paid or not self.paid:
                        raise
                    break
        raise RequestError(429, "quota exhausted")
