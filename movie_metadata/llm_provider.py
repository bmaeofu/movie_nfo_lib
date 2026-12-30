"""Explicit endpoints for typed decision protocols and chat completions."""

import json
import math
import time
from dataclasses import dataclass, field
from types import MappingProxyType, SimpleNamespace
from typing import Any, Callable, Mapping
from urllib.parse import urlsplit

import requests
from httpx import InvalidURL
from openai import OpenAI

from .llm_budget import BudgetPool, DailyLimitReached, QuotaExhausted, Reservation


DECISION_QUESTION = (
    "Do the NFO and TXT descriptions refer to the exact same movie? "
    "Consider specific matching characters and plot events, even when the "
    "descriptions differ in language, length, or detail. Shared genre or "
    "setting alone is not sufficient evidence."
)


@dataclass(frozen=True)
class _DecisionProtocol:
    path: str
    input_field: str
    auth: str

    def payload(self, model: str, text: str, questions: Mapping[str, Any]) -> dict[str, Any]:
        if self.input_field == "state":
            questions = {key: _systemone_question(q) for key, q in questions.items()}
        return {"model": model, self.input_field: text, "questions": questions}


def _systemone_question(question: Mapping[str, Any]) -> Mapping[str, Any]:
    """Translate only typed yes/no criteria, without modifying a shared batch."""
    criteria = question.get("criteria")
    if question.get("type") != "noul" or not isinstance(criteria, Mapping):
        return question
    names = {"true_description": "true", "false_description": "false"}
    return {**question, "criteria": {names.get(k, k): v for k, v in criteria.items()}}


# Protocols, not provider or model names. Both return typed answers by question ID.
DECISION_PROTOCOLS = MappingProxyType({
    "decisions": _DecisionProtocol("/decisions", "input", "x-goog-api-key"),
    "systemone": _DecisionProtocol("/systemone", "state", "bearer"),
})


def _usage_tokens(usage: Any) -> int:
    if not isinstance(usage, dict):
        return 0
    total = usage.get("total_tokens")
    if type(total) in (int, float) and math.isfinite(total) and total > 0:
        return int(total)
    incoming, outgoing = usage.get("input_tokens"), usage.get("output_tokens")
    if type(incoming) is int and type(outgoing) is int and min(incoming, outgoing) >= 0:
        return incoming + outgoing
    return 0


def same_movie_questions() -> dict[str, Any]:
    return {"same_movie": {"type": "noul", "instructions": DECISION_QUESTION}}


def same_movie_response(answers: Mapping[str, Any], tokens: int = 0) -> Any:
    """Validate a typed plot result before adapting it to the shared chat parser."""
    answer = answers.get("same_movie")
    score = answer.get("noul") if isinstance(answer, dict) else None
    if (type(score) not in (int, float) or not 0 <= score <= 1
            or not math.isfinite(score) or answer.get("type") != "noul"):
        raise RuntimeError("Invalid Decisions API response")
    return SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(
                content=f"Score: {score}\nExplanation: Decisions API probability; no generated explanation."
            ),
            finish_reason="stop",
        )],
        usage=SimpleNamespace(total_tokens=tokens),
    )


@dataclass
class ConfiguredEndpoint:
    """A configured endpoint with conservative quota accounting."""

    api: str
    base_url: str
    model: str
    api_key: str = field(default="", repr=False)
    credentials: tuple[str, ...] = field(default=(), repr=False, kw_only=True)
    projects: tuple[str, ...] = field(default=(), kw_only=True)
    timeout: float = 30.0
    rpm: int | None = None
    tpm: int | None = None
    rpd: int | None = None
    client: Any = field(default=None, repr=False)
    api_key_1: str = field(default="", repr=False, kw_only=True)
    auth: str = field(default="", kw_only=True)
    role: str = field(default="primary", kw_only=True)
    budget: BudgetPool = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.api in DECISION_PROTOCOLS:
            self.auth = self.auth or DECISION_PROTOCOLS[self.api].auth
            if self.auth not in ("bearer", "x-goog-api-key", "x-api-key"):
                raise ValueError("AUTH must be bearer, x-goog-api-key or x-api-key")
        elif self.auth:
            raise ValueError("AUTH is only supported for typed decision protocols")
        if not self.credentials:
            self.credentials = (self.api_key,)
            if self.api in DECISION_PROTOCOLS and self.api_key_1 and self.api_key_1 != self.api_key:
                self.credentials += (self.api_key_1,)
        elif len(set(self.credentials)) != len(self.credentials):
            raise ValueError("Duplicate credentials")
        provider = self.base_url.rstrip("/")
        if self.api in DECISION_PROTOCOLS:
            path = DECISION_PROTOCOLS[self.api].path
            if urlsplit(provider).path.endswith(path):
                provider = provider.removesuffix(path)
        self.budget = BudgetPool(provider, self.model, self.credentials, projects=self.projects or None,
                                 rpm=self.rpm, tpm=self.tpm, rpd=self.rpd)
        if self.api in ("openai", "ollama"):
            self.client = OpenAI(
                base_url=self.base_url,
                api_key=self.credentials[0],
                timeout=self.timeout,
                max_retries=0,
            )

    def available(self) -> bool:
        return self.budget.available()

    def reserve(self, estimated_tokens: int) -> Reservation:
        return self.budget.acquire(estimated_tokens, wait=False)[1]

    def wait_for_budget(
        self, estimated_tokens: int, *, log: Callable[[str], None] | None = None,
    ) -> Reservation:
        return self.budget.acquire(estimated_tokens, wait=True, log=log)[1]

    def record_tokens(self, event: Reservation, tokens: int) -> None:
        self.budget.record_tokens(event, tokens)

    def release(self, event: Reservation) -> None:
        self.budget.release(event)

    def rate_limited(self, retry_after: str | None, *, index: int = 0,
                     event: Reservation | None = None) -> None:
        self.budget.rate_limited(retry_after, index=index, event=event)

    def _decisions_request(
        self,
        input_text: str,
        questions: Mapping[str, Any],
        *,
        wait: bool,
        attempts: int,
        log: Callable[[str], None] | None = None,
        on_request: Callable[[], None] | None = None,
    ) -> tuple[dict[str, Any], int]:
        protocol = DECISION_PROTOCOLS[self.api]
        body = protocol.payload(self.model, input_text, questions)
        url = self.base_url.rstrip("/")
        if not url.endswith(protocol.path):
            url += protocol.path
        estimated = max(
            1, len(json.dumps(body, ensure_ascii=False)) // 3 + 1000
        )
        # Each credential is tried once. Only standalone callers can request
        # another round after the entire pool has returned 429.
        tries = len(self.budget) if self.projects else max(len(self.budget), int(attempts))
        excluded = frozenset()
        failure = None
        previous = ""
        for attempt in range(tries):
            try:
                index, event = self.budget.acquire(
                    estimated, wait=wait and not self.projects and failure is None and attempt < attempts,
                    log=log, exclude=excluded,
                )
            except QuotaExhausted as exc:
                if failure is not None:
                    raise RuntimeError(failure) from None
                if excluded:
                    raise QuotaExhausted("Decisions API rate-limited (429)") from None
                if isinstance(exc, DailyLimitReached) and log is not None:
                    log("Decisions RPD erschöpft: Tageslimit erreicht, keine Wartezeit")
                raise
            try:
                if attempt and log is not None and len(self.budget) > 1:
                    log(f"{previous}{self.budget.label(index)}: neuer Versuch {attempt + 1}/{tries}")
                if on_request is not None and attempt == 0:
                    on_request()
                key = self.credentials[index]
                headers = {"Authorization": f"Bearer {key}"} if self.auth == "bearer" else {self.auth: key}
                response = requests.post(
                    url, json=body, headers=headers, timeout=self.timeout, allow_redirects=False,
                )
            except requests.RequestException as exc:
                status = None
                error = f"Decisions request failed ({type(exc).__name__})"
                retryable = isinstance(exc, (requests.Timeout, requests.ConnectionError,
                                             requests.exceptions.ChunkedEncodingError))
            except BaseException:
                self.release(event)
                raise
            else:
                status = response.status_code
                if 200 <= status < 300:
                    break
                error = f"Decisions API returned HTTP {status}"
                retryable = status in (401, 403, 408) or 500 <= status < 600
            excluded = excluded | {index}
            if status != 429:
                self.release(event)
                if not retryable or len(excluded) == len(self.budget) or attempt + 1 == tries:
                    raise RuntimeError(error)
                previous = f"{self.budget.label(index)}: {error}; "
                failure = error
                continue

            retry_after = (getattr(response, "headers", None) or {}).get("Retry-After")
            delay = self.budget.rate_limited(retry_after, event=event)
            previous = ""
            if log is not None:
                message = f"{self.budget.label(index)} HTTP 429: Cooldown {delay:.2f} s"
                if len(self.budget) == 1 and attempt + 1 < tries:
                    message += f", neuer Versuch {attempt + 2}/{tries}"
                    if not wait:
                        message += f", Wartezeit {delay + 0.05:.2f} s"
                log(message)
            if len(excluded) == len(self.budget) and failure is not None:
                raise RuntimeError(f"{failure}; remaining credentials rate-limited (429)")
            if attempt + 1 >= tries:
                raise QuotaExhausted("Decisions API rate-limited (429)")
            if len(excluded) == len(self.budget):
                excluded = frozenset()
                if not wait and len(self.budget) == 1:
                    time.sleep(delay + 0.05)

        try:
            payload = response.json()
            if not isinstance(payload, dict):
                raise ValueError("payload is not an object")
            answers = payload.get("answers")
            if not isinstance(answers, dict) or not answers:
                raise ValueError("answers missing")
            tokens = _usage_tokens(payload.get("usage"))
        except (ValueError, TypeError, AttributeError):
            raise RuntimeError("Invalid Decisions API response") from None
        self.record_tokens(event, tokens)
        if log is not None:
            source = "gemeldet" if tokens else "geschätzt"
            log(f"{self.budget.label(index)} Token={tokens or estimated} ({source}), "
                f"lokal übrig: {self.budget.remaining(index)}")
        return answers, tokens

    def decisions_batch(
        self,
        input_text: str,
        questions: Mapping[str, Any],
        *,
        wait: bool = False,
        attempts: int = 1,
        log: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """Return batch answers; optionally log usage, local budget, waits and retries.

        Waiting applies to minute limits and cooldowns, never the daily limit.
        Logs omit credentials, inputs, questions and answers.
        """
        answers, _tokens = self._decisions_request(
            input_text,
            questions,
            wait=wait,
            attempts=attempts,
            log=log,
        )
        return answers

    def decisions(self, prompt: str, *, on_request: Callable[[], None] | None = None) -> Any:
        """Notify once after obtaining quota, just before sending the plot request."""
        answers, tokens = self._decisions_request(
            prompt, same_movie_questions(), wait=False, attempts=1,
            log=print if len(self.budget) > 1 else None,
            on_request=on_request,
        )
        return same_movie_response(answers, tokens)


def load_configured_endpoints(
    env: Mapping[str, str], *, on_error: Callable[[str, str], None] | None = None,
) -> list[ConfiguredEndpoint] | None:
    """Return usable roles in order, or None when no explicit role is configured.

    Report invalid roles independently. Without a reporter, raise only if every
    configured role failed validation.
    """
    names = ("BASE_URL", "MODEL", "API", "API_KEY", "API_KEY_1", "AUTH", "RPM", "TPM", "RPD", "TIMEOUT_SECONDS")

    def load(role: str, prefix: str, values: dict[str, str]) -> ConfiguredEndpoint:
        api = values["API"].lower()
        if api not in DECISION_PROTOCOLS and api not in ("openai", "ollama"):
            protocols = ", ".join(DECISION_PROTOCOLS)
            raise ValueError(f"LLM_DECISION_{prefix}API must be {protocols}, openai or ollama")
        for name in ("BASE_URL", "MODEL"):
            if not values[name]:
                raise ValueError(f"LLM_DECISION_{prefix}{name} is required")
        if api != "ollama" and not values["API_KEY"]:
            raise ValueError(f"LLM_DECISION_{prefix}API_KEY is required")
        try:
            parsed = urlsplit(values["BASE_URL"])
            port = parsed.port
        except ValueError:
            raise ValueError(f"LLM_DECISION_{prefix}BASE_URL is invalid") from None
        if (parsed.scheme not in ("http", "https") or not parsed.hostname or port == 0
                or parsed.username is not None or parsed.query or parsed.fragment
                or any(c.isspace() for c in values["BASE_URL"])):
            raise ValueError(f"LLM_DECISION_{prefix}BASE_URL must be an HTTP(S) URL without credentials or query")
        if api in DECISION_PROTOCOLS and parsed.scheme != "https":
            raise ValueError(f"LLM_DECISION_{prefix}BASE_URL must use HTTPS for Decisions")

        def positive_int(name: str) -> int | None:
            if not values[name]:
                return None
            try:
                value = int(values[name])
            except ValueError as exc:
                raise ValueError(f"LLM_DECISION_{prefix}{name} must be a positive integer") from exc
            if value <= 0:
                raise ValueError(f"LLM_DECISION_{prefix}{name} must be a positive integer")
            return value

        try:
            timeout = float(values["TIMEOUT_SECONDS"] or "30")
        except ValueError as exc:
            raise ValueError(f"LLM_DECISION_{prefix}TIMEOUT_SECONDS must be positive") from exc
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError(f"LLM_DECISION_{prefix}TIMEOUT_SECONDS must be positive")
        rpm, tpm, rpd = positive_int("RPM"), positive_int("TPM"), positive_int("RPD")
        try:
            return ConfiguredEndpoint(
                role=role, api=api, base_url=values["BASE_URL"], model=values["MODEL"],
                api_key=values["API_KEY"] or "ollama", timeout=timeout,
                api_key_1=values["API_KEY_1"] if api in DECISION_PROTOCOLS else "",
                auth=values["AUTH"].lower(), rpm=rpm, tpm=tpm, rpd=rpd,
            )
        except (InvalidURL, ValueError):
            field_name = "AUTH" if values["AUTH"] else "BASE_URL"
            raise ValueError(f"LLM_DECISION_{prefix}{field_name} is invalid") from None

    endpoints = []
    errors = []
    for role, prefix in (("primary", ""), ("fallback", "FALLBACK_")):
        values = {name: (env.get(f"LLM_DECISION_{prefix}{name}") or "").strip() for name in names}
        if not any(values.values()):
            continue
        try:
            endpoints.append(load(role, prefix, values))
        except ValueError as exc:
            errors.append(str(exc))
            if on_error is not None:
                on_error(role, errors[-1])
    if not endpoints and errors and on_error is None:
        raise ValueError("; ".join(errors))
    return endpoints if endpoints or errors else None
