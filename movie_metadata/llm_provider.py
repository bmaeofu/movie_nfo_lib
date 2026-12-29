"""Explicit decision endpoints and the Google Decisions API transport."""

import json
import math
import threading
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Callable, Mapping
from urllib.parse import urlsplit

import requests
from openai import OpenAI


DECISION_QUESTION = (
    "Do the NFO and TXT descriptions refer to the exact same movie? "
    "Consider specific matching characters and plot events, even when the "
    "descriptions differ in language, length, or detail. Shared genre or "
    "setting alone is not sufficient evidence."
)


class _DailyLimitReached(RuntimeError):
    """The rolling 24-hour request allowance is exhausted."""


@dataclass
class ConfiguredEndpoint:
    """A configured endpoint with process-local, conservative quota accounting."""

    api: str
    base_url: str
    model: str
    api_key: str = field(repr=False)
    timeout: float = 30.0
    rpm: int | None = None
    tpm: int | None = None
    rpd: int | None = None
    client: Any = field(default=None, repr=False)
    _events: list[list[float]] = field(default_factory=list, repr=False)
    _cooldown_until: float = field(default=0.0, repr=False)
    _lock: Any = field(default_factory=threading.RLock, repr=False)

    def __post_init__(self) -> None:
        if self.api in ("openai", "ollama"):
            self.client = OpenAI(
                base_url=self.base_url,
                api_key=self.api_key,
                timeout=self.timeout,
                max_retries=0,
            )

    def available(self) -> bool:
        with self._lock:
            return time.monotonic() >= self._cooldown_until

    def reserve(self, estimated_tokens: int) -> list[float]:
        now = time.monotonic()
        with self._lock:
            self._events[:] = [event for event in self._events if now - event[0] < 86400]
            recent = [event for event in self._events if now - event[0] < 60]
            if now < self._cooldown_until:
                raise RuntimeError("Endpoint is temporarily rate-limited")
            if self.rpd is not None and len(self._events) >= self.rpd:
                raise _DailyLimitReached("Endpoint's process-local daily request limit reached")
            if self.rpm is not None and len(recent) >= self.rpm:
                raise RuntimeError("Endpoint's process-local request-per-minute limit reached")
            if self.tpm is not None and sum(event[1] for event in recent) + estimated_tokens > self.tpm:
                raise RuntimeError("Endpoint's process-local token-per-minute limit reached")
            event = [now, float(estimated_tokens)]
            self._events.append(event)
            return event

    def record_tokens(self, event: list[float], tokens: int) -> None:
        if tokens > 0:
            with self._lock:
                event[1] = float(tokens)

    def release(self, event: list[float]) -> None:
        """Drop a reservation that never consumed provider quota."""
        with self._lock:
            try:
                self._events.remove(event)
            except ValueError:
                pass

    def _remaining_budget(self) -> str:
        """Snapshot rolling usage, including in-flight reservations."""
        with self._lock:
            now = time.monotonic()
            minute = day = tokens = 0
            for timestamp, cost in self._events:
                age = now - timestamp
                if age < 86400:
                    day += 1
                if age < 60:
                    minute += 1
                    tokens += int(cost)

        def left(limit: int | None, used: int) -> str:
            return "unbegrenzt" if limit is None else str(max(0, limit - used))

        return f"RPM={left(self.rpm, minute)} TPM={left(self.tpm, tokens)} RPD={left(self.rpd, day)}"

    def wait_for_budget(
        self, estimated_tokens: int, *, log: Callable[[str], None] | None = None,
    ) -> list[float]:
        """Reserve budget and optionally log each change in the reason for waiting."""
        last_reason = None
        while True:
            with self._lock:
                now = time.monotonic()
                self._events[:] = [
                    event for event in self._events if now - event[0] < 86400
                ]
                if self.rpd is not None and len(self._events) >= self.rpd:
                    raise _DailyLimitReached(
                        "Endpoint's process-local daily request limit reached"
                    )
                if now < self._cooldown_until:
                    reason = "HTTP 429 Cooldown"
                    poll_after = expected = self._cooldown_until - now
                else:
                    recent = [
                        event for event in self._events if now - event[0] < 60
                    ]
                    tokens = max(1, int(estimated_tokens))
                    if self.tpm is not None:
                        tokens = min(tokens, self.tpm)
                    excess = 0.0
                    if self.rpm is not None and len(recent) >= self.rpm:
                        reason = "RPM"
                    else:
                        if self.tpm is not None:
                            excess = sum(event[1] for event in recent) + tokens - self.tpm
                        if excess <= 0:
                            event = [now, float(tokens)]
                            self._events.append(event)
                            return event
                        reason = "TPM"
                    poll_after = expected = 60.0 - (now - recent[0][0])
                    if log is not None and excess > 0 and last_reason != reason:
                        # Estimate all expirations needed, but poll at the first one.
                        for timestamp, cost in recent:
                            excess -= cost
                            if excess <= 0:
                                expected = 60.0 - (now - timestamp)
                                break
            if log is not None and reason != last_reason:
                log(f"Decisions {reason}: Wartezeit {max(0.2, expected):.2f} s")
                last_reason = reason
            time.sleep(max(0.2, min(poll_after, 5.0)))

    @staticmethod
    def _retry_after_seconds(retry_after: str | None) -> float:
        try:
            delay = max(1.0, float(retry_after or 60))
            if not math.isfinite(delay):
                delay = 60.0
        except (TypeError, ValueError):
            delay = 60.0
        return delay

    def rate_limited(self, retry_after: str | None) -> None:
        delay = self._retry_after_seconds(retry_after)
        with self._lock:
            self._cooldown_until = max(self._cooldown_until, time.monotonic() + delay)

    def _decisions_request(
        self,
        input_text: str,
        questions: Mapping[str, Any],
        *,
        wait: bool,
        attempts: int,
        log: Callable[[str], None] | None = None,
    ) -> tuple[dict[str, Any], int]:
        body = {"model": self.model, "input": input_text, "questions": questions}
        url = self.base_url.rstrip("/")
        if not url.endswith("/decisions"):
            url += "/decisions"
        headers = {"x-goog-api-key": self.api_key}
        estimated = max(
            1, len(json.dumps(body, ensure_ascii=False)) // 3 + 1000
        )
        tries = max(1, int(attempts))
        for attempt in range(tries):
            try:
                event = (
                    self.wait_for_budget(estimated, log=log)
                    if wait
                    else self.reserve(estimated)
                )
            except _DailyLimitReached:
                if log is not None:
                    log("Decisions RPD erschöpft: Tageslimit erreicht, keine Wartezeit")
                raise
            try:
                response = requests.post(
                    url,
                    json=body,
                    headers=headers,
                    timeout=self.timeout,
                )
            except requests.RequestException as exc:
                self.release(event)
                raise RuntimeError(
                    f"Decisions request failed ({type(exc).__name__})"
                ) from None
            response_headers = getattr(response, "headers", None) or {}
            try:
                retry_after = response_headers.get("Retry-After")
            except AttributeError:
                retry_after = None
            if response.status_code == 429:
                self.release(event)
                self.rate_limited(retry_after)
                delay = self._retry_after_seconds(retry_after)
                if attempt + 1 >= tries:
                    if log is not None:
                        log(f"Decisions HTTP 429: Cooldown {delay:.2f} s, kein weiterer Versuch")
                    raise RuntimeError("Decisions API rate limited (429)")
                if log is not None:
                    retry = f"Decisions HTTP 429: neuer Versuch {attempt + 2}/{tries}"
                    log(retry if wait else f"{retry}, Wartezeit {delay + 0.05:.2f} s")
                if not wait:
                    time.sleep(delay + 0.05)
                continue
            if response.status_code >= 400:
                self.release(event)
                raise RuntimeError(
                    f"Decisions API returned HTTP {response.status_code}"
                )
            try:
                payload = response.json()
                if not isinstance(payload, dict):
                    raise ValueError("payload is not an object")
                answers = payload.get("answers")
                if not isinstance(answers, dict) or not answers:
                    raise ValueError("answers missing")
                usage = payload.get("usage")
                tokens = 0
                if isinstance(usage, dict):
                    raw_tokens = usage.get("total_tokens", 0)
                    if (
                        isinstance(raw_tokens, (int, float))
                        and not isinstance(raw_tokens, bool)
                        and math.isfinite(raw_tokens)
                        and raw_tokens > 0
                    ):
                        tokens = int(raw_tokens)
            except (ValueError, TypeError, AttributeError) as exc:
                raise RuntimeError("Invalid Decisions API response") from exc
            self.record_tokens(event, tokens)
            if log is not None:
                source = "gemeldet" if tokens else "geschätzt"
                log(f"Decisions Token={tokens or estimated} ({source}), lokal übrig: {self._remaining_budget()}")
            return answers, tokens
        raise RuntimeError("Decisions request failed")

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

    def decisions(self, prompt: str) -> Any:
        answers, tokens = self._decisions_request(
            prompt,
            {
                "same_movie": {
                    "type": "noul",
                    "instructions": DECISION_QUESTION,
                }
            },
            wait=False,
            attempts=1,
        )
        try:
            answer = answers["same_movie"]
            if not isinstance(answer, dict):
                raise ValueError("invalid answer")
            score = answer["noul"]
            if (
                answer.get("type") != "noul"
                or isinstance(score, bool)
                or not isinstance(score, (int, float))
            ):
                raise ValueError("invalid answer")
            if not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("probability out of range")
        except (ValueError, TypeError, KeyError) as exc:
            raise RuntimeError("Invalid Decisions API response") from exc
        return SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(
                    content=f"Score: {score}\nExplanation: Decisions API probability; no generated explanation."
                ),
                finish_reason="stop",
            )],
            usage=SimpleNamespace(total_tokens=tokens),
        )


def load_configured_endpoints(env: Mapping[str, str]) -> list[ConfiguredEndpoint] | None:
    """Load explicit endpoints, or return None for the legacy Ollama configuration."""
    names = ("BASE_URL", "MODEL", "API", "API_KEY", "RPM", "TPM", "RPD", "TIMEOUT_SECONDS")
    if not any(env.get(f"LLM_DECISION_{prefix}{name}") for prefix in ("", "FALLBACK_") for name in names):
        return None

    def load(prefix: str, required: bool) -> ConfiguredEndpoint | None:
        values = {name: (env.get(f"LLM_DECISION_{prefix}{name}") or "").strip() for name in names}
        if not any(values.values()) and not required:
            return None
        api = values["API"].lower()
        if api not in ("decisions", "openai", "ollama"):
            raise ValueError(f"LLM_DECISION_{prefix}API must be decisions, openai or ollama")
        for name in ("BASE_URL", "MODEL"):
            if not values[name]:
                raise ValueError(f"LLM_DECISION_{prefix}{name} is required")
        if api != "ollama" and not values["API_KEY"]:
            raise ValueError(f"LLM_DECISION_{prefix}API_KEY is required")
        parsed = urlsplit(values["BASE_URL"])
        if parsed.scheme not in ("http", "https") or not parsed.netloc or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError(f"LLM_DECISION_{prefix}BASE_URL must be an HTTP(S) URL without credentials or query")
        if api == "decisions" and parsed.scheme != "https":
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
        return ConfiguredEndpoint(
            api=api, base_url=values["BASE_URL"], model=values["MODEL"],
            api_key=values["API_KEY"] or "ollama", timeout=timeout,
            rpm=positive_int("RPM"), tpm=positive_int("TPM"), rpd=positive_int("RPD"),
        )

    primary = load("", True)
    fallback = load("FALLBACK_", False)
    assert primary is not None
    return [primary] + ([fallback] if fallback is not None else [])
