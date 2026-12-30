"""Check availability and warm installed Ollama models for resolved routes."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import requests


_LOG = logging.getLogger(__name__)


class ReadinessError(RuntimeError):
    """Carry only the status and cooldown needed for credential failover."""

    def __init__(self, response: requests.Response):
        self.status = response.status_code
        self.retry_after = response.headers.get('Retry-After') if self.status == 429 else None
        super().__init__(f'Ollama readiness failed (HTTP {self.status})')


def _base_url(value: str) -> str:
    url = urlsplit(value)
    if (url.scheme not in ('http', 'https') or not url.hostname or url.username is not None
            or url.port == 0 or url.query or url.fragment or any(c.isspace() for c in value)):
        raise ValueError('invalid server URL')
    return value.rstrip('/').removesuffix('/v1') + '/v1'


def _model_id(name: str) -> str:
    return name.removesuffix(':latest')


@dataclass(frozen=True)
class Target:
    purpose: str
    server: str
    fallback: bool
    base_url: str = field(repr=False)
    api_key: str = field(repr=False)
    model: str
    num_ctx: int | None
    reasoning: str
    keep_alive: str
    timeout: float
    ready_timeout: float
    load_timeout: float
    max_parallel: int = 1
    queue_timeout: float = 3

    def prepare(self) -> None:
        """Check readiness under the server slot. Only warm installed models."""
        base = self.base_url.removesuffix('/v1')
        headers = {'Authorization': f'Bearer {self.api_key}'} if self.api_key else {}

        def contains_model(route: str) -> bool:
            response = requests.get(base + route, headers=headers, timeout=self.ready_timeout,
                                    allow_redirects=False)
            if response.status_code != 200:
                raise ReadinessError(response)
            models = response.json()['models']
            return any(_model_id(item.get('name') or item.get('model') or '') == _model_id(self.model)
                       for item in models)

        try:
            if contains_model('/api/ps'):
                return
            if not contains_model('/api/tags'):
                raise RuntimeError('model not installed')
            payload = {'model': self.model, 'stream': False, 'keep_alive': self.keep_alive}
            if self.num_ctx is not None:
                payload['options'] = {'num_ctx': self.num_ctx}
            reply = requests.post(base + '/api/generate', headers=headers, json=payload,
                                  timeout=self.load_timeout, allow_redirects=False)
            if reply.status_code != 200 or reply.json().get('done') is not True:
                raise ReadinessError(reply)
            _LOG.info('Ollama loaded purpose=%s server=%s model=%s', self.purpose, self.server, self.model)
        except (requests.RequestException, ValueError, TypeError, KeyError, AttributeError) as exc:
            raise RuntimeError(f'Ollama readiness failed ({type(exc).__name__})') from None
