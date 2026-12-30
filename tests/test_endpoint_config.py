"""Endpoint configuration and plot selection without external requests."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from movie_metadata.llm_provider import load_configured_endpoints


def _settings(prefix=""):
    return {
        f"LLM_DECISION_{prefix}API": "decisions",
        f"LLM_DECISION_{prefix}BASE_URL": "https://example.test/v1",
        f"LLM_DECISION_{prefix}MODEL": "gemini-decision-2",
        f"LLM_DECISION_{prefix}API_KEY": "dummy-secret",
    }


@pytest.mark.parametrize("prefix, survivor", [("", "fallback"), ("FALLBACK_", "primary")])
@pytest.mark.parametrize("field, invalid", [
    ("AUTH", "secret"), ("RPM", "secret"), ("TIMEOUT_SECONDS", "secret"),
    ("BASE_URL", "https://[secret"), ("BASE_URL", "https://example.test:secret"),
])
def test_invalid_role_does_not_disable_other_role(prefix, survivor, field, invalid):
    name = f"LLM_DECISION_{prefix}{field}"
    env = {**_settings(), **_settings("FALLBACK_"), name: invalid}
    errors = {}
    endpoint, = load_configured_endpoints(env, on_error=errors.__setitem__)
    assert endpoint.role == survivor
    assert list(errors) == ["fallback" if prefix else "primary"]
    assert name in next(iter(errors.values()))
    assert "secret" not in str(errors)
    endpoint, = load_configured_endpoints(env)
    assert endpoint.role == survivor


def test_missing_invalid_and_fallback_only_are_distinct():
    errors = {}
    assert load_configured_endpoints({}, on_error=errors.__setitem__) is None
    fallback, = load_configured_endpoints(_settings("FALLBACK_"), on_error=errors.__setitem__)
    assert fallback.role == "fallback"
    assert not errors
    env = {"LLM_DECISION_API": "secret", "LLM_DECISION_FALLBACK_MODEL": "secret"}
    assert load_configured_endpoints(env, on_error=errors.__setitem__) == []
    assert list(errors) == ["primary", "fallback"]
    assert "secret" not in str(errors)
    with pytest.raises(ValueError, match="LLM_DECISION_API") as exc:
        load_configured_endpoints(env)
    assert "secret" not in str(exc.value)


@pytest.mark.parametrize("invalid, expected", [("primary", "FALLBACK"), ("fallback", "PREFERRED"), ("both", "LOCAL_PREFERRED")])
def test_fresh_plot_import_keeps_roles_and_reports_invalid_settings(invalid, expected):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLM_", "OLLAMA_", "OPENAI_"))}
    env.update(_settings())
    env.update(_settings("FALLBACK_"))
    env.update(OLLAMA_BASE_URL="http://local.test/v1", OLLAMA_MODEL="spark-x2.5-4b-ctx8k-temp0", PYTHONIOENCODING="utf-8")
    fields = []
    for role, prefix in (("primary", ""), ("fallback", "FALLBACK_")):
        if invalid in (role, "both"):
            fields.append(f"LLM_DECISION_{prefix}RPM")
            env[fields[-1]] = "secret"
    code = """
import sys
from movie_metadata import llm
attempts = []
llm._preflight_failure = lambda key, model, timeout: attempts.append(key)
expected = getattr(llm, sys.argv[1])
assert llm.ensure_llm_preflight(None) == expected
assert attempts == [expected]
if expected == llm.FALLBACK:
    assert llm.CLIENTS[llm.PREFERRED]['disabled']
    assert llm._fallback_candidates(expected) == [llm.LOCAL_PREFERRED]
"""
    result = subprocess.run([sys.executable, "-c", code, expected], env=env, cwd=Path(__file__).resolve().parents[1],
                            capture_output=True, encoding="utf-8")
    assert result.returncode == 0, result.stderr
    for field in fields:
        assert field in result.stdout
    assert "secret" not in result.stdout + result.stderr
