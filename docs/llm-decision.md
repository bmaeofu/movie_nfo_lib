# Plot comparison endpoints

## Internal LLM service

Set only `LLM_SERVICE_URL=http://llm-service:8643` on a networked Avior-Dedup
client. Configure provider URLs, models, keys and limits on the service instead.
When this URL is set, a failed service request never falls back to local
provider credentials. Keep this internal API on a trusted network: requests
contain descriptions and classification context, and can incur charges.

The calling library discovers opaque route IDs via `GET /v1/tasks`. It builds
preflight probes, model-specific prompts and decision questions and interprets
`POST /v1/decisions` and `POST /v1/chat/completions` replies. A low plot score
is a result. Only unresolved genre items advance to another model. Thresholds,
files and caches stay in the application. The gateway handles credentials,
technical retries and parameter limits. When it refuses a decision because the
quota is empty (HTTP 429), the client sends the same request again every
10 seconds and logs `LLM QUOTA:` once. After 2 minutes the next model answers,
and that route gets no further wait until one of its requests succeeds. The
wait also applies to preflight. Other errors and chat requests are not
repeated. `GET /v1/models` and `GET /v1/budgets`
do not start inference.

Upgrade the gateway before clients. For each plot chat step, `/v1/tasks`
supplies the initial `max_tokens` and the `max_output_tokens` ceiling.
A null start uses the provider default. Without a ceiling the route makes
one attempt at its configured start or the provider default.
A truncated answer can retry only up to the route ceiling.
Typed decisions do not request generated tokens. `RunConfig.max_tokens_deep`
controls direct providers only.

Set `LLM_BUDGET_DB=/state/budgets.sqlite` before service startup. Mount a local
persistent directory there, shared by workers on the same host. A transaction
reserves requests and estimated tokens before each call. Success reconciles
reported usage, failure releases the reservation and HTTP 429 records a shared
cooldown. Abandoned reservations expire with their rolling windows. The ledger
stores hashed endpoint/model/project identities, timestamps and counts, not raw
keys or prompts. Keys in one project share quotas. The displayed limits are
local estimates, not account balances.

## Standalone mode

Without a service URL the library can still call providers directly. Without a
ledger path the standalone counters remain process-local. Keep API keys in the
deployment's secret store. A cloud endpoint receives both plot descriptions.

With no `LLM_DECISION_*` variables, existing `OLLAMA_*` settings and the
existing Ollama selection and fallback remain unchanged. With explicit
decision configuration, the explicit endpoint is primary; the local `OLLAMA_*`
instances configured in `OLLAMA_BASE_URL`/`OLLAMA_MODEL` and
`OLLAMA_BASE_URL_FALLBACK`/`OLLAMA_MODEL_FALLBACK` remain the fallback chain
(`PREFERRED -> FALLBACK -> LOCAL_PREFERRED -> LOCAL_FALLBACK`). Primary and
optional fallback can each use `decisions`, `systemone`, `openai` (OpenAI-compatible chat
completions) or `ollama`. No cloud endpoint is added automatically. Both
explicit models must be configured explicitly.

Primary and fallback are validated separately. A broken or absent endpoint
does not disable its sibling. Preflight reports the skipped role and reason;
if only the fallback is usable it keeps its fallback identity. A consumer can
pass `on_error(role, reason)` to `load_configured_endpoints` to report validation
errors without raising when all explicit endpoints are invalid.

Choose the protocol independently of the provider, hostname and model ID.
For typed decisions, configure an HTTPS base URL ending in the API version
or include the final route. The route is appended only when missing.

| API | Route | Text field | Default authentication |
| --- | --- | --- | --- |
| `decisions` | `/decisions` | `input` | `x-goog-api-key` |
| `systemone` | `/systemone` | `state` | `Authorization: Bearer …` |

For compatible gateways, override the header with `LLM_DECISION_AUTH` or
`LLM_DECISION_FALLBACK_AUTH` (`bearer`, `x-api-key` or `x-goog-api-key`).
Both protocols accept named questions and return `answers`. For SystemOne,
the client translates yes/no criteria to `true` and `false` and accounts for
`usage.input_tokens + usage.output_tokens` when no total is provided.

Example (values and limits are examples, not provider guarantees):

```text
LLM_DECISION_API=decisions
LLM_DECISION_BASE_URL=https://generativelanguage.googleapis.com/v1beta
LLM_DECISION_MODEL=gemini-decision-2
LLM_DECISION_API_KEY=<secret>
LLM_DECISION_API_KEY_1=<optional-secret-from-independent-project>
LLM_DECISION_RPM=200
LLM_DECISION_TPM=50000
LLM_DECISION_RPD=10000
LLM_DECISION_TIMEOUT_SECONDS=30

LLM_DECISION_FALLBACK_API=decisions
LLM_DECISION_FALLBACK_BASE_URL=https://generativelanguage.googleapis.com/v1beta
LLM_DECISION_FALLBACK_MODEL=gemini-decision-1
LLM_DECISION_FALLBACK_API_KEY=<secret>
LLM_DECISION_FALLBACK_API_KEY_1=<optional-secret-from-independent-project>
LLM_DECISION_FALLBACK_RPM=200
LLM_DECISION_FALLBACK_TPM=50000
LLM_DECISION_FALLBACK_RPD=10000
LLM_DECISION_FALLBACK_TIMEOUT_SECONDS=30
```

`API`, `BASE_URL`, `MODEL`, and, for cloud endpoints, `API_KEY` are required.
`TIMEOUT_SECONDS` defaults to 30. Limits are optional positive integers.
For OpenAI-compatible Gemini, use `API=openai` and the provider's `/v1beta/openai/`
base URL. Other chat models need an explicit prompt mapping in
[`llm_prompts.json`](../movie_metadata/llm_prompts.json). Decisions uses its own
typed yes/no question instead of a text-generation prompt.

Decisions returns the estimated probability that both descriptions refer to
the same film. It is used directly as the existing 0–1 plot score, without a
generated explanation. Existing thresholds remain unchanged but are **not
calibrated for this model**. Previously stored NFO scores can still be reused
by the normal NFO cache; switching models does not automatically invalidate
them.

Programmatic callers that need arbitrary Decisions questions can use
`ConfiguredEndpoint.decisions_batch(input_text, questions, wait=False,
attempts=1, log=None)`. It posts the given `input` and `questions` and returns the
validated `answers` object. `wait=True` waits for process-local RPM/TPM capacity
and cooldowns. An exhausted rolling daily budget (RPD) raises `RuntimeError`
without waiting, even with `wait=True`.
`attempts > 1` retries 429 responses using `Retry-After`. Failed attempts
release their local reservation, and successful responses adjust it to the
reported `usage.total_tokens`. `ConfiguredEndpoint.decisions(prompt)` remains the
single-question wrapper used for plot similarity.

Pass a callback such as `log=print` to see the reported token count or, when
usage is missing, the request estimate. Each success includes remaining local
RPM, TPM and RPD, including outstanding reservations. `unbegrenzt` means no
local limit was configured. When waiting, the callback reports the reason and
expected delay once per change of reason, not at every quota check. It also
reports HTTP 429 retries, cooldowns and daily exhaustion. Messages omit API
keys, prompts, questions and answers. Without a callback the batch stays silent.

Each Decisions model can use a second key from a project with an independent
quota. Set `API_KEY_1` under the corresponding prefix. A missing, empty or
identical second key keeps single-key behavior. Both keys use the same configured
limits **per key**, including preflight requests. Selection favors the least
loaded eligible key and rotates ties. For 401, 403, 408, 5xx, connection errors
and timeouts, an available second key gets one attempt before model fallback.
An invalid request (400) is not repeated with another key. A 429 tries the other available key
immediately; waiting batches resume at the earliest available budget. Daily
exhaustion of both keys does not cause a 24-hour wait. Diagnostics identify
credentials by number only. Other API types do not use the second key.

When neither key can serve a non-waiting request, the remaining fallback chain
is tried. A 429 temporarily cools down only that key, using `Retry-After`
seconds when supplied, otherwise 60 seconds. By default, selection stays on
the successful fallback for the rest of the run. The local RPM/TPM/RPD
accounting is per provider, model and key, with rolling minute and 24-hour
windows. Processes using the same ledger see each other's reservations. The
service cannot count calls made outside its ledger. Provider responses
remain authoritative; separate keys can share a quota. Free-tier availability,
limits and billing depend on the provider and account.

Preflight validates configuration and prompts and checks that a model is
functional before processing:

- Legacy/local Ollama candidates are checked via their `/models` endpoint
  (and a tiny completion when no model list is returned).
- A typed decision endpoint receives one authenticated POST to its protocol route
  with the fixed input `"preflight"` and the typed same-movie question; this
  verifies HTTP access, API key and response shape. It consumes one provider
  request and one local budget event; no plot descriptions are sent.
- An explicit `openai` or `ollama` endpoint receives a minimal 1-token
  completion ping.

The first functional candidate in the chain is pinned for the run. If the
primary fails, the configured decision fallback is checked next. Only if
neither is available are the local Ollama primary and fallback tried. If none works,
`ensure_llm_preflight()` raises `RuntimeError` and the caller aborts before
processing. Callers must still enable plot similarity and call
`ensure_llm_preflight()` before processing.

`LLM PREFLIGHT:` lines on stdout show the candidate order, each check or
skip, and the first successful model or the reason for aborting. For example,
a failed `Primary (decisions, gemini-decision-2)` with `HTTP 503` followed by
`OK: Fallback (systemone, second-model)` selects the SystemOne fallback.
`Lokal Primary` and `Lokal Fallback` identify the `OLLAMA_*` settings.
Candidates after the winner are not probed. Repeated preflight for the same
run and model reports the existing choice without another request. These
lines require no debug flag and omit URLs, credentials and response bodies.

## Independent Decisions quotas

Set `LLM_DECISION_INDEPENDENT_QUOTAS=1` only if the two explicit Decisions
endpoints have independent quotas. `true`, `yes` and `on` also work, regardless
of case. The switch has no effect if either endpoint is missing or uses another
API. It does not create quota or change the configured limits.

Each uncached comparison starts with the first endpoint that passed preflight.
A runtime failure does not change that selection. After a successful primary
preflight, the primary gets the next comparison even if the previous one needed
the fallback. Endpoints that failed preflight stay excluded. A valid probability,
including zero, ends the request. The secondary never receives a comparison
just because the primary is busy. Local Ollama is tried only after both
Decisions endpoints fail or are unavailable.

An ordered scanner can use `plot_comparison_scope(on_fallback, before_write)`
per recording. `on_fallback` fires when a primary request has failed or lacked
capacity and the secondary has reserved quota to send the request. The scanner
can then start another recording on the primary. Requests to the same endpoint
remain serial. Concurrent identical comparisons share a result; cache hits do
not trigger `on_fallback`. `comparison_client_key()` returns the actual client
for the comparison, including on cache hits, rather than the run selection.
The library calls `before_plot_write()` before opening a `.plot.txt` report.
Call it before other recording writes to use the same ordering barrier. It
does nothing outside the scope.

## Comparing existing reports

From a checkout with the configured consumer environment and the data mounted,
run the following explicitly; this sends the selected plot pairs to the
configured provider:

```text
python tools/compare_decision_scores.py --cases <report-directory> --limit 20 --seed 42
```

The sample is reproducible and includes only reports with both usable texts and
a saved score. It reports score differences and changed threshold decisions.
Saved scores are not ground-truth labels; representative labelled same-film
and different-film pairs are needed to measure accuracy and tune thresholds.
