# Agent Instructions & Project Rules (movie_nfo_lib)

## 1. Rolle

- Zentrale Python-Library (`movie_metadata`), geteilt zwischen den Konsumenten `add_rating-ui`, `add_rating`, `movie-scraper-ui` und weiteren.
- Install in applications via `pip install movie-metadata @ git+https://…@<tag>` (privates Git-Repo, Build-Arg `GIT_TOKEN`).
- Releases: Ein Tag `vX.Y.Z` löst `.github/workflows/release-library-ref-bumps.yml` aus, das in den Consumer-Repos `ARG MOVIE_NFO_LIB_REF` per PR aktualisiert. Ablauf, Credentials und das Hinzufügen weiterer Consumer stehen in `docs/release-bumper.md`.
- Importe aus dieser Library bleiben hier; Konsumenten kopieren keinen Library-Code. Verhaltens-Änderungen wirken auf ALLE Konsumenten und müssen mit dem Besitzer abgestimmt werden.
- Module: `config.py` (RunConfig), `text_utils.py`, `metadata.py`, `apis.py`, `llm.py`, `nfo_xml.py`, `candidates.py`, `suffixes.py`, `moves.py`. `nfo_template.nfo` als Paket-Daten für die NFO-Erstellung.
- Dateiendungen: `movie_metadata/suffixes.py` ist die **einzige** Definition aller Video- und Sibling-Suffixe (`ALL_SUFFIXES`, `VIDEO_SUFFIXES`, `STRIP_EXTENSIONS`, `match_suffix()`, `strip_to_stem()`). Die Medialibrary nutzt `.mkv` (Avior-go) und externe `.mp4`; deren Sidecars werden über `ALL_SUFFIXES` verarbeitet. Recording-Drive-Formate (`.ts`, `.mpg`) und Audio (`.mp2`, wie `.ac3`) sind keine Medialibrary-Suffixe. `ALL_SUFFIXES` ist deterministisch längste-zuerst sortiert (z. B. `.mkv.INFO.log` vor `.log`, `.plot.txt` vor `.txt`); diese Reihenfolge ist für Greedy-Matching Pflicht. Konsumenten (Dedup, Searchmove, Move Transcoded, Add Rating, Scraper) importieren ausschließlich diese Tabellen und definieren keine eigenen Kopien oder YAML-Listen.
- Movie-Moves: `movie_metadata/moves.py` ist die **einzige** Implementierung für Medialibrary-Movie-Moves (`safe_move_file()`, `safe_move_dir()`, `find_related_files()`, `move_set()`, `move_set_atomic()`, `list_directories()`, `move_recordings()`, `save_last_move()`, `undo_last_move()`). Konsumenten (Dedup, Searchmove, Move Transcoded, DVBviewer_timer) nutzen diese Funktionen statt eigener `shutil.move`/`os.rename`-Pfade. Verzeichnis-Permissions werden als optionaler Callback `copy_dir_permissions` übergeben, damit die Library nicht von `avior_dedup` abhängt. Kein Overwrite; Copy-Fallback nur bei bestätigtem Cross-Device-Rename-Fehler (`EXDEV`/Windows `ERROR_NOT_SAME_DEVICE`), Größenverifikation, Rollback bei Verify-Fehler. Bewusst ausgenommen: `move_transcoded/cleanup.py` (injiziertes `MemFs` Merge/Collapse), `add_rating/scanner.py::_rename_cleaned_sibling_set` (In-Place-NFO-Cleanup), State-/Config-/Plan-Dateien sowie DVBviewer-Pool-Wartung (`maintenance.py::move_to_archive`, `tools/consolidate_series_dirs.py`).

## 2. Metadaten-Extraktion: Land & Jahr

### 2.1 Quellen-Priorität (KRITISCH — NIE ÄNDERN)

Der Recording-Service erzeugt `.txt` und `.log`; **nur diese beiden** liefern Land-/Jahr-Metadaten. Zu `Bergfried.mkv` gehören `Bergfried.txt` und `Bergfried.log`.

Priorität (country, year):
1. **`.txt`** (Recording-Service / EPG) – höchste Priorität.
2. **`.log`** – Fallback NUR wenn kein `.txt` existiert.
3. **`.nfo`** – das zu prüfende Ziel, KEINE primäre Metadatenquelle.
4. **Dateiname (Stem)** – nur als Zusatz für Titel-Kandidaten.

Extrahiert in `movie_metadata/metadata.py`: `extract_txt_meta_year_and_countries(...)` (.txt), `_extract_log_metadata(...)` (.log). Code, der Land/Jahr aus `.nfo` oder Dateiname zieht, obwohl `.txt` existiert und parsebar ist, ist ein Bug.

### 2.2 Extraktion aus `.txt` (KRITISCH — HARTE REGELN)

Land & Jahr stehen nur an wenigen Stellen:

**Regel 1 – Info-Zeile (höchste Priorität):**
```
Info=(The Insider) - Spielfilm USA 1999
```
→ country `USA`, year `1999`.

**Regel 2 – Description-Anfang vor dem ersten `|` (sekundär):**
```
Description=Historienfilm, Tschechien 2017|Martin Luther schlägt vor 500 Jahren …
```
→ aus dem Segment VOR dem ersten `|`: country `Tschechien`, year `2017`.

**Regel 3 – Trailing-Metadaten nach dem Plot, `|`-getrennt (tertiär, NUR wenn Info-Zeile nichts enthält):**
```
…|Großbritannien, 1998
```
→ Nur wenn `Info=` kein Land/Jahr enthält.

**Regel 4 – „England 1554." am Description-Anfang ist KEINE Quelle:**
Historisches Setting, das wie Land+Jahr aussieht, aber NICHT per `|` vom Plot getrennt ist, gehört zur Handlung, nicht zu den Metadaten:
```
Description=England 1554. Unter der Herrschaft der katholischen Königin Mary …
```
→ `England 1554.` ist narrativer Kontext, nicht extrahierbar. Das `|` ist das kritische Trenn-Signal zwischen Metadaten und Plot.

**Zusammenfassung der `|`-Regeln für `Description`:**
- Text vor dem ersten `|` → Metadaten-Zone (Genre, Land, Jahr).
- Text zwischen `|` → Plot.
- Text nach dem letzten Plot-`|` → kann Trailing-Metadaten (Land, Jahr) enthalten – nur tertiär.
- Text am Anfang OHNE `|` vor narrativem Inhalt → Plot, keine Metadaten.

### 2.3 Qualitäts-Tags im Dateinamen (ZENTRAL — gilt für alle Konsumenten)

Record-/Encoder-Klammern wie `(SD)`, `(HD)`, `(UHD)`, `(4K)`, `(1080p)`, `(720i)`
und Varianten mit Zusatz (`(HD, ac3)`, `(1080p, deu)`, `(720p, 5.1)`) sind **keine**
Titelbestandteile. Sie dürfen weder Suchtitel noch „Originaltitel" werden.

- Regex (nur zentral hier ändern; Änderungen wirken auf alle Konsumenten und
  brauchen deren Extraktionstests):
  `QUALITY_TAG_RE = re.compile(r"\s*\((?:sd|hd|uhd|4k|\d{3,4}[pi])(?:\s*,\s*[a-z0-9. ]+)?\)\s*$", re.IGNORECASE)`
- Helfer in `text_utils.py`: `strip_quality_tags(name)` (entfernt abschließende
  Tags, auch mehrere hintereinander), `is_quality_tag(value)` (prüft einen
  Klammerinhalt), `original_title_from_brackets(text)` (erster Klammerausdruck,
  der **kein** Jahr und **kein** Qualitäts-Tag ist).
- Anzuwenden vor jeder Titelerkennung: `build_title_candidates()` im Scraper,
  `bracketed_text` in `llm.py`, `rescrape.py` in `add_rating-ui`.
- Tests: `tests/test_quality_tags.py`.

NIE in einem Konsumenten eine eigene Kopie dieser Regex anlegen — die Regel gilt
generell und gehört ausschließlich hierher.

## 3. LLM-Client-Architektur (movie_metadata/llm.py)

- Service consumers set only `LLM_SERVICE_URL`. The caller builds prompts,
  performs preflight and evaluates replies using the ordered `/v1/tasks`
  descriptors and generic Decisions and Chat transports. Never retry directly
  against providers or send provider settings, cache paths or credentials.
  The gateway handles key selection and shared endpoint/model/project budgets.
- When the gateway refuses a decision with HTTP 429, `RemoteRoute` sends the same
  request again every 10 seconds for up to 5 minutes before the next model may
  answer. An empty quota is temporary and must not select a weaker model at once.
  After a full wait that route is not waited for again until a request succeeds.
  Chat requests and all other errors are never repeated by the client.
- Configure `LLM_BUDGET_DB` on the service before startup. Use BudgetPool for
  every inference request, including preflight and retries. Reserve before
  sending, reconcile actual usage, and record 429 cooldowns atomically. Never
  hold a database transaction while waiting for the network or a quota window.

- Optional `LLM_DECISION_*` configures explicit primary/fallback endpoints with
  `API=decisions|systemone|openai|ollama`. Explicit endpoints are primary; the local
  `OLLAMA_*` instances remain available as the fallback chain
  (`PREFERRED -> FALLBACK -> LOCAL_PREFERRED -> LOCAL_FALLBACK`). Existing
  `OLLAMA_*`-only setups remain unchanged (`PREFERRED -> FALLBACK`). See
  `docs/llm-decision.md` for quota, cloud privacy and preflight semantics.
- Validate each explicit endpoint independently. Preserve the surviving role
  and report only sanitized configuration errors. On auth or transient request
  failure, try the other eligible project key before switching models.
- `LLM_DECISION_INDEPENDENT_QUOTAS=1|true|yes|on` requires two explicit
  Decisions endpoints. Keep the preflight selection across runtime failures,
  never load-balance or fall back on a valid low score. Default mode still
  pins a successful fallback. Serialize each endpoint separately. Notify
  `plot_comparison_scope` only after reserving quota for an actual primary
  to secondary fallback, never on a key switch, preflight or cache hit.
  `comparison_client_key()` tracks the actual client per context. Use
  `before_plot_write()` before report or consumer writes, outside request locks.
- Select typed decision transports by protocol, not by hostname or model name.
  `decisions` and `systemone` can be mixed; use the protocol's default auth unless
  `AUTH` explicitly selects bearer, x-goog-api-key or x-api-key.
- A typed decision returns a same-film probability, used directly as the plot
  score; existing thresholds are not yet calibrated for that model. Its typed
  question does not use a model-specific text prompt. Endpoint rate counters
  are shared through SQLite when configured, otherwise process-local; provider-side quotas remain
  authoritative.
- Decisions endpoints accept an optional `API_KEY_1` under either prefix for a
  second independent project. Apply the same limits separately per key, rotate
  ties, and try available capacity on the same model before model fallback.
  Never include credential values in logs or endpoint representations.
- `ConfiguredEndpoint.decisions_batch(..., log=callback)` optionally reports
  token usage, remaining local RPM/TPM/RPD, wait reasons and durations, HTTP 429
  retries and daily exhaustion. Never log credentials or payloads. `wait=True`
  waits for minute limits and cooldowns, not for the daily budget to reset.
- `CLIENTS`-Dict mappt Instanz-Keys auf `{"base_url", "api_key", "client", "model"}`; die legacy Keys sind
  OpenAI-kompatible Clients auf Ollama (`api_key` wörtlich `"ollama"`):
  `"ollama_instance"` (`OLLAMA_BASE_URL`) und `"fallback_ollama_instance"` (`OLLAMA_BASE_URL_FALLBACK`).
  Bei expliziter `LLM_DECISION_*`-Konfiguration bleiben die lokalen Ollama-Instanzen
  zusätzlich als `"local_ollama_instance"` (`LOCAL_PREFERRED`) und
  `"local_fallback_ollama_instance"` (`LOCAL_FALLBACK`, `OLLAMA_MODEL_FALLBACK`
  oder `OLLAMA_MODEL`) erhalten; ohne lokale URL/Modell werden sie nicht angelegt.
- `PREFERRED = "ollama_instance"`, `FALLBACK = "fallback_ollama_instance"`; lokale
  Fallback-Keys sind `LOCAL_PREFERRED = "local_ollama_instance"` und
  `LOCAL_FALLBACK = "local_fallback_ollama_instance"`. Diese Keys sind hartcodiert — NIE umbenennen.
- **Instanzabhängige Modelle:** jede Instanz kann ein eigenes Modell hosten —
  `"model"` = `OLLAMA_MODEL` bzw. `OLLAMA_MODEL_FALLBACK`. `model_for_client(client_key, requested)`
  liefert das Instanzmodell, sonst das angeforderte Rollen-Modell (bisheriges Verhalten).
  Auflösung passiert an **allen** Entscheidungsstellen: `is_instance_available()` (Probe prüft
  das Instanzmodell), `run_llm()` (create-Call und Rückgabe), `_llm_call_with_client_fallback()`
  (Alternativ-Instanz bekommt ihr eigenes Modell) und `_smart_compare_cache_key()`
  (Antwort kann je Instanz abweichen). `describe_llm_models()` liefert `Instanz=Modell` für Logs.
- Modelle: `DEEPMODEL` (env `OLLAMA_MODEL`) ist das angeforderte Rollen-Modell; `FASTMODEL` ist `None`
  (kein Fast-LLM-Call — der „FAST CHECK" in `smart_compare` ist nur eine Textlängenprüfung).
- `get_client_for_call()` lazily selects the process's run client once; it does not re-probe or switch back to `PREFERRED` before each LLM request. `ensure_llm_preflight()` selects the first functional candidate in `_candidate_client_keys()` once before processing and is idempotent for that run/model. A failed LLM request may still try the remaining candidates in chain order (`_llm_call_with_client_fallback()`).
- `ensure_llm_preflight()` prüft die Kandidaten tatsächlich: Legacy-/lokale Ollama-Instanzen über `/models` (plus Modell-Match/Mini-Completion), explizite `ConfiguredEndpoint`s über einen echten Mini-Request (`API=decisions`: `POST /decisions` mit `input="preflight"`; `openai`/`ollama`: Mini-Completion-Ping). Ist kein Kandidat funktionsfähig, wirft es `RuntimeError`; Aufrufer müssen den Lauf davor abbrechen. Bei explizitem Chain-Modus wird pro Kandidat vor dem Probe das jeweilige Prompt-Mapping geprüft; ein ungemappter Kandidat wird übersprungen, und nur wenn kein Kandidat funktioniert, bricht der Preflight ab. Bei reinem Legacy-Modus werden weiterhin beide Prompt-Mappings vorab geprüft.
- `LLM PREFLIGHT:` meldet auf stdout ohne Debug-Flag Reihenfolge, Rolle, API, Modell, Prüfergebnis bzw. Grund für das Überspringen und Auswahl oder Abbruch. Die Rolle aus der Konfiguration ableiten, nicht aus dem historischen Ollama-Key. Keine zusätzlichen Probes, URLs, Schlüssel, Antwortinhalte oder rohen Fehlermeldungen ausgeben.
- **Model-specific plot prompts:** `movie_metadata/llm_prompts.json` owns `default_prompt`, model-to-prompt assignments, and prompt-file references (`prompt_files`). Prompt text lives in UTF-8 plain-text files under `movie_metadata/prompts/*.txt`; edit or paste it directly in a text editor without JSON escaping. The Q5 and Q3 model mappings use `llama3_q5` and `llama31_q3`.
  `default_prompt` may be absent or empty; in that case every effective model on both instances must match an exact or prefix mapping. An unmapped model raises `PromptConfigurationError` during preflight (or before comparison for direct callers); never substitute another model's prompt or convert this configuration error to a zero score.
  `smart_compare()` resolves the prompt from the model passed to each actual request, including request-level fallback. `pyproject.toml` packages the JSON and text files, and `_smart_compare_cache_key()` hashes the configured prompt contents. Regression tests live in `tests/test_llm_instance_models.py`.
- `ensure_llm_preflight()` muss vor der Verarbeitung laufen, wenn Plot-Vergleich aktiv ist, und darf nie umgangen werden. Legacy validiert beide Prompt-Mappings vorab; im expliziten Chain-Modus wird jeder Kandidat vor seinem Probe validiert (siehe oben). Ein ungemapptes Modell wird nie durch ein anderes Modell-Prompt ersetzt.
- `LLM_TIMEOUT` (env `ADD_RATING_LLM_TIMEOUT`, Default `2.0`), `DEBUG_LLM_SELECTION` (env `ADD_RATING_DEBUG_LLM=1`).
- `LLM_REASONING_EFFORT` (env `OLLAMA_REASONING_EFFORT`): steuert das Modell-Denken über die
  OpenAI-kompatible Schnittstelle. `none` schaltet Reasoning ab — bei Thinking-Modellen
  (gemma4-it-qat) wirkt es wie Ollamas natives `think: false` (messbar 506 → 7 Completion-Tokens,
  13,9 s → 0,3 s), Nicht-Thinking-Modelle (llama3:8b-instruct) akzeptieren `none` ebenfalls.
  Werte `minimal|low|medium|high` lehnen Nicht-Thinking-Modelle mit HTTP 400 ab; deshalb wird nur
  dieser Satz zugelassen (unbekannte Werte werden mit `WARN … ignoriert`) und beim Fehler
  „does not support thinking" der Parameter automatisch global abgeschaltet und der Aufruf einmal
  ohne ihn wiederholt (`_REASONING_EFFORT_SUPPORTED`). Achtung: Reasoning **abschalten senkt die
  Treffsicherheit** bei Thinking-Modellen (gemma4:e4b: 0,9 → 0,5 auf einem passenden Paar) — für den
  Plot-Vergleich ist ein Instruct-Modell ohne Thinking die bessere Wahl.
- Optional `OLLAMA_NUM_CTX` must be a positive integer. When set, `run_llm()` calls Ollama's native `/api/chat` endpoint and sets `options.num_ctx` on preferred and request-level fallback calls; when unset, the existing OpenAI-compatible `/v1/chat/completions` path remains. In native mode, `OLLAMA_REASONING_EFFORT` maps to Ollama's `think` field (`none` → `false`, otherwise the configured effort string).
- `.plot.txt`-Berichte kennzeichnen gecachte NFO-Scores ohne Modellprovenienz als `Using plot similarity score stored in .nfo file from previous comparison`; vorhandenes `<plot_sim_score_model>` erscheint als `Used Model` im Header.
- Ein Rescrape-Refresh mit Provenienz aus einem früheren Vergleich desselben Laufs meldet `Reusing plot similarity score from an earlier comparison in this run` samt Modell und `Time deepcompare`; LLM-Zeiten erscheinen als `LLM plot comparison time: <seconds>` in `rating_output`/Log und als `Time deepcompare: <seconds>` in `.plot.txt`. Bei geändertem Plot muss der NFO-Cache verworfen werden. `print_score=False` unterdrückt nur Statusmeldungen, nicht den Bericht.
- Every LLM request log and `LLM instance used:` line includes the configured Ollama base URL for the selected instance; `.plot.txt` headers include `Used URL`. URL credentials, query strings, and fragments are omitted from logs.
- Globale mutable Caches (`UNAVAILABLE_MODELS_BY_CLIENT`, `VERIFIED_MODELS_BY_CLIENT`, `SMART_COMPARE_CACHE`, `active_client_key`) sind per `threading.RLock` geschützt. NIE neuen globalen mutable State ohne Lock anlegen.

### 3.1 Automatische Token-Erhöhung (NIE entfernen)

- In service mode, each plot chat step starts at the gateway's `max_tokens`
  (provider default when null) and retries only up to `max_output_tokens`.
  Never override that budget with caller settings or carry it into a fallback.
  Without a ceiling, make one attempt at the route's initial budget or leave
  the provider default in place. Typed Decisions have no generation budget.
  The local escalation formula and `RunConfig` write-back below apply only
  to direct provider calls.

`run_llm_with_retries()` ist der Pflicht-Wrapper um `run_llm()`: bei abgeschnittener
Antwort (`finish_reason == "length"`) wird das Budget **schrittweise** um `step`
(Default 100) erhöht und erneut versucht, bis die Antwort vollständig ist oder die
Eskalationsgrenze `max_tokens_cap` erreicht **und einmal verwendet** wurde. Der
Wrapper schreibt das gewachsene Budget nach `cfg.max_tokens_deep` zurück, damit
folgende Aufrufe davon profitieren.

- Regeln: das Wachstum darf **nicht** auf `tokens_used` basieren — das ist
  `usage.total_tokens` und enthält die Prompt-Tokens; bei langen Prompts (NFO + TXT)
  sprang die alte 2/3-Heuristik sofort auf den Cap, und der Retry entfiel komplett
  (Ergebnis: ein einziger Call, abgeschnittene Antwort).
- Die Grenze muss **über** dem Startbudget liegen: `smart_compare()` setzt
  `max_tokens_cap = max(1000, 2 * max_tokens_deep)`. Bei `cap <= start` gibt es
  keinen Retry (`smart_compare` historisch: Start 1500, Cap 1000 → ein Call, kein Retry).
- Tests: `tests/test_llm_retries.py` (schrittweises Wachstum, Cap wird genau einmal
  genutzt, langer Prompt springt nicht mehr auf den Cap, Rückwirkung auf
  `cfg.max_tokens_deep`, `cap > start` für Start 100 und 1500).

## 4. Caching (NICHT UMGEHEN)

- `SMART_COMPARE_CACHE`: dedupliziert identische `smart_compare()`-Aufrufe (strikter Identitäts-Key). Aufrufer MÜSSEN `smart_compare_cached()` nutzen, nie roh `smart_compare()`.
- Concurrent identical comparisons share in-flight results, including client
  provenance. Never cache LLM errors or wait under the shared cache lock.
- `evaluated_candidates` (in der Kandidaten-Suche): cached bereits bewertete TMDb-IDs über Jahr-Fallback-Iterationen. NIE eine bereits bewertete Kandidaten-ID neu abrufen/bewerten.

## 5. Relaxed-Fallback-Pfad (candidates.py)

Wenn das primäre Filter alle Kandidaten entfernt (oft durch geringe mehrsprachige Titel-Ähnlichkeit):
1. Rohe TMDb-Ergebnisse ohne Titel-Ähnlichkeits-Filter neu bewerten.
2. TMDb-Plot je Kandidat gegen die lokale `.txt`-Description via `smart_compare_cached()`.
3. `cfg.plot_llm_threshold` (Default `0.80`, konfigurierbar über `--plot-llm-threshold` in den Konsumenten); nur Kandidaten darüber gehen in die volle Bewertung via `compare_nfo_with_external()`.
4. Log-Zeilen mit lesbarem Titel (nicht nur numerischer TMDb-ID).
5. Titel-Enthält-Fallback nach erfolglosen Jahres-Offsets; Akzeptanzschwelle `low_score_threshold`.

### 5.1 Nur-Dateiname-Modus (keine `.txt`/`.log`-Metadaten) — MUSS erhalten bleiben

Liegen keine verwertbaren Aufnahme-Metadaten vor, wird die Score-Bewertung
übersprungen; es gewinnt der nächstliegende TMDb-Treffer. Ohne Vergleichsdaten
(Jahr, Laufzeit, Schauspieler, Plot) wäre der Score bedeutungslos und lieferte
gar keinen Treffer.

- **Erkennung:** `metadata.has_recording_metadata(txt_meta)` → `False` (kein
  `.txt`/`.log` oder keine verwertbaren Felder). Jahr aus dem Dateinamen:
  `text_utils.year_from_filename()` (Klammerjahr zuerst, sonst letztes
  Jahres-Vorkommen im Rumpf).
  Als Vergleichsbasis zählen **nur** die Felder, die
  `compare_nfo_with_external()` auswertet: `year`, `duration`, `description`,
  `countries`/`country`, `info_line`, `description_meta_line`.
  **Nicht** gezählt werden `channel` (in Recorder-/Encoder-Logs fast immer
  gesetzt, trägt nichts zur Bewertung bei — Praxisbeispiel `Dont Look Up (2021)`
  mit avior-go-Log: nur `channel=ServusTV HD Deutschland (AC3)`, daher früher
  fälschlich Score-Pfad → `nfo_score=3.5 < 12` → kein Treffer), `title`
  (Titelähnlichkeit allein erreicht die Schwelle nie) und `genre` (wird von
  keinem Aufrufer ausgewertet — nur vom Extraktor geschrieben; der Non-Movie-
  Filter nutzt `info_line`/`description_meta_line`).
- **Ablauf** in `find_matching_candidate_single_query(..., filename_only=True)`:
  1. EIN no-year Query über alle Suchtitel (unverändert).
  2. Das Jahr filtert: Kandidaten in `Jahr ± cfg.max_year_offset`. Liegt keiner
     im Fenster, werden alle Treffer betrachtet (Hinweis im Log).
  3. Kriterium ist die Titelähnlichkeit (`similarity` über `title` **und**
     `original_title`, gegen alle Suchtitel); bei Gleichstand gewinnt die
     TMDb-Reihenfolge.
  4. `fetch_tmdb_bundle()`/`compare_nfo_with_external()` werden **nicht**
     aufgerufen — es gibt nichts zu bewerten.
- **Log:** `SINGLE-QUERY: nur Dateiname (keine .txt/.log-Metadaten) -> Score
  übersprungen; nächster TMDb-Treffer: '<Titel>' (id=…, <Jahr>)
  [Titelähnlichkeit x.xx]`.
  Welche Kandidaten zur Auswahl standen, steht in der Zeile davor:
  `-> N Kandidaten innerhalb txt_year±<offset>: '<Titel>' (<Jahr>, id=…), …`
  (max. 10, danach `… (+N weitere)`) bzw. `-> Auswahl aus N Kandidaten: …` im
  Nur-Dateiname-Modus. Die Auflistung gehört dazu — ohne sie ist nur die Anzahl
  sichtbar, nicht die Auswahl (`_describe()` in `candidates.py`).
- `low_score_threshold` gilt in diesem Modus **nicht**.
- **Tests:** `tests/test_candidates_filename_only.py` (Jahresfenster,
  Originaltitel in Klammern, Fallback außerhalb des Fensters, Gleichstand,
  Score-Pfad bleibt ohne `filename_only` unverändert).

NIE über die Score-Schwelle „reparieren", keine harte Titelähnlichkeits-Schwelle
nachrüsten und den Zweig nicht entfernen: Der Modus ist der einzige Weg, aus
einem reinen Dateinamen eine NFO zu erzeugen.

## 6. XML-Persistenz (movie_metadata/nfo_xml.py)

- Alle `.nfo`-Schreibvorgänge über `persist_nfo_and_refresh()`. NIE `ET.tostring()` + `open().write()` direkt.
- `upsert_rating()` für Rating-Knoten (eingebaute Dedup).
- `set_tag_text()` für einfache Text-Tags mit korrekter Positionierung; Reihenfolge aus `nfo_template.nfo` via `get_template_tag_order()`/`find_insert_index_by_template()`.
- `<plot_sim_score_model>` gehört direkt hinter `<plot_sim_score_date>` in `nfo_template.nfo` und `STATUS_TAGS_AT_END`; der Konsument speichert dort das Modell, das den gecachten Plot-Score erzeugt hat.
- `update_missing_artwork_in_nfo()` ergänzt NUR fehlendes Poster/Fanart (überschreibt vorhandene Werte nicht).

## 7. Coding Guidelines

- Volle Typannotationen; `str | None` statt `Optional[str]`; `dict[str, Any]` statt nacktem `Any`.
- Regex-Patterns auf Modulebene kompilieren (nicht in Funktionen).
- `APILimitReachedException` als „stop everything"-Signal; pro-Datei-Fehler fangen und loggen, nicht den Lauf crashen. Kein nacktes `except:`.
- `read_text()` ist der kanonische Datei-Leser (Encoding-Fallback). NIE nacktes `open().read()` für Textdateien.
- Pfade: `base_path = os.path.splitext(path)[0]`, dann Suffixe anhängen. NIE `path.replace('.nfo', '.txt')` (bricht bei `.mkv.log`).
- Wo outfile/log_file im Scope sind: 3-Wege-Ausgabe `print` + `outfile.write` + `log_file.write`.
- Deutsch für Inline-Erklärungen und Nutzer-Logs; Englisch bevorzugt für Docstrings und neue Code-Logik-Kommentare.

## 8. Anti-Patterns (NIE)

- Quellen-Priorität verletzen (Land/Jahr aus `.nfo`/Dateiname, wenn `.txt` parsebar existiert).
- `|`-Trennung ignorieren (siehe Abschnitt 2.2).
- Doppelte LLM-Aufrufe: nie roh `smart_compare()` statt `smart_compare_cached()`.
- Doppelte TMDb-Abrufe innerhalb eines Rescrape-Zyklus (siehe 4).
- Neuer globaler mutable State ohne `threading.RLock`.
- Nacktes `except:`.
- `ensure_llm_preflight()` bei Plot-Vergleich umgehen.

## 9. Bekannte Stolpersteine

- `"England 1554."` am Description-Anfang sieht nach Land+Jahr aus, ist es aber nicht (kein `|` vor narrativem Inhalt).
- Instanz-Keys `"mmdg"`/`"unraid"` und `PREFERRED`/`FALLBACK` nicht umbenennen.
- Vertrags- und Verhaltensänderungen an dieser Library wirken auf alle Konsumenten. Sie gehören in dieses AGENTS.md und in den Docstring der betroffenen Funktion und müssen mit dem Besitzer abgestimmt werden.

## 10. Konfigurations- und Änderungsregeln

- `RunConfig` in `config.py` ist die zentrale Konfiguration der Verarbeitung. Neue Laufzeitoptionen gehören in diese Dataclass und werden über `cfg` weitergereicht.
- Keine globalen Konfigurationsvariablen und keine direkten Seiteneffekte aus neu eingeführten CLI-Argumenten.
- `FASTMODEL = None` bedeutet, dass die zweistufige Fast-/Deep-LLM-Verarbeitung derzeit deaktiviert ist. Neue LLM-Pfade müssen die bestehende Auswahl- und Fallback-Logik verwenden.
- Neue API-Aufrufe, die ein Rate-Limit erreichen können, müssen `APILimitReachedException` verwenden. Der aufrufende Verarbeitungslauf beendet sich kontrolliert und schreibt eine Zusammenfassung.
- Neue Pfade dürfen keine direkten `compare_text*()`-Aufrufe hinzufügen. Für semantische Vergleiche gelten `smart_compare_cached()` und die vorhandenen LLM-Einstiegspunkte.
- Neue gemeinsame Logik gehört in `movie_metadata/`, nicht in einen Konsumenten. Vorhandene Fallback-Logik, Architektur-Kommentare und Fehlerbehandlung nicht ohne nachgewiesenen Fehler löschen.

## 11. Prüfung vor Änderungen

- Vor einer Änderung an einer Funktion den vollständigen Funktionskörper und alle Aufrufer prüfen. Änderungen an öffentlichen Symbolen müssen auch Re-Exports und Konsumenten berücksichtigen.
- Nach Änderungen an `.txt`-/`.log`-Extraktion die positiven und negativen Beispiele aus dem Extraktionsvertrag prüfen, insbesondere `England 1554.`.
- Änderungen an Episodenmustern müssen positive Fälle wie `(7)`, `2x07`, `S01E02` und `Folge 5` sowie negative Fälle wie `(2011)` und normale Filmtitel prüfen.
- Dokumente und Docstrings beschreiben den aktuellen Vertrag, nicht die Änderungsgeschichte. Präzise Beispiele sind besser als allgemeine Absichtserklärungen.

## 12. Tests

- Extrakttions-Tests leben in den Konsumenten-Repos (z. B. `add_rating-ui/tests/test_metadata.py`, u. a. `test_england_1554_not_metadata`).
- Vor einem neuen Tag die extraktionsrelevanten Test-Suites der Konsumenten laufen lassen.
- Nach einer Änderung an XML-Persistenz die Tests für Tag-Reihenfolge, Deduplication und Entfernung veralteter Werte ausführen.
- Nach einer Änderung an LLM-Auswahl oder Fallbacks Preferred-, Fallback-, Model-Not-Found- und Timeout-Fälle prüfen.
- Nach einer Änderung an Kandidatensuche Cache-Wiederverwendung und Titel-Enthält-Fallback prüfen.
