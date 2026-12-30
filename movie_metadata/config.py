"""Configuration, constants, and RunConfig dataclass for movie_metadata."""

import os
import logging
from dataclasses import dataclass, field


class APILimitReachedException(Exception):
    """Exception raised when API limit is reached"""
    pass


OMDB_API_KEY = os.environ.get("OMDB_API_KEY", "")
TMDB_API_KEY = os.environ.get("TMDB_API_KEY", "")
TRAKT_KEY = os.environ.get("TRAKT_KEY", "")

# Debug flag to enable verbose LLM client selection logs
DEBUG_LLM_SELECTION = os.environ.get("ADD_RATING_DEBUG_LLM", "0") == "1"
if DEBUG_LLM_SELECTION:
    logging.basicConfig(level=logging.DEBUG)

# Global timeout for LLM availability probes and quick pre-call checks.
# Can be overridden with environment variable ADD_RATING_LLM_TIMEOUT (seconds).
LLM_TIMEOUT = float(os.environ.get("ADD_RATING_LLM_TIMEOUT", "2.0"))

#: Steuerung des Modell-"Denkens" über die OpenAI-kompatible Schnittstelle.
#: `none` schaltet das Reasoning ab und wirkt bei Thinking-Modellen (z. B.
#: gemma4-it-qat) wie Ollamas natives `think: false`; Nicht-Thinking-Modelle
#: (z. B. llama3:8b-instruct) akzeptieren `none` ebenfalls. Werte wie `low`/
#: `high` würden solche Modelle mit HTTP 400 ablehnen — deshalb wird nur der
#: unten stehende Satz zugelassen und im Fehlerfall automatisch abgeschaltet.
_ALLOWED_REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high")
LLM_REASONING_EFFORT: str | None = (
    (os.environ.get("OLLAMA_REASONING_EFFORT", "") or "").strip().lower() or None
)
if LLM_REASONING_EFFORT is not None and LLM_REASONING_EFFORT not in _ALLOWED_REASONING_EFFORTS:
    print(
        f"WARN OLLAMA_REASONING_EFFORT={LLM_REASONING_EFFORT!r} unbekannt — ignoriert "
        f"(erlaubt: {', '.join(_ALLOWED_REASONING_EFFORTS)})"
    )
    LLM_REASONING_EFFORT = None

# Optional native Ollama API context length; unset keeps the server default.
_ollama_num_ctx_raw = (os.environ.get("OLLAMA_NUM_CTX", "") or "").strip()
if _ollama_num_ctx_raw:
    try:
        OLLAMA_NUM_CTX: int | None = int(_ollama_num_ctx_raw)
    except ValueError as exc:
        raise ValueError("OLLAMA_NUM_CTX must be a positive integer") from exc
    if OLLAMA_NUM_CTX <= 0:
        raise ValueError("OLLAMA_NUM_CTX must be a positive integer")
else:
    OLLAMA_NUM_CTX = None

# FASTMODEL = "llama3:8b-instruct-q4_0"
FASTMODEL: str | None = None
DEEPMODEL: str | None = os.environ.get("LLM_DECISION_MODEL", "") or os.environ.get("OLLAMA_MODEL", "") or None
# DEEPMODEL = "DeepSeek-R1:14B"

max_tokens_fast: int = 50
max_tokens_deep_expl: int = 1500


@dataclass
class RunConfig:
    max_days: int | None = None
    max_days_plot: int | None = None
    low_score_threshold: float = 12.0
    year_diff_threshold: int = 3
    plot_llm_threshold: float = 0.80  # min LLM plot similarity for relaxed fallback candidates
    plot_min_words: int = 10
    all_nfo_ok: bool = False
    nfostatus_reset: bool = False
    print_score: bool = False
    print_change_reason: bool = False
    print_recognized_meta_data: bool = False
    remove_ratings: bool = False
    update_nfo: bool = False  # --update-nfo: force re-fetch ratings/plot from TMDb/OMDb on every run
    recursive: bool = False
    use_plot_similarity: bool = False
    write_plot_comparison_data: bool = False
    remove_orphan_md: bool = False
    clean_nfo_filenames: bool = False
    enable_rescraping: bool = False
    # Exclusive mode: only create missing .nfo for .mkv/.mp4 files without sibling .nfo.
    # In this mode, the regular .nfo update pipeline is skipped.
    create_missing_nfo: bool = False
    # When True, skip video files whose names contain episode indicators
    # (only relevant together with create_missing_nfo).
    create_missing_nfo_skip_series: bool = False
    yearless_fallback: bool = False  # Nur aktivieren, wenn der Jahr-lose TMDB-Fallback erlaubt sein soll (--yearless-fallback)
    multilevel_query: bool = False  # False = neue Einzel-Query-Strategie; True = alte per-Jahr-Strategie (--multilevel-query)
    exclude_failed_days: int = 60  # --exclude-failed: Tage, die ein fehlgeschlagener Scrape ausgeschlossen bleibt (0 = deaktiviert)
    use_runtime_validation: bool = False  # --use-runtime-to-validate: Runtime-Plausibilitäts-Check beim Match aktivieren
    runtime_upper_pct: int = 10  # Obergrenze: Kandidat max. X% länger als Recording
    runtime_lower_pct_short: int = 30  # Minus-Toleranz für Recording <= 15 min
    runtime_lower_pct_mid: int = 20  # Minus-Toleranz für 15 < Recording <= 60 min
    runtime_lower_pct_long: int = 15  # Minus-Toleranz für Recording > 60 min
    scan_all: bool = False  # --scan-all: bypass the positive-selection genre filter
    max_year_offset: int = 2  # Max. ±N Jahre bei Suche wenn txt_year nicht passt (reduziert wiederholte TMDb-Suchen)
    llm_candidate_min_score: float = 3.0  # min nfo_score required to invoke LLM plot comparison
    # Start token budget for deep LLM calls (used when initial_max_tokens is None)
    max_tokens_deep: int = max_tokens_deep_expl
    update_missing_artwork: bool = False  # bestehende NFOs um fehlendes TMDb-Artwork ergänzen
    delete_scrapefail_marker: bool = False  # --delete-scrapefail-marker: Marker vor dem Scan löschen
    report_artwork: bool = False  # --report-artwork: vorhandene NFOs nur auf Artwork-Probleme prüfen (keine Änderung)
    ignored_dirs: list[str] = field(default_factory=list)  # --ignored-dirs: pro Lauf ausgewählte Verzeichnisse überspringen
    mark_artwork_problems: bool = False  # --mark-artwork-problems: nfostatus bei Poster-Problemen setzen
