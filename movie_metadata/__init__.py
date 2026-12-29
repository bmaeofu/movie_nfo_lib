"""movie_metadata — shared media metadata library for add_rating and scraper.

Public modules:
    config      — RunConfig, API keys, model names, exceptions
    text_utils  — read_text, normalize_title, similarity, parse_runtime
    metadata    — .txt/.log extractors, country normalization, episode detection
    apis        — TMDb/OMDb API wrappers
    llm         — preflight/endpoint selection (Decisions + local Ollama), smart_compare, compare_nfo_with_external
    llm_router  — shared classification, task policy callbacks and model status
    llm_client  — URL-only HTTP client for the internal LLM service
    llm_service — synchronous service operations; does not serve HTTP itself
    llm_budget  — atomic cross-process token, request and cooldown accounting
    llm_chat    — shared OpenAI and Ollama chat transports and fallback policy
    nfo_xml     — NFO/XML template loading, tag operations, persistence
    candidates  — TMDb candidate matching, year fallback, title-contains fallback
    suffixes    — single source of truth for video and sibling filename suffixes
    moves       — the only movie move implementation (safe primitives,
                  sibling sets, DVBviewer-compatible move/undo transactions)
"""

from movie_metadata.config import (
    APILimitReachedException,
    DEEPMODEL,
    FASTMODEL,
    LLM_TIMEOUT,
    DEBUG_LLM_SELECTION,
    OMDB_API_KEY,
    TMDB_API_KEY,
    TRAKT_KEY,
    RunConfig,
    max_tokens_deep_expl,
    max_tokens_fast,
)

#: Uebernommen aus dem jeweiligen Git-Tag des Library-Repos; bei jedem Release bumpen.
__version__ = "1.2.20"
