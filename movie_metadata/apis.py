"""TMDb and OMDb API wrappers extracted from add_rating.py.

Public:
    search_tmdb_by_title          — search TMDb by title + optional year
    fetch_tmdb_movie_bundle       — fetch detail + credits + best plot
    fetch_omdb_imdb_data          — fetch IMDb rating/votes/plot via OMDb
    get_best_tmdb_plot            — multilingual best-plot fallback
"""

import re
import json
import requests
from movie_metadata.config import APILimitReachedException, OMDB_API_KEY, TMDB_API_KEY
from movie_metadata.text_utils import has_min_words


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _fetch_tmdb_with_lang(tmdb_id, api_key, lang):
    try:
        url = f"https://api.themoviedb.org/3/movie/{tmdb_id}"
        r = requests.get(url, params={
            "api_key": api_key,
            "language": lang
        }, timeout=10)
        return r.json()
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_best_tmdb_plot(tmdb_id, api_key, current_plot=None):
    """
    Holt besten Plot mit Fallback:
    1. vorhandener Plot
    2. TMDb DE
    3. TMDb EN
    """

    if has_min_words(current_plot):
        return current_plot

    # Deutsch
    data_de = _fetch_tmdb_with_lang(tmdb_id, api_key, "de-DE")
    plot = (data_de.get("overview") or "").strip()

    if has_min_words(plot):
        return plot

    # Englisch fallback
    data_en = _fetch_tmdb_with_lang(tmdb_id, api_key, "en-US")
    plot_en = (data_en.get("overview") or "").strip()

    if has_min_words(plot_en):
        return plot_en

    return current_plot


def fetch_omdb_imdb_data(imdb_id):
    if not imdb_id:
        return None

    try:
        response = requests.get(
            "https://www.omdbapi.com/",
            params={
                "apikey": OMDB_API_KEY,
                "i": imdb_id,
            },
            timeout=10,
        )
        data = response.json()
    except Exception:
        return None

    if data.get("Response") != "True":
        if data.get("Error") == "Request limit reached!":
            raise APILimitReachedException("OMDb API limit reached. Script wird beendet.")
        return None

    result = {
        "imdb_rating": None,
        "imdb_votes": None,
        "plot": (data.get("Plot") or "").strip(),
    }

    rating = data.get("imdbRating")
    votes = data.get("imdbVotes")

    if rating and rating != "N/A":
        try:
            result["imdb_rating"] = float(rating)
        except (TypeError, ValueError):
            pass

    if votes and votes != "N/A":
        try:
            result["imdb_votes"] = int(votes.replace(",", ""))
        except (TypeError, ValueError):
            pass

    return result



def search_tmdb_by_title(title, year=None, language="de-DE"):
    """Sucht auf TMDB nach einem Film per Titel und optionalem Jahr.
    Returns Liste von Kandidaten (dicts mit id, title, original_title, release_date, overview)."""
    try:
        params = {
            "api_key": TMDB_API_KEY,
            "query": title,
        }
        if language:
            params["language"] = language
        if year:
            params["year"] = year
        r = requests.get("https://api.themoviedb.org/3/search/movie", params=params, timeout=10)
        data = r.json()
        return data.get("results", [])
    except Exception:
        return []


def fetch_tmdb_movie_bundle(tmdb_id, current_plot=None):
    if not tmdb_id:
        return None

    detail = _fetch_tmdb_with_lang(tmdb_id, TMDB_API_KEY, "de-DE") or {}
    if not detail:
        return None

    try:
        credits_r = requests.get(
            f"https://api.themoviedb.org/3/movie/{tmdb_id}/credits",
            params={"api_key": TMDB_API_KEY, "language": "de-DE"},
            timeout=10,
        )
        detail["credits"] = credits_r.json()
    except Exception:
        detail["credits"] = {}

    best_plot = get_best_tmdb_plot(
        tmdb_id,
        TMDB_API_KEY,
        (current_plot or detail.get("overview") or "").strip(),
    )
    if (best_plot or "").strip():
        detail["overview"] = best_plot

    try:
        tmdb_rating = float(detail.get("vote_average", 0))
    except (TypeError, ValueError):
        tmdb_rating = None

    try:
        tmdb_votes = int(detail.get("vote_count", 0))
    except (TypeError, ValueError):
        tmdb_votes = None

    return {
        "detail": detail,
        "tmdb_id": tmdb_id,
        "tmdb_rating": tmdb_rating,
        "tmdb_votes": tmdb_votes,
        "imdb_id": (detail.get("imdb_id") or "").strip() or None,
        "plot": (best_plot or "").strip(),
    }
