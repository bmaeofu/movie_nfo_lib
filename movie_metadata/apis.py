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
from movie_metadata.text_utils import has_min_words, similarity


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

def _normalize_omdb_poster_url(value: str | None) -> str | None:
    url = (value or '').strip()
    if not url or url == 'N/A':
        return None
    return url.replace('://ia.media-imdb.com/', '://m.media-amazon.com/').replace(
        '://media-imdb.com/', '://m.media-amazon.com/'
    )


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
        "imdb_id": (data.get("imdbID") or "").strip() or None,
        "imdb_rating": None,
        "imdb_votes": None,
        "plot": (data.get("Plot") or "").strip(),
        "poster_url": _normalize_omdb_poster_url(data.get("Poster")),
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


def fetch_omdb_by_title_year(title, year=None):
    if not title:
        return None
    params = {"apikey": OMDB_API_KEY, "t": title}
    if year:
        params["y"] = year
    try:
        response = requests.get(
            "https://www.omdbapi.com/",
            params=params,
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
        "imdb_id": (data.get("imdbID") or "").strip() or None,
        "imdb_rating": _parse_omdb_float(data.get("imdbRating")),
        "imdb_votes": _parse_omdb_votes(data.get("imdbVotes")),
        "plot": (data.get("Plot") or "").strip(),
        "poster_url": _normalize_omdb_poster_url(data.get("Poster")),
        "title": (data.get("Title") or "").strip(),
        "year": (data.get("Year") or "").strip(),
    }
    return result


def fetch_tmdb_by_imdb_id(imdb_id: str, title: str | None = None, year: str | None = None):
    """Resolve an IMDb ID through TMDb after title/year plausibility checks."""
    if not imdb_id:
        return None
    try:
        response = requests.get(
            f"https://api.themoviedb.org/3/find/{imdb_id}",
            params={"api_key": TMDB_API_KEY, "external_source": "imdb_id"},
            timeout=10,
        )
        data = response.json()
    except Exception:
        return None
    movie_results = data.get("movie_results", [])
    tv_results = data.get("tv_results", [])
    requested_year = int(year) if year and str(year).isdigit() else None
    plausible: list[tuple[float, dict, str]] = []
    for candidate, media_type in [*( (item, "movie") for item in movie_results), *((item, "tv") for item in tv_results)]:
        candidate_title = candidate.get("title") or candidate.get("name") or ""
        date = candidate.get("release_date") or candidate.get("first_air_date") or ""
        candidate_year = int(date[:4]) if str(date)[:4].isdigit() else None
        title_score = similarity(title, candidate_title) if title else 1.0
        year_ok = requested_year is None or candidate_year is None or abs(requested_year - candidate_year) <= 1
        if title_score >= 0.55 and year_ok:
            plausible.append((title_score, candidate, media_type))
    if not plausible:
        return None
    _, candidate, media_type = max(plausible, key=lambda item: item[0])
    return fetch_tmdb_bundle(candidate.get("id"), media_type=media_type)

def fetch_omdb_imdb_data_with_fallback(imdb_id=None, title=None, year=None):
    """Fetch OMDb data, retrying without year when title/year finds nothing."""
    if imdb_id:
        return fetch_omdb_imdb_data(imdb_id)
    if not title:
        return None

    result = fetch_omdb_by_title_year(title, year)
    if result or not year:
        return result

    title_only = fetch_omdb_by_title_year(title)
    if not title_only or not title_only.get("imdb_id"):
        return None
    returned_title = title_only.get("title") or ""
    if similarity(title, returned_title) < 0.55:
        return None
    returned_year_match = re.search(r"(?:19|20)\d{2}", title_only.get("year") or "")
    requested_year = int(year) if str(year).isdigit() else None
    if requested_year is not None and returned_year_match:
        if abs(requested_year - int(returned_year_match.group(0))) > 1:
            return None
    return title_only


def _parse_omdb_float(value):
    if value and value != "N/A":
        try:
            return float(value)
        except (TypeError, ValueError):
            return None
    return None


def _parse_omdb_votes(value):
    if value and value != "N/A":
        try:
            return int(str(value).replace(",", ""))
        except (TypeError, ValueError):
            return None
    return None



def search_tmdb_by_title(title, year=None, language="de-DE"):
    """Search movies first and use TV only when movie year candidates do not match."""
    try:
        params = {"api_key": TMDB_API_KEY, "query": title}
        if language:
            params["language"] = language
        if year:
            params["year"] = year
        response = requests.get(
            "https://api.themoviedb.org/3/search/movie",
            params=params,
            timeout=10,
        )
        movie_results = response.json().get("results", [])
        movie_years = {
            (item.get("release_date") or "")[:4]
            for item in movie_results
        }
        if movie_results and year and str(year) in movie_years:
            for item in movie_results:
                item.setdefault("media_type", "movie")
            return movie_results

        response = requests.get(
            "https://api.themoviedb.org/3/search/tv",
            params=params,
            timeout=10,
        )
        tv_results = response.json().get("results", [])
        for item in tv_results:
            item.setdefault("title", item.get("name"))
            item.setdefault("original_title", item.get("original_name"))
            item.setdefault("release_date", item.get("first_air_date"))
            item["media_type"] = "tv"
        for item in movie_results:
            item.setdefault("media_type", "movie")
        return tv_results + movie_results
    except Exception:
        return []


def fetch_tmdb_bundle(tmdb_id, media_type="movie", current_plot=None):
    """Fetch normalized TMDb details for a movie or TV candidate."""
    if media_type == "tv":
        detail = _fetch_tmdb_tv_with_lang(tmdb_id, TMDB_API_KEY, "de-DE") or {}
        endpoint = "tv"
        if detail:
            detail.setdefault("title", detail.get("name"))
            detail.setdefault("original_title", detail.get("original_name"))
            detail.setdefault("release_date", detail.get("first_air_date"))
            runtimes = detail.get("episode_run_time") or []
            detail.setdefault("runtime", runtimes[0] if runtimes else None)
    else:
        detail = _fetch_tmdb_with_lang(tmdb_id, TMDB_API_KEY, "de-DE") or {}
        endpoint = "movie"
    if not detail:
        return None

    try:
        credits_r = requests.get(
            f"https://api.themoviedb.org/3/{endpoint}/{tmdb_id}/credits",
            params={"api_key": TMDB_API_KEY, "language": "de-DE"},
            timeout=10,
        )
        detail["credits"] = credits_r.json()
    except Exception:
        detail["credits"] = {}

    best_plot = get_best_tmdb_plot(
        tmdb_id, TMDB_API_KEY,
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


def _fetch_tmdb_tv_with_lang(tmdb_id, api_key, lang):
    try:
        response = requests.get(
            f"https://api.themoviedb.org/3/tv/{tmdb_id}",
            params={"api_key": api_key, "language": lang},
            timeout=10,
        )
        return response.json()
    except Exception:
        return {}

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
