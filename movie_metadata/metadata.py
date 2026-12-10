"""Metadata extraction from .txt and .log recorder files.

Extracts title, year, description, duration, channel, countries, genre,
and bracketed text from EPG .txt files and Recorder .log files.  Includes
country normalization, episode detection, and the high-level
extract_txt_metadata entry point used by both add_rating and the Scraper CLI.

All functions extracted from add_rating.py with exact behavior preserved.
"""

import os
import re
import unicodedata

import yaml

from movie_metadata.config import RunConfig
from movie_metadata.text_utils import extract_description, read_text


def _bracketed_title(match: re.Match | None) -> str | None:
    """Return the bracketed text as an alternative-title candidate.

    A bracketed expression consisting only of digits is a year (e.g. "(2020)"),
    never an alternative title, so it returns None.
    """
    if match is None:
        return None
    value = (match.group(1) or "").strip()
    if value.isdigit():
        return None
    return value or None


# ---------------------------------------------------------------------------
# Episode pattern recognition
# ---------------------------------------------------------------------------

_EPISODE_PATTERNS_RE = [
    # SxxExx / S01E02 / S01_E01  (also in parentheses: (S01_E01))
    re.compile(r'(?:^|[\s\(\-])[Ss]\d{1,2}[\s_]?[Ee]\d{1,2}(?:[\s\)\-_]|$)'),
    # N_N in parentheses: (2_10)  ->  season_episode
    re.compile(r'\(\d+[_]\d+\)'),
    # NxNN without parentheses: 2x07, 10x4
    re.compile(r'\b\d{1,2}x\d{1,2}\b'),
    # (Staffel N, Folge N) or (Staffel N - Folge N) in parentheses
    re.compile(r'[Ss]taffel\s*\d+[^)]*[Ff]olge\s*\d+', re.IGNORECASE),
    # 1-3 digit number in parentheses -> always episode, never year
    re.compile(r'\(\d{1,3}\)'),
    # 4-digit number in parentheses, NOT at end of stem -> episode number (e.g. (1188))
    re.compile(r'\(\d{4}\)(?!\s*$)'),
    # textual (less common): "Folge 5", "Episode 3", "Kapitel 16"
    re.compile(r'\b(?:[Ff]olge|[Ee]pisode|[Ee]p\.?|[Kk]apitel)\s+\d+', re.IGNORECASE),
]


# Bekannte Video-Dateiendungen. Nur diese werden für die Episoden-Erkennung
# entfernt; ein Punkt im Titel (z. B. 'Mr.') wird NICHT als Endung gewertet.
_VIDEO_EXTENSIONS = (
    ".mkv", ".mp4", ".avi", ".m4v", ".ts", ".mov", ".wmv", ".flv",
    ".webm", ".mpg", ".mpeg", ".divx", ".m2ts", ".vob", ".ogm",
)


def is_probably_episode_filename(name: str) -> bool:
    """Return True if the filename stem looks like a series episode.

    Rules derived from observed patterns:
    - SxxExx / S01_E01 (with or without parentheses)
    - (N_N) season_episode in parentheses
    - NxNN bare notation (2x07)
    - (Staffel N, Folge N) in parentheses
    - 1-3-digit number in parentheses -> episode (never a year)
    - 4-digit number in parentheses NOT at stem end -> episode (e.g. (1188))
    - textual: Folge/Episode/Kapitel N (less common)

    NOT matched:
    - (2011) at the very end of the stem -> year, not episode
    """
    stem = name
    lower = name.lower()
    for ext in _VIDEO_EXTENSIONS:
        if lower.endswith(ext):
            stem = name[: -len(ext)]
            break
    for pat in _EPISODE_PATTERNS_RE:
        if pat.search(stem):
            return True
    return False


# ---------------------------------------------------------------------------
# Country hint pattern + metadata regex patterns
# ---------------------------------------------------------------------------

COUNTRY_HINT_PATTERN = (
    r'usa|us|u\.?s\.?|uk|u\.?k\.?|gb|gbr|can|cdn|uae|ksa|prc|rok|ple|d-a-ch|dach|ddr|brd|bra|de|at|ch|fr|f|it|es|d|a|cz|cssr|'
    r'deutschland|österreich|oesterreich|schweiz|frankreich|italien|spanien|'
    r'großbritannien|grossbritannien|belgien|niederlande|luxemburg|'
    r'vereinigtes\s+königreich|vereinigtes\s+königreich(?:\s+von\s+amerika)?|'
    r'vereinigte\s+staaten(?:\s+von\s+amerika)?|amerika|'
    r'portugal|griechenland|graechenland|irland|island|'
    r'dänemark|daenemark|schweden|norwegen|finnland|'
    r'polen|tschechien|tschechoslowakei|ungarn|rumänien|rumaenien|bulgarien|slowakei|slowenien|'
    r'kroatien|serbien|ukraine|ukraina|litauen|lettland|estland|zypern|malta|'
    r'kosovo|bosnien|montenegro|mazedonien|nordmazedonien|'
    r'brasilien|argentinien|kolumbien|peru|chile|venezuela|uruguay|mexiko|'
    r'kuba|cuba|'
    r'japan|china|südkorea|suedkorea|nordkorea|hongkong|taiwan|thailand|'
    r'vietnam|philippinen|indonesien|malaysia|singapur|kambodscha|cambodia|'
    r'indien|pakistan|bangladesch|'
    r'israel|iran|irak|saudi-arabien|saudiarabien|libanon|türkei|tuerkei|'
    r'südafrika|suedafrika|ägypten|aegypten|marokko|algerien|tunesien|'
    r'nigeria|kenia|'
    r'australien|neuseeland|kanada|russland|sowjetunion|udssr|ussr|weißrussland|'
    r'weissrussland|belarus|'
    r'united\s+states(?:\s+of\s+america)?|united\s+kingdom|'
    r'canada|mexico|brazil|argentina|'
    r'germany|austria|switzerland|france|italy|spain|'
    r'netherlands|belgium|portugal|greece|ireland|iceland|'
    r'denmark|sweden|norway|finland|'
    r'poland|czech(?:\s+republic)?|czechoslovakia|hungary|romania|bulgaria|slovakia|slovenia|'
    r'croatia|serbia|ukraine|lithuania|latvia|estonia|cyprus|malta|'
    r'kosovo|bosnia|montenegro|'
    r'japan|china|korea|thailand|vietnam|philippines|indonesia|malaysia|'
    r'singapore|india|pakistan|bangladesh|sri\s+lanka|'
    r'israel|iran|turkey|lebanon|'
    r'south\s+africa|egypt|morocco|algeria|tunisia|nigeria|kenya|'
    r'mauritania|mauretanien|'
    r'cote\s+d(?:[\'\"]?\s?ivoire)?|ivory\s+coast|ci|'
    r'australia|new\s+zealand|'
    r'russia|soviet\s+union|ussr|udssr|belarus|north\s+macedonia|macedonia'
)

TXT_META_PATTERN = re.compile(
    r'^\s*(?:\([^)]*\)\s*)*'
    r'(?:[-–—:,]\s*)*'
    r'(?:(?:fernsehfilm|spielfilm|film|serie|dokumentation|komödie|komoedie|tragikomödie|tragikomoedie|drama|thriller|krimi|melodram|melodrama|animationsfilm|zeichentrickfilm)\s*,?\s*)?'
    r'((?:' + COUNTRY_HINT_PATTERN + r')(?:\s*(?:/|,|;|und)\s*(?:' + COUNTRY_HINT_PATTERN + r'))*)\s*(?:,|/|\s)\s*'
    r'((?:19|20)\d{2})\b',
    re.IGNORECASE
)

LOG_META_LINE_STRICT_PATTERN = re.compile(
    r'^\s*'
    r'(?:(?:fernsehfilm|spielfilm|film|serie|dokumentation|komödie|komoedie|tragikomödie|tragikomoedie|drama|thriller|krimi|melodram|melodrama|animationsfilm|zeichentrickfilm)\s+)?'
    r'((?:' + COUNTRY_HINT_PATTERN + r')(?:\s*(?:/|,|;|und)\s*(?:' + COUNTRY_HINT_PATTERN + r'))*)\s+'
    r'((?:19|20)\d{2})\s*$',
    re.IGNORECASE
)

LOG_META_LINE_PATTERN = re.compile(
    r'(?:^|\s-\s|\s–\s|\s—\s)'
    r'(?:(?:fernsehfilm|spielfilm|film|serie|dokumentation|komödie|komoedie|tragikomödie|tragikomoedie|drama|thriller|krimi|melodram|melodrama|animationsfilm|zeichentrickfilm)\s+)?'
    r'((?:' + COUNTRY_HINT_PATTERN + r')(?:\s*(?:/|,|;|und)\s*(?:' + COUNTRY_HINT_PATTERN + r'))*)\s+'
    r'((?:19|20)\d{2})\b',
    re.IGNORECASE
)

TIMER_NAME_META_PATTERN = re.compile(
    r'(?:^|\s-\s|\s–\s|\s—\s)'
    r'(?:(?P<genre>fernsehfilm|spielfilm|film|serie|dokumentation|komödie|komoedie|tragikomödie|tragikomoedie|drama|thriller|krimi|melodram|melodrama|animationsfilm|zeichentrickfilm)\s+)?'
    r'(?P<countries>(?:' + COUNTRY_HINT_PATTERN + r')(?:\s*/\s*(?:' + COUNTRY_HINT_PATTERN + r'))*)\s+'
    r'(?P<year>(?:19|20)\d{2})\b',
    re.IGNORECASE
)

TYPE2_GENRE_COUNTRY_YEAR_PATTERN = re.compile(
    r'^\s*(?:(?P<genre>[A-Za-zÄÖÜäöüß][\wÄÖÜäöüß-]*(?:\s+[A-Za-zÄÖÜäöüß][\wÄÖÜäöüß-]*)?)\s+)?'
    r'(?P<countries>(?:' + COUNTRY_HINT_PATTERN + r')(?:\s*(?:/|,|;|und)\s*(?:' + COUNTRY_HINT_PATTERN + r'))*)\s*(?:,|/)\s*'
    r'(?P<year>(?:19|20)\d{2})\s*$',
    re.IGNORECASE
)

TYPE2_COUNTRY_YEAR_FALLBACK_PATTERN = re.compile(
    r'^\s*(?P<countries>(?:' + COUNTRY_HINT_PATTERN + r')(?:\s*/\s*(?:' + COUNTRY_HINT_PATTERN + r'))*)\s*(?:,|/)\s*'
    r'(?P<year>(?:19|20)\d{2})\s*$',
    re.IGNORECASE
)

# Match a 4-digit year but ignore decade forms like '1980er' or '1980er-Jahre'
# Match a standalone 4-digit year, not the year suffix of a date such as 16.09.2025.
YEAR_FOUR_RE = re.compile(r'(?<![\d./-])(?:19|20)\d{2}(?!\s*er\b|\s*er-)', re.IGNORECASE)

LOG_META_SKIP_LINE_PATTERN = re.compile(
    r'(?:\d{2}\.\d{2}\.\d{4}|\d{2}:\d{2}\.\.\d{2}:\d{2}|\d{2}:\d{2}:\d{2}\s+(?:Start|Stop)\b|\b(?:Video|Audio|Errors?|Total Size)\b)',
    re.IGNORECASE
)


# ---------------------------------------------------------------------------
# Country normalization maps and helpers
# ---------------------------------------------------------------------------

def split_country_list_simple(text: str | None) -> list[str]:
    """Split a country string by common separators (/ , ; und) into lowercase tokens."""
    if not text:
        return []
    parts = re.split(r"\s*(?:/|,|;|\bund\b|und)\s*", text)
    return [p.strip().lower() for p in parts if p and p.strip()]


country_map: dict[str, list[str]] = {
    # North America
    "united states of america": ["usa", "vereinigte staaten", "amerika"],
    "united states": ["usa", "vereinigte staaten", "amerika"],
    "canada": ["kanada"],
    "mexico": ["mexiko"],
    # Europe - Western
    "united kingdom": ["großbritannien", "grossbritannien", "uk", "vereinigtes königreich"],
    "germany": ["deutschland", "brd"],
    "france": ["frankreich"],
    "italy": ["italien"],
    "spain": ["spanien"],
    "switzerland": ["schweiz"],
    "austria": ["österreich", "oesterreich"],
    "netherlands": ["niederlande", "holland"],
    "belgium": ["belgien"],
    "luxembourg": ["luxemburg"],
    "portugal": ["portugal"],
    "greece": ["griechenland", "graechenland"],
    "ireland": ["irland"],
    "iceland": ["island"],
    # Europe - Nordic & Eastern
    "denmark": ["dänemark", "daenemark"],
    "sweden": ["schweden"],
    "norway": ["norwegen"],
    "finland": ["finnland"],
    # Europe - Central & Eastern
    "poland": ["polen"],
    "czech republic": ["tschechien", "tschechische republik", "cz"],
    "czechoslovakia": ["cssr", "tschechoslowakei", "czechoslovakia"],
    "hungary": ["ungarn"],
    "romania": ["rumänien", "rumaenien"],
    "bulgaria": ["bulgarien"],
    "slovakia": ["slowakei"],
    "slovenia": ["slowenien"],
    "croatia": ["kroatien"],
    "serbia": ["serbien"],
    "ukraine": ["ukraine", "ukraina"],
    "lithuania": ["litauen"],
    "latvia": ["lettland"],
    "estonia": ["estland"],
    "cyprus": ["zypern"],
    "malta": ["malta"],
    "kosovo": ["kosovo"],
    "bosnia": ["bosnien"],
    "montenegro": ["montenegro"],
    "north macedonia": ["mazedonien", "nordmazedonien", "north macedonia", "macedonia"],
    "east germany": ["ddr", "deutsche demokratische republik", "ostdeutschland"],
    # South America
    "brazil": ["brasilien", "bra", "brazil"],
    "argentina": ["argentinien"],
    "colombien": ["kolumbien"],
    "peru": ["peru"],
    "chile": ["chile"],
    "venezuela": ["venezuela"],
    "uruguay": ["uruguay"],
    # Asia - East
    "cuba": ["kuba"],
    "japan": ["japan"],
    "china": ["china"],
    "south korea": ["südkorea", "suedkorea", "korea"],
    "north korea": ["nordkorea"],
    "hong kong": ["hongkong", "hong kong"],
    "taiwan": ["taiwan"],
    "thailand": ["thailand"],
    "vietnam": ["vietnam"],
    "philippines": ["philippinen"],
    "indonesia": ["indonesien"],
    "malaysia": ["malaysia"],
    "singapore": ["singapur"],
    "cambodia": ["kambodscha"],
    # Asia - South
    "india": ["indien"],
    "pakistan": ["pakistan"],
    "bangladesh": ["bangladesch"],
    "sri lanka": ["sri lanka"],
    # Middle East / Africa / Oceania
    "israel": ["israel"],
    "iran": ["iran"],
    "iraq": ["irak"],
    "saudi arabia": ["saudi-arabien", "saudiarabien"],
    "uae": ["vae", "vereinigte arabische emirate"],
    "turkey": ["türkei", "tuerkei"],
    "south africa": ["südafrika", "suedafrika"],
    "egypt": ["ägypten", "aegypten"],
    "morocco": ["marokko"],
    "algeria": ["algerien"],
    "tunisia": ["tunesien"],
    "nigeria": ["nigeria"],
    "kenya": ["kenia"],
    "australia": ["australien"],
    "new zealand": ["neuseeland", "new zealand"],
    # Former Soviet
    "russia": ["russland", "sowjetunion", "ussr", "udssr"],
    "belarus": ["weißrussland", "weissrussland", "belarus"],
}

country_map.update({
    "yugoslavia": ["jugoslawien", "jugoslavija"],
    "serbia and montenegro": ["serbien und montenegro", "serbia & montenegro"],
    "england": ["england"],
    "britain": ["großbritannien", "britain"],
    "soviet union": ["sowjetunion", "cccp", "ussr"],
    "kazakhstan": ["kasachstan", "kasachstanische republik", "kasachische republik"],
    "russia": [
        "russland",
        "sowjetunion",
        "ussr",
        "udssr",
        "russische föderation",
        "russische foederation",
        "russian federation",
        "russische federation",
    ],
})

country_map.update({
    "cote d'ivoire": ["côte d'ivoire", "cote d'ivoire", "ivory coast", "elfenbeinkuste", "elfenbeinküste", "ci"],
})

country_map.update({
    "mauritania": ["mauretanien"],
})
country_map.update({
    "palestine": ["palästina", "palestina", "ple"],
})

country_map.update({
    "bosnia and herzegovina": [
        "bosnien-herzegowina",
        "bosnien und herzegowina",
        "bosnia-herzegovina",
        "bosnia & herzegovina",
        "bosnia and herzegovina",
    ],
})

country_shorthand_map: dict[str, str] = {
    "d": "deutschland",
    "de": "deutschland",
    "d-a-ch": "deutschland/österreich/schweiz",
    "dach": "deutschland/österreich/schweiz",
    "can": "canada",
    "cdn": "canada",
    "prc": "china",
    "rok": "south korea",
    "uae": "uae",
    "ksa": "saudi arabia",
    "a": "österreich",
    "at": "österreich",
    "ch": "schweiz",
    "f": "frankreich",
    "fr": "frankreich",
    "i": "italien",
    "it": "italien",
    "e": "spanien",
    "es": "spanien",
    "nl": "niederlande",
    "b": "belgien",
    "lux": "luxemburg",
    "uk": "großbritannien",
    "u.k.": "großbritannien",
    "gbr": "großbritannien",
    "gb": "großbritannien",
    "usa": "usa",
    "us": "usa",
    "u.s.": "usa",
}

country_shorthand_map.update({
    "ci": "cote d'ivoire",
})


def normalize_country_shorthand_text(text: str | None) -> str:
    """Normalize country shorthand tokens (e.g. 'D' -> 'deutschland', 'USA'/'UK')."""
    raw = (text or "").strip()
    if not raw:
        return ""

    raw = re.sub(
        r'^(?:(?:fernsehfilm|spielfilm|film|serie|dokumentation|komödie|komoedie|tragikomödie|tragikomoedie|drama|thriller|krimi|melodram|melodrama|animationsfilm|zeichentrickfilm)\\b[\\s,:;-]*)+',
        '',
        raw,
        flags=re.IGNORECASE
    ).strip()

    parts = re.split(r'\s*/\s*', raw)
    normalized_parts = []
    for part in parts:
        key = part.strip().lower()
        normalized_parts.append(country_shorthand_map.get(key, part.strip()))

    return "/".join(p for p in normalized_parts if p)


def split_country_list(text: str | None) -> list[str]:
    """Split and normalize country shorthand tokens into a list."""
    normalized = normalize_country_shorthand_text(text)
    if not normalized:
        return []
    return [p.strip().lower() for p in re.split(r'\s*/\s*', normalized) if p.strip()]


def _norm_str(s: str) -> str:
    """Return a lowercase, diacritic-stripped normalization for comparison."""
    if not s:
        return ''
    s2 = s.strip().lower()
    s2 = unicodedata.normalize('NFKD', s2)
    s2 = ''.join(ch for ch in s2 if not unicodedata.combining(ch))
    s2 = re.sub(r'[^a-z0-9\s]', '', s2)
    s2 = re.sub(r'\s+', ' ', s2).strip()
    return s2


# Module-level genre stopwords (normalized set used by canonical resolution)
GENRE_STOPWORDS: set[str] = {
    'psychothriller', 'kinderfilm', 'fernsehfilm', 'spielfilm', 'film', 'serie',
    'dokumentation', 'komödie', 'komoedie', 'tragikomödie', 'tragikomoedie',
    'drama', 'thriller', 'krimi', 'melodram', 'melodrama', 'animationsfilm',
    'zeichentrick', 'zeichentrickfilm', 'kinderfilm', 'psychothriller',
    'romanze', 'romantik', 'romance',
}

NORM_GENRE_STOPWORDS: set[str] = set(_norm_str(g) for g in GENRE_STOPWORDS)


def build_country_variants(country_list: list[str] | None) -> set[str]:
    """Build a set of canonical + alias country tokens from a list."""
    variants: set[str] = set()
    for country_value in country_list or []:
        for c in split_country_list(country_value):
            c = c.strip().lower()
            if not c:
                continue
            if c == "united states of america":
                c = "usa"
            variants.add(c)

            nc = _norm_str(c)
            for canonical, aliases in country_map.items():
                if nc == _norm_str(canonical) or any(nc == _norm_str(a) for a in aliases):
                    variants.add(canonical.lower())
                    for a in aliases:
                        variants.add(a.lower())

    return variants


def canonical_country_keys(
    country_list: list[str] | None,
    strict: bool = False,
    unmatched: list[str] | None = None,
) -> set[str]:
    """Resolve tokens in `country_list` to canonical country keys.

    If `strict` is True, only return canonical keys that match `country_map` or
    `country_shorthand_map`. Any raw tokens that cannot be resolved are appended
    to `unmatched` (if provided) and not returned when strict=True.
    """
    keys: set[str] = set()
    flat_tokens: list[str] = []
    for country_value in country_list or []:
        for part in split_country_list(country_value):
            part = (part or '').strip()
            if not part:
                continue
            flat_tokens.extend([w for w in re.split(r'\s+', part) if w])

    i = 0
    L = len(flat_tokens)
    while i < L:
        matched = False
        # Try 3-word, then 2-word, then 1-word combinations
        for take in (3, 2, 1):
            if i + take > L:
                continue
            phrase = ' '.join(flat_tokens[i:i + take]).strip()
            raw_tok = phrase
            c = phrase.lower()
            if not c:
                continue
            nc = _norm_str(c)
            for canonical, aliases in country_map.items():
                if nc == _norm_str(canonical) or any(nc == _norm_str(a) for a in aliases):
                    keys.add(canonical.lower())
                    matched = True
                    break
            if matched:
                i += take
                break
        if not matched:
            raw_tok = flat_tokens[i]
            c = raw_tok.strip().lower()
            nc = _norm_str(c)
            matched_single = False
            for canonical, aliases in country_map.items():
                if nc == _norm_str(canonical) or any(nc == _norm_str(a) for a in aliases):
                    keys.add(canonical.lower())
                    matched_single = True
                    break
            if not matched_single:
                if strict:
                    if unmatched is not None:
                        unmatched.append(raw_tok.strip())
                else:
                    if _norm_str(c) not in NORM_GENRE_STOPWORDS:
                        keys.add(c)
            i += 1

    return keys


# ---------------------------------------------------------------------------
# .txt metadata extraction
# ---------------------------------------------------------------------------

def extract_txt_meta_year_and_countries(
    lines: list[str],
    strict: bool = False,
    unmatched_container: list[str] | None = None,
) -> tuple[str | None, list[str], set[str], str, str]:
    """Extract year, country list, country keys, info line, and description meta
    line from Recording-Service .txt content.

    EXTRAKTIONS-VERTRAG (bei Änderungen zwingend beachten):
    Land & Jahr stehen im .txt/.log des Recording-Service NUR an diesen Stellen:
      1. Info-Zeile:              Info=(The Insider) - Spielfilm USA 1999
      2. Description-Anfang vor   Description=Historienfilm, Tschechien 2017|Martin
         dem ersten '|'           Luther …   (Metadaten-Segment vor der Handlung)
      3. Trailing-'|'-Segment     …|Großbritannien, 1998   (nach der eigentlichen
         nach der Beschreibung    Beschreibung) — nur nutzen, wenn die Info-Zeile
                                  nichts zu Land/Jahr enthält.

    KEINE Quelle für Land/Jahr: historische Jahresangaben im Fließtext der
    eigentlichen Beschreibung, die NICHT durch '|' von der Handlung abgetrennt
    sind. Beispiel: 'Description=England 1554. Unter der Herrschaft …'
    → 'England 1554.' gehört zur Handlung; 1554 ist kein Erscheinungsjahr.

    Returns:
        (txt_year, txt_country_list, txt_country_keys, info_line, description_meta_line)
    """
    info_line_raw = next((l for l in lines if l.startswith("Info=")), "")
    info_line = info_line_raw.replace("Info=", "", 1) if info_line_raw else ""

    description_line = next((l for l in lines if l.startswith("Description=")), "")
    description_meta_line = ""
    if description_line:
        desc_content = description_line.replace("Description=", "", 1)
        if "|" in desc_content:
            parts = [p.strip() for p in desc_content.split("|") if p.strip()]
            if parts:
                first = parts[0]
                m_first_year = YEAR_FOUR_RE.search(first)
                choose_first = False
                # `Land, 1950: Handlung ...` ist ein Plot-Anfang, keine
                # Produktions-Metazeile.
                year_is_narrative_prefix = bool(
                    m_first_year and re.match(r".*\b(?:19|20)\d{2}\s*:", first)
                )
                if m_first_year and not year_is_narrative_prefix:
                    tail_len_first = len(first) - m_first_year.end()
                    if len(first) < 100 or tail_len_first < 20:
                        choose_first = True
                if choose_first:
                    description_meta_line = first
                else:
                    candidates = []
                    for seg in parts:
                        m_year = YEAR_FOUR_RE.search(seg)
                        if not m_year or re.search(r"\b(?:19|20)\d{2}\s*:", seg):
                            continue
                        if not re.search(r"[A-Za-zÄÖÜäöüß]", seg):
                            continue
                        tail_len = len(seg) - m_year.end()
                        narrative_penalty = 1 if re.search(r"\d{4}\s*:\s*[A-Za-z]", seg) else 0
                        meta_like = bool(TXT_META_PATTERN.search(seg) or TYPE2_GENRE_COUNTRY_YEAR_PATTERN.search(seg) or TYPE2_COUNTRY_YEAR_FALLBACK_PATTERN.search(seg))
                        word_count = len(re.findall(r"\b\w+\b", seg))
                        short_segment = word_count <= 10 and tail_len < 40
                        if not meta_like and not short_segment:
                            continue
                        meta_score = 0 if meta_like else 1
                        candidates.append((narrative_penalty, meta_score, tail_len, seg))
                    if candidates:
                        candidates.sort(key=lambda x: (x[0], x[1], x[2]))
                        description_meta_line = candidates[0][3]
                    else:
                        last = parts[-1]
                        if re.search(r"(?:19|20)\d{2}", last) and re.search(r"[A-Za-zÄÖÜäöüß]", last):
                            description_meta_line = last

    # If no explicit Info= or Description= metaline was found, also
    # inspect plot-style files that include a 'TXT:' block
    if not info_line and not description_meta_line and isinstance(lines, (list, tuple)):
        try:
            for idx, l in enumerate(lines):
                if (l or '').strip().upper().startswith('TXT:'):
                    if idx + 1 < len(lines):
                        cand = (lines[idx + 1] or '').strip()
                        if '|' in cand:
                            parts = [p.strip() for p in cand.split('|') if p.strip()]
                            candidates = []
                            for seg in parts:
                                m_year = YEAR_FOUR_RE.search(seg)
                                if not m_year:
                                    continue
                                narrative_penalty = 1 if re.search(r"\d{4}\s*:\s*[A-Za-z]", seg) else 0
                                tail_len = len(seg) - m_year.end()
                                meta_like = bool(TXT_META_PATTERN.search(seg) or TYPE2_GENRE_COUNTRY_YEAR_PATTERN.search(seg) or TYPE2_COUNTRY_YEAR_FALLBACK_PATTERN.search(seg))
                                word_count = len(re.findall(r"\b\w+\b", seg))
                                short_segment = word_count <= 10 and tail_len < 40
                                if not meta_like and not short_segment:
                                    continue
                                meta_score = 0 if meta_like else 1
                                candidates.append((narrative_penalty, meta_score, tail_len, seg))
                            if candidates:
                                candidates.sort(key=lambda x: (x[0], x[1], x[2]))
                                description_meta_line = candidates[0][3]
                            else:
                                last = parts[-1]
                                m_last = YEAR_FOUR_RE.search(last)
                                if m_last and (bool(TXT_META_PATTERN.search(last) or TYPE2_GENRE_COUNTRY_YEAR_PATTERN.search(last)) or len(re.findall(r"\b\w+\b", last)) <= 10):
                                    description_meta_line = last
                                else:
                                    description_meta_line = ''
                        else:
                            description_meta_line = cand
                    break
        except Exception:
            pass

    meta_candidates = []
    if info_line:
        info_check = re.sub(r'^\s*FSK\s*\d+\s*', '', info_line, flags=re.IGNORECASE)
        if (TXT_META_PATTERN.search(info_check) or TYPE2_GENRE_COUNTRY_YEAR_PATTERN.search(info_check) or YEAR_FOUR_RE.search(info_check)):
            meta_candidates.append(info_line)
        elif not re.search(r'\b\d{1,2}\.\d{1,2}\.(?:19|20)\d{2}\b', info_check):
            meta_candidates.append(info_line)
            if description_meta_line:
                meta_candidates.append(description_meta_line)
    else:
        if description_meta_line:
            meta_candidates.append(description_meta_line)

    txt_year: str | None = None
    txt_country_list: list[str] = []

    def _extract_from_candidate(meta_candidate: str) -> tuple[str | None, list[str]]:
        if not meta_candidate:
            return None, []
        s = meta_candidate.strip()
        s = re.sub(r'^\s*FSK\s*\d+\s*', '', s, flags=re.IGNORECASE).strip()
        s = re.sub(r'^\s*<\s*', '', s)
        s = re.sub(r'\s*>\s*$', '', s)
        s = re.sub(r'^\s*\([^)]*\)\s*', '', s)
        s = re.sub(r'\s+[-–—]\s+.*$', '', s).strip()
        s = re.sub(r'\s*\([^)]*\)\s*$', '', s).strip()
        s = re.sub(r'(?i)deutsche\s+demokratische\s+republik', 'DDR', s)
        m_year_first = YEAR_FOUR_RE.search(s)
        if re.search(r'\b\d{1,2}\.\d{1,2}\.(?:19|20)\d{2}\b', s):
            return None, []

        proc = s
        proc = re.sub(r'\([^)]*\)', ' ', proc)
        proc = re.sub(r'(?i)\bFSK\s*\d+\b', '', proc)
        proc = re.sub(r',?\s*[A-Za-zÄÖÜäöü0-9 &]{2,30}\s*\d{1,3}\s*Min\.?$', '', proc, flags=re.IGNORECASE)
        proc = re.sub(r'\s*,\s*', ' ', proc)
        proc = re.sub(r'\s+', ' ', proc).strip()
        proc = re.sub(r'\b(\w+)(?:\s+\1)+\b', r'\1', proc, flags=re.IGNORECASE)

        start_match = re.search(r'\b(?:' + r'(?:fernsehfilm|spielfilm|film|serie|dokumentation|komödie|komoedie|tragikomödie|tragikomoedie|drama|thriller|krimi|melodram|melodrama|animationsfilm|zeichentrick|zeichentrickfilm)' + r'|' + COUNTRY_HINT_PATTERN + r')\b', proc, re.IGNORECASE)
        candidate_for_match = proc
        if start_match:
            start_idx = start_match.start()
            if m_year_first:
                candidate_for_match = proc[start_idx:m_year_first.end()]
            else:
                candidate_for_match = proc[start_idx:]
        else:
            if m_year_first:
                candidate_for_match = proc[:m_year_first.end()]

        m_meta = TXT_META_PATTERN.search(candidate_for_match)
        if m_meta:
            return m_meta.group(2), split_country_list_simple(m_meta.group(1))

        m_type2 = TYPE2_GENRE_COUNTRY_YEAR_PATTERN.search(candidate_for_match)
        if m_type2:
            return m_type2.group('year'), split_country_list(m_type2.group('countries'))

        loose_re = re.compile(r"(?P<countries>[^\d\n\r]+?)\s+(?P<year>(?:19|20)\d{2})\s*$")
        candidate_norm = proc
        candidate_norm = re.sub(r'\s+[-–—]\s+.*$', '', candidate_norm).strip()
        candidate_norm = re.sub(r'\s*\([^)]*\)\s*$', '', candidate_norm).strip()
        m_loose = loose_re.search(candidate_norm)
        if m_loose:
            year = m_loose.group('year')
            raw_countries = m_loose.group('countries') or ''
            parts = re.split(r"\s*(?:/|,|;|\band\b|\bund\b|und)\s*", raw_countries)
            cleaned = [p.strip().lower() for p in parts if p and len(p.strip()) >= 1]
            # Skip extraction when "country" is a known narrative/dummy word, not a real country
            _NON_COUNTRY_WORDS = {
                'jahr', 'year', 'im', 'ein', 'eine', 'der', 'die', 'das',
                'und', 'mit', 'von', 'für', 'aus', 'the', 'in', 'at',
                'nach', 'auf', 'bei', 'this', 'that', 'all',
            }
            NARRATIVE_MARKER = re.compile(
                r'^\s*(?:' + '|'.join(_NON_COUNTRY_WORDS) + r')\s+\d',
                re.IGNORECASE,
            )
            if NARRATIVE_MARKER.search(m_loose.group('countries')):
                return None, []
            if cleaned:
                if len(cleaned) == 1:
                    single = cleaned[0]
                    for sg in ('zeichentrick', 'spielfilm', 'film', 'serie', 'dokumentation', 'komödie'):
                        if single.startswith(sg + ' '):
                            rest = single[len(sg):].strip()
                            if rest:
                                return year, [rest]
                return year, cleaned

        short_genre_re = re.compile(r"^\s*(?P<genre>[A-Za-zÄÖÜäöüß\-]{3,20})\s+(?P<countries>.+?)\s+(?P<year>(?:19|20)\d{2})\s*$")
        short_genres = {
            'fernsehfilm', 'spielfilm', 'film', 'serie', 'dokumentation',
            'komödie', 'komoedie', 'tragikomödie', 'tragikomoedie', 'drama',
            'thriller', 'krimi', 'melodram', 'animationsfilm', 'zeichentrick',
            'zeichentrickfilm',
        }
        m_short = short_genre_re.match(meta_candidate)
        if m_short:
            g = (m_short.group('genre') or '').strip().lower()
            if g in short_genres:
                year = m_short.group('year')
                raw_countries = m_short.group('countries') or ''
                parts = re.split(r"\s*(?:/|,|;|\\bund\\b|und)\s*", raw_countries)
                return year, [p.strip().lower() for p in parts if p and len(p.strip()) > 1]

        m_permissive = re.search(r"(?P<countries>[^\d\n\r|]+?)\s+(?P<year>(?:19|20)\d{2})\b", meta_candidate)
        if m_permissive:
            # Skip narrative non-country words like "Jahr 2022", "Year 2022" etc.
            _NON_COUNTRY_WORDS = {
                'jahr', 'year', 'im', 'ein', 'eine', 'der', 'die', 'das',
                'und', 'mit', 'von', 'für', 'aus', 'the', 'in', 'at',
                'nach', 'auf', 'bei', 'this', 'that', 'all',
            }
            NARRATIVE_MARKER = re.compile(
                r'^\s*(?:' + '|'.join(_NON_COUNTRY_WORDS) + r')\s+\d',
                re.IGNORECASE,
            )
            combined = m_permissive.group('countries') + ' ' + m_permissive.group('year')
            if NARRATIVE_MARKER.search(combined):
                return None, []
            year = m_permissive.group('year')
            raw_countries = m_permissive.group('countries') or ''
            parts = re.split(r"\s*(?:/|,|;|\band\b|\bund\b|und)\s*", raw_countries)
            cleaned = [p.strip().lower() for p in parts if p and len(p.strip()) >= 1]
            if cleaned:
                return year, cleaned

        return None, []

    # After defining the helper, prefer the richer candidate (more canonical keys)
    if len(meta_candidates) == 2:
        try:
            y1, cl1 = _extract_from_candidate(meta_candidates[0])
            y2, cl2 = _extract_from_candidate(meta_candidates[1])

            def _candidate_score(cl: list[str]) -> tuple[int, int]:
                if not cl:
                    return (0, 0)
                try:
                    keys = canonical_country_keys(cl, strict=False, unmatched=None)
                    return (len(keys), len(cl))
                except Exception:
                    return (0, len(cl))

            s1 = _candidate_score(cl1)
            s2 = _candidate_score(cl2)
            if s2 > s1:
                meta_candidates = [meta_candidates[1], meta_candidates[0]]
        except Exception:
            pass

    for meta_candidate in meta_candidates:
        meta_candidate = (meta_candidate or "").strip()
        if not meta_candidate:
            continue
        # 1) try original
        y, cl = _extract_from_candidate(meta_candidate)
        if y:
            txt_year = y
            txt_country_list = cl
            break
        # 2) safe variant: remove ALL parentheses content
        candidate_no_paren = re.sub(r'\([^)]*\)', '', meta_candidate).strip()
        if candidate_no_paren != meta_candidate:
            y, cl = _extract_from_candidate(candidate_no_paren)
            if y:
                txt_year = y
                txt_country_list = cl
                break
        # 3) safe variant: convert comma-separated countries to slash form
        candidate_commas_to_slash = re.sub(r"\s*,\s*", "/", meta_candidate)
        if candidate_commas_to_slash != meta_candidate:
            y, cl = _extract_from_candidate(candidate_commas_to_slash)
            if y:
                txt_year = y
                txt_country_list = cl
                break
        # 4) safe variant: detect whitespace-delimited country sequences before year and join with '/'
        m_year = re.search(r'(?:19|20)\d{2}', meta_candidate)
        if m_year:
            pre = meta_candidate[:m_year.start()]
            words = [w.strip() for w in re.split(r'[,/;]|\s+', pre) if w.strip()]
            if words and len(words) > 1:
                try:
                    if all(canonical_country_keys([w]) for w in words):
                        candidate_ws_join = '/'.join(words) + ' ' + meta_candidate[m_year.start():]
                        y, cl = _extract_from_candidate(candidate_ws_join)
                        if y:
                            txt_year = y
                            txt_country_list = cl
                            break
                except Exception:
                    pass

    # Fallback: be more permissive for verbose country names
    if txt_year is None:
        loose_re = re.compile(r"(?P<countries>[^\d\n\r]+?)\s+(?P<year>(?:19|20)\d{2})\s*$")
        for meta_candidate in meta_candidates:
            if not meta_candidate:
                continue
            candidate_norm = re.sub(r'^\s*<\s*', '', meta_candidate)
            candidate_norm = re.sub(r'\s*>\s*$', '', candidate_norm)
            candidate_norm = re.sub(r'\([^)]*\)', ' ', candidate_norm)
            candidate_norm = re.sub(r'(?i)\bFSK\s*\d+\b', '', candidate_norm)
            candidate_norm = re.sub(r',?\s*[A-Za-zÄÖÜäöü0-9 &]{2,30}\s*\d{1,3}\s*Min\.?$', '', candidate_norm, flags=re.IGNORECASE)
            candidate_norm = re.sub(r'\s*,\s*', ' ', candidate_norm)
            candidate_norm = re.sub(r'\s+[-–—]\s+.*$', '', candidate_norm).strip()
            candidate_norm = re.sub(r'\s*\([^)]*\)\s*$', '', candidate_norm).strip()
            m_loose = loose_re.search(candidate_norm)
            if m_loose:
                txt_year = m_loose.group('year')
                raw_countries = m_loose.group('countries') or ''
                parts = re.split(r"\s*(?:/|,|;|\band\b|\bund\b|und)\s*", raw_countries)
                cleaned = [p.strip().lower() for p in parts if p and len(p.strip()) >= 1]
                if cleaned:
                    if len(cleaned) == 1:
                        single = cleaned[0]
                        for sg in ('zeichentrick', 'spielfilm', 'film', 'serie', 'dokumentation', 'komödie'):
                            if single.startswith(sg + ' '):
                                rest = single[len(sg):].strip()
                                if rest:
                                    txt_country_list = [rest]
                                    break
                        else:
                            txt_country_list = cleaned
                    else:
                        txt_country_list = cleaned
                    break

    # Fallback 2: handle short genre tokens preceding country/year
    if txt_year is None:
        short_genre_re = re.compile(r"^\s*(?P<genre>[A-Za-zÄÖÜäöüß\-]{3,20})\s+(?P<countries>.+?)\s+(?P<year>(?:19|20)\d{2})\s*$")
        short_genres = {
            'fernsehfilm', 'spielfilm', 'film', 'serie', 'dokumentation',
            'komödie', 'komoedie', 'tragikomödie', 'tragikomoedie', 'drama',
            'thriller', 'krimi', 'melodram', 'animationsfilm', 'zeichentrick',
            'zeichentrickfilm',
        }
        for meta_candidate in meta_candidates:
            if not meta_candidate:
                continue
            m_short = short_genre_re.match(meta_candidate)
            if not m_short:
                continue
            g = (m_short.group('genre') or '').strip().lower()
            if g in short_genres:
                txt_year = m_short.group('year')
                raw_countries = m_short.group('countries') or ''
                parts = re.split(r"\s*(?:/|,|;|\\bund\\b|und)\s*", raw_countries)
                txt_country_list = [p.strip().lower() for p in parts if p and len(p.strip()) > 1]
                break

    if txt_year is None:
        m_info_year_only = re.fullmatch(r'\s*((?:19|20)\d{2})\s*', info_line or "")
        if m_info_year_only:
            txt_year = m_info_year_only.group(1)

    # Clean tokens that contain a leading genre prefix
    genre_prefixes = {
        'psychothriller', 'kinderfilm', 'fernsehfilm', 'spielfilm', 'film', 'serie',
        'dokumentation', 'komödie', 'komoedie', 'tragikomödie', 'tragikomoedie',
        'drama', 'thriller', 'krimi', 'melodram', 'animationsfilm', 'zeichentrick', 'zeichentrickfilm',
    }
    cleaned_tokens: list[str] = []
    for tok in txt_country_list:
        if not tok:
            continue
        t = tok.strip()
        parts = re.split(r'\s+', t, maxsplit=1)
        if len(parts) > 1 and parts[0].lower() in genre_prefixes:
            cleaned_tokens.append(parts[1].strip())
        else:
            cleaned_tokens.append(t)
    txt_country_list = cleaned_tokens

    # Further split tokens that contain multiple country names separated by whitespace
    if txt_country_list:
        expanded: list[str] = []
        for t in txt_country_list:
            if ' ' in t:
                words = [w.strip() for w in re.split(r'\s+', t) if w.strip()]
                try:
                    if words and all(canonical_country_keys([w]) for w in words):
                        expanded.extend(words)
                        continue
                except Exception:
                    pass
            expanded.append(t)
        txt_country_list = expanded

    # Remove common genre tokens that may have been captured as 'countries'
    genre_stopwords = {
        'fernsehfilm', 'spielfilm', 'film', 'serie', 'dokumentation',
        'komödie', 'komoedie', 'tragikomödie', 'tragikomoedie', 'drama',
        'thriller', 'krimi', 'melodram', 'melodrama', 'animationsfilm',
        'zeichentrick', 'zeichentrickfilm', 'kinderfilm', 'psychothriller',
        'politthriller',
        'familiendrama',
    }
    genre_stopwords.update({
        'stummfilm', 'kurzfilm', 'actionfilm', 'science-fiction', 'science-fiction-film',
        'krimikomödie', 'krimikomoedie', 'defa',
    })
    txt_country_list = [t for t in txt_country_list if t and t.strip().lower() not in genre_stopwords]

    # Also strip any embedded genre words from tokens
    if txt_country_list:
        genre_pattern = re.compile(r"\b(?:" + "|".join(re.escape(g) for g in genre_stopwords) + r")\b", re.IGNORECASE)
        cleaned_after_strip: list[str] = []
        for t in txt_country_list:
            s = genre_pattern.sub(' ', t).strip()
            s = re.sub(r'\s+', ' ', s)
            if s:
                cleaned_after_strip.append(s)
        txt_country_list = cleaned_after_strip

    txt_country_keys = canonical_country_keys(txt_country_list, strict=strict, unmatched=unmatched_container)
    return txt_year, txt_country_list, txt_country_keys, info_line, description_meta_line


# ---------------------------------------------------------------------------
# .log metadata extraction helpers
# ---------------------------------------------------------------------------

def _slice_log_lines_for_metadata(lines: list[str]) -> list[str]:
    """Limit log parsing range strictly to the recorder metadata section.

    Never evaluate anything after 'Removed Filler Data'; otherwise stop at
    'Total Size', 'Monitoring Mode:', or the first timestamped line.
    """
    if not lines:
        return []

    removed_idx: int | None = None
    total_idx: int | None = None
    monitoring_idx: int | None = None
    start_ts_idx: int | None = None

    for idx, raw_line in enumerate(lines):
        line = raw_line or ''
        if removed_idx is None and re.search(r'\bRemoved Filler Data\b', line, re.IGNORECASE):
            removed_idx = idx
            break
        if total_idx is None and re.search(r'\bTotal Size\b', line, re.IGNORECASE):
            total_idx = idx
        if monitoring_idx is None and re.search(r'\bMonitoring Mode:\b', line, re.IGNORECASE):
            monitoring_idx = idx
            break
        if start_ts_idx is None and re.match(r"^\s*\d{1,2}:\d{2}:\d{2}", line):
            start_ts_idx = idx
            break

    candidate_indices = [i for i in (removed_idx, total_idx, monitoring_idx, start_ts_idx) if i is not None]
    if candidate_indices:
        end_idx = min(candidate_indices)
    else:
        end_idx = len(lines) - 1

    return lines[:end_idx + 1]


def _is_type1_log(lines: list[str]) -> bool:
    """Return True when the log contains the 'Removed Filler Data' marker."""
    return any(re.search(r'\bRemoved Filler Data\b', (line or ''), re.IGNORECASE) for line in (lines or []))


def extract_log_meta_year_and_countries(
    lines: list[str],
    split_country_list_func=None,
    cfg: RunConfig | None = None,
    file_path=None,
    strict: bool = True,
    unmatched_container=None,
) -> tuple[str | None, list[str], set[str], str | None, str | None, str | None] | None:
    """Extract year, country list, country keys, genre, bracketed text, and matched
    meta line from a Recorder .log file.

    Returns 6-tuple or None when no metadata was found.
    """
    if split_country_list_func is None:
        split_country_list_func = split_country_list_simple

    cfg = cfg or RunConfig()

    txt_year: str | None = None
    txt_country_list: list[str] = []
    txt_genre: str | None = None
    bracketed_text_from_infoline: str | None = None
    matched_meta_line: str | None = None

    metadata_lines = _slice_log_lines_for_metadata(lines)

    # Timer Name is the most reliable metadata source for recorder-style logs.
    timer_name_line = next(
        (
            (raw_line or '').strip()
            for raw_line in metadata_lines
            if re.match(r'^\s*Timer Name\s*:', raw_line or '', re.IGNORECASE)
        ),
        None,
    )
    timer_matched = False
    if timer_name_line:
        timer_value = re.sub(r'^\s*Timer Name\s*:\s*', '', timer_name_line, flags=re.IGNORECASE).strip()
        m_meta = TIMER_NAME_META_PATTERN.search(timer_value)
        if m_meta:
            txt_genre = (m_meta.group('genre') or '').strip() or None
            txt_country_list = split_country_list_func(m_meta.group('countries'))
            txt_year = m_meta.group('year')
            bracketed_text_match = re.search(r"\(([^)]*)\)", timer_value)
            if bracketed_text_match:
                bracketed_text_from_infoline = _bracketed_title(bracketed_text_match)
            timer_matched = True
            matched_meta_line = f"TimerName: {timer_value}"
            if cfg and getattr(cfg, 'print_recognized_meta_data', False):
                preview = timer_value
                path_info = file_path or ''
                print(f"RECOGNIZED LOG META: {path_info} -> year={txt_year!r} countries={txt_country_list!r} source=Timer\n  TimerName=<{preview}>")
            return txt_year, txt_country_list, canonical_country_keys(txt_country_list, strict=strict, unmatched=unmatched_container), txt_genre, bracketed_text_from_infoline, matched_meta_line
        # Loose fallback: a bare year in the Timer Name is metadata only when
        # what precedes it is a genre and/or a recognized country. A year that
        # is part of the title itself ("Oktoberfest 1900 - ...") names the
        # setting or event, not the production year.
        year_loose = re.search(r'((?:19|20)\d{2})\b', timer_value)
        if year_loose:
            txt_year = year_loose.group(1)
            prefix = timer_value[:year_loose.start()].strip()
            if '-' in prefix:
                candidate = prefix.split('-')[-1].strip()
            else:
                candidate = prefix
            genre_words = r'(?:fernsehfilm|spielfilm|film|serie|dokumentation|komödie|komoedie|tragikomödie|tragikomoedie|drama|thriller|krimi|melodram|melodrama|animationsfilm|zeichentrickfilm)'
            m_gen = re.match(r'^\s*(' + genre_words + r')\b', candidate, re.IGNORECASE)
            if m_gen:
                txt_genre = m_gen.group(1).strip()
                candidate = re.sub(r'^\s*' + re.escape(txt_genre), '', candidate, flags=re.IGNORECASE).strip()
            candidate = re.sub(r'\s*\([^)]*\)\s*$', '', candidate).strip()
            txt_country_list = split_country_list_func(candidate)
            country_keys = canonical_country_keys(txt_country_list, strict=strict, unmatched=unmatched_container)
            if country_keys or (m_gen and not candidate):
                timer_matched = True
                if cfg and getattr(cfg, 'print_recognized_meta_data', False):
                    preview = timer_value
                    path_info = file_path or ''
                    print(f"RECOGNIZED LOG META: {path_info} -> year={txt_year!r} countries={txt_country_list!r} source=TimerLoose\n  TimerName=<{preview}>")
                matched_meta_line = f"TimerNameLoose: {timer_value}"
                return txt_year, txt_country_list, country_keys, txt_genre, bracketed_text_from_infoline, matched_meta_line
            txt_year = None
            txt_country_list = []
            txt_genre = None

    if _is_type1_log(metadata_lines):
        if timer_name_line:
            timer_value = re.sub(r'^\s*Timer Name\s*:\s*', '', timer_name_line, flags=re.IGNORECASE).strip()
            bracketed_text_match = re.search(r"\(([^)]*)\)", timer_value)
            if bracketed_text_match:
                bracketed_text_from_infoline = _bracketed_title(bracketed_text_match)
        if cfg and getattr(cfg, 'print_recognized_meta_data', False):
            path_info = file_path or ''
            print(f"RECOGNIZED LOG META: {path_info} -> year={txt_year!r} countries={txt_country_list!r} source=Type1Log\n  TimerName=<{timer_value if timer_name_line else ''}>")
        matched_meta_line = f"TimerName: {timer_value}" if timer_name_line else None
        return txt_year, txt_country_list, canonical_country_keys(txt_country_list, strict=strict, unmatched=unmatched_container), txt_genre, bracketed_text_from_infoline, matched_meta_line

    # Type 2 primary line
    for raw_line in metadata_lines:
        line = (raw_line or '').strip()
        if not line:
            continue
        m_type2 = TYPE2_GENRE_COUNTRY_YEAR_PATTERN.fullmatch(line)
        if m_type2:
            txt_genre = (m_type2.group('genre') or '').strip() or None
            txt_country_list = split_country_list_func(m_type2.group('countries'))
            txt_year = m_type2.group('year')
            bracketed_text_match = re.search(r"\(([^)]*)\)", line)
            if bracketed_text_match:
                bracketed_text_from_infoline = _bracketed_title(bracketed_text_match)
            if cfg and getattr(cfg, 'print_recognized_meta_data', False):
                path_info = file_path or ''
                print(f"RECOGNIZED LOG META: {path_info} -> year={txt_year!r} countries={txt_country_list!r} source=Type2\n  Line=<{line}>")
            matched_meta_line = line
            return txt_year, txt_country_list, canonical_country_keys(txt_country_list, strict=strict, unmatched=unmatched_container), txt_genre, bracketed_text_from_infoline, matched_meta_line

    # Type 2 fallback: last description line
    for raw_line in reversed(metadata_lines):
        line = (raw_line or '').strip()
        if not line:
            continue
        m_fb = TYPE2_COUNTRY_YEAR_FALLBACK_PATTERN.fullmatch(line)
        if m_fb:
            txt_country_list = split_country_list_func(m_fb.group('countries'))
            txt_year = m_fb.group('year')
            if cfg and getattr(cfg, 'print_recognized_meta_data', False):
                path_info = file_path or ''
                print(f"RECOGNIZED LOG META: {path_info} -> year={txt_year!r} countries={txt_country_list!r} source=Type2Fallback\n  Line=<{line}>")
            matched_meta_line = line
            return txt_year, txt_country_list, canonical_country_keys(txt_country_list, strict=strict, unmatched=unmatched_container), txt_genre, bracketed_text_from_infoline, matched_meta_line

    for raw_line in metadata_lines:
        line = (raw_line or '').strip()
        if not line or LOG_META_SKIP_LINE_PATTERN.search(line):
            continue

        m_strict = LOG_META_LINE_STRICT_PATTERN.fullmatch(line)
        if m_strict:
            txt_country_list = split_country_list_func(m_strict.group(1))
            txt_year = m_strict.group(2)
            bracketed_text_match = re.search(r"\(([^)]*)\)", line)
            if bracketed_text_match:
                bracketed_text_from_infoline = _bracketed_title(bracketed_text_match)
            if cfg and getattr(cfg, 'print_recognized_meta_data', False):
                path_info = file_path or ''
                print(f"RECOGNIZED LOG META: {path_info} -> year={txt_year!r} countries={txt_country_list!r} source=LogStrict\n  Line=<{line}>")
            matched_meta_line = line
            break

        m_meta = LOG_META_LINE_PATTERN.search(line)
        if m_meta:
            word_count = len(re.findall(r'\b\w+\b', line))
            if word_count <= 20:
                txt_country_list = split_country_list_func(m_meta.group(1))
                txt_year = m_meta.group(2)
                bracketed_text_match = re.search(r"\(([^)]*)\)", line)
                if bracketed_text_match:
                    bracketed_text_from_infoline = _bracketed_title(bracketed_text_match)
                if cfg and getattr(cfg, 'print_recognized_meta_data', False):
                    path_info = file_path or ''
                    print(f"RECOGNIZED LOG META: {path_info} -> year={txt_year!r} countries={txt_country_list!r} source=LogPattern\n  Line=<{line}>")
                matched_meta_line = line
                break

        year_fallback = re.search(r'\b((?:19|20)\d{2})\b', line)
        country_hint_matches = re.findall(r'\b(?:' + COUNTRY_HINT_PATTERN + r')\b', line, re.IGNORECASE)
        word_count = len(re.findall(r'\b\w+\b', line))
        if year_fallback and country_hint_matches and word_count <= 20:
            txt_year = year_fallback.group(1)
            txt_country_list = split_country_list_func("/".join(country_hint_matches))
            bracketed_text_match = re.search(r"\(([^)]*)\)", line)
            if bracketed_text_match:
                bracketed_text_from_infoline = _bracketed_title(bracketed_text_match)
            if cfg and getattr(cfg, 'print_recognized_meta_data', False):
                path_info = file_path or ''
                print(f"RECOGNIZED LOG META: {path_info} -> year={txt_year!r} countries={txt_country_list!r} source=LogLooseHints\n  Line=<{line}>")
                matched_meta_line = line
                break

            return txt_year, txt_country_list, canonical_country_keys(txt_country_list, strict=strict, unmatched=unmatched_container), txt_genre, bracketed_text_from_infoline, matched_meta_line

    # If we broke out of the loop after finding a strict/pattern match, return the collected values.
    if matched_meta_line is not None:
        return txt_year, txt_country_list, canonical_country_keys(txt_country_list, strict=strict, unmatched=unmatched_container), txt_genre, bracketed_text_from_infoline, matched_meta_line

    return None


# ---------------------------------------------------------------------------
# Log metadata + description extraction
# ---------------------------------------------------------------------------

def _extract_log_metadata(base_path: str) -> dict[str, str | None | list[str]] | None:
    """Extract metadata from the associated .log file (older EPG format).

    Format:
      Z1: Sender DD.MM.YYYY
      Z3: Title
      Z4: HH:MM..HH:MM (airtime)
      Z6: Genre Country/Year
      Z8+: Plot (optional, until first timestamp line)

    Returns dict with title, year, description, duration, channel, genre,
    country or None.
    """
    log_candidates = [base_path + ".log", base_path + ".mkv.log", base_path + ".mp2.log",
                      base_path + ".ts.log", base_path + ".mpg.log"]
    log_path = None
    for lp in log_candidates:
        if os.path.exists(lp):
            log_path = lp
            break
    if log_path is None:
        return None
    try:
        lines = read_text(log_path)
    except Exception:
        return None

    lines = _slice_log_lines_for_metadata(lines)

    result: dict[str, str | None | list[str]] = {"title": None, "year": None, "description": "", "duration": None,
              "channel": None, "genre": None, "country": None, "bracketed_text_from_infoline": None,
              "info_line": ""}

    if not lines:
        return result

    is_type1 = _is_type1_log(lines)
    allow_recording_date_fallback = False

    _meta_res = extract_log_meta_year_and_countries(lines)
    if _meta_res is None:
        meta_year, meta_countries, meta_country_keys, meta_genre, bracketed_text, meta_line = (None, [], set(), None, None, None)
    else:
        meta_year, meta_countries, meta_country_keys, meta_genre, bracketed_text, meta_line = _meta_res
    if meta_year is not None:
        result["year"] = meta_year
    if meta_countries:
        result["country"] = "/".join(meta_countries)
    if bracketed_text:
        result["bracketed_text_from_infoline"] = bracketed_text
    if meta_genre is not None:
        result["genre"] = meta_genre
    if meta_line:
        result["info_line"] = meta_line

    # Z1: "ZDF HD 05.02.2012" or "3sat HD (AC3,ger) 29.10.2014"
    line1 = lines[0] if len(lines) > 0 else ""
    m_date = re.search(r'(\d{2})\.(\d{2})\.(\d{4})', line1)
    if m_date:
        if result["year"] is None and not is_type1 and allow_recording_date_fallback:
            result["year"] = m_date.group(3)
        ch = line1[:m_date.start()].strip()
        if ch:
            result["channel"] = ch

    # Dynamic recognition of the classic EPG block
    time_range_idx = None
    for idx, line in enumerate(lines):
        if re.match(r'^\d{1,2}:\d{2}\.\.\d{1,2}:\d{2}$', (line or '').strip()):
            time_range_idx = idx
            break

    if time_range_idx is not None:
        # Title is typically directly before the time range line
        if result["title"] is None and time_range_idx - 1 >= 0:
            candidate_title = (lines[time_range_idx - 1] or '').strip()
            if candidate_title and not re.search(r'\d{2}\.\d{2}\.\d{4}', candidate_title):
                result["title"] = candidate_title

        # Airtime -> duration
        m_times = re.match(r'^(\d{1,2}):(\d{2})\.\.(\d{1,2}):(\d{2})$', (lines[time_range_idx] or '').strip())
        if m_times:
            start_min = int(m_times.group(1)) * 60 + int(m_times.group(2))
            end_min = int(m_times.group(3)) * 60 + int(m_times.group(4))
            dur = end_min - start_min
            if dur < 0:
                dur += 24 * 60
            result["duration"] = dur

        # Meta line typically sits directly after the time line
        meta_idx = time_range_idx + 1
        if meta_idx < len(lines):
            meta_line = (lines[meta_idx] or '').strip()
            m_meta = re.match(
                r'(\S+(?:\s+\S+)?)\s+(.+?)(?:/|\s)((?:19|20)\d{2})$',
                meta_line
            )
            if m_meta:
                if not is_type1 and result["genre"] is None:
                    result["genre"] = m_meta.group(1).strip()
                if result["country"] is None and not is_type1:
                    result["country"] = m_meta.group(2).strip()
                if result["year"] is None and not is_type1 and allow_recording_date_fallback:
                    result["year"] = m_meta.group(3)

        description = _extract_description_from_log_lines(lines, time_range_idx, is_type1=is_type1)
        if description:
            result["description"] = description

    return result


_EPG_TIME_RANGE_RE = re.compile(r'^\d{1,2}:\d{2}\.\.\d{1,2}:\d{2}$')
_EPG_LOG_TIMESTAMP_RE = re.compile(r'^\d{1,2}:\d{2}:\d{2}')


def epg_description(text: str | None) -> str:
    """Descriptive EPG text from a .txt export or a recorder .log.

    One entry point for both shapes, so callers do not have to guess the file
    type:

    ``.txt`` (DVBViewer export) - the ``Description=`` field. Exactly that
    line: the following ``Charset=/Content=/TimerID=/[stats]`` lines are
    metadata, not plot.
    Old-format ``.log`` (``<channel> <date>``, title, ``HH:MM..HH:MM``,
    metadata line, optional plot) - everything between the time range and the
    first timestamped line, joined. The metadata line alone is returned when
    the log carries no plot: that is the normal case for the old format, and
    it still names genre, country and year ("Spielfilm Frankreich 2005 - ...").
    Type-1 device logs (``Removed Filler Data``, no EPG block) and files
    without a time range yield "".

    The text is returned as read; callers decide about casefolding.
    """
    if not text:
        return ""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    for line in lines:
        # Case-insensitive: callers hand over casefolded reads (the rule
        # pipeline works casefolded), DVB exports differ in casing.
        if line.lower().startswith("description="):
            return extract_description(line)

    metadata_lines = _slice_log_lines_for_metadata(lines)
    start = next(
        (idx for idx, line in enumerate(metadata_lines)
         if _EPG_TIME_RANGE_RE.match((line or '').strip())),
        None,
    )
    if start is None:
        return ""

    parts: list[str] = []
    for line in metadata_lines[start + 1:]:
        stripped = (line or '').strip()
        if not stripped:
            continue
        if _EPG_LOG_TIMESTAMP_RE.match(stripped):
            break
        parts.append(stripped)
    return " ".join(parts)


def _extract_description_from_log_lines(
    lines: list[str],
    time_range_idx: int | None,
    *,
    is_type1: bool = False,
) -> str | None:
    """Extract plot only from classic EPG logs.

    Recorder Type-1 logs do not contain reliable description text.
    """
    metadata_lines = _slice_log_lines_for_metadata(lines)

    if not metadata_lines or is_type1:
        return None

    if (
        time_range_idx is None
        or time_range_idx >= len(metadata_lines)
        or not re.match(r'^\d{1,2}:\d{2}\.\.\d{1,2}:\d{2}$', (metadata_lines[time_range_idx] or '').strip())
    ):
        time_range_idx = None
        for idx, line in enumerate(metadata_lines):
            if re.match(r'^\d{1,2}:\d{2}\.\.\d{1,2}:\d{2}$', (line or '').strip()):
                time_range_idx = idx
                break

    if time_range_idx is None:
        return None

    candidate_idx = time_range_idx + 1
    if candidate_idx >= len(metadata_lines):
        description_start_idx = len(metadata_lines)
    else:
        candidate_line = (metadata_lines[candidate_idx] or '').strip()
        is_meta_like = False
        if not candidate_line:
            is_meta_like = True
        else:
            if TYPE2_COUNTRY_YEAR_FALLBACK_PATTERN.fullmatch(candidate_line) or LOG_META_LINE_STRICT_PATTERN.fullmatch(candidate_line) or TYPE2_GENRE_COUNTRY_YEAR_PATTERN.fullmatch(candidate_line) or LOG_META_LINE_PATTERN.search(candidate_line):
                is_meta_like = True
            else:
                if re.search(r'\b(?:19|20)\d{2}\b', candidate_line) and re.search(r'\b(?:' + COUNTRY_HINT_PATTERN + r')\b', candidate_line, re.IGNORECASE):
                    is_meta_like = True

        description_start_idx = candidate_idx + 1 if is_meta_like else candidate_idx

    plot_lines: list[str] = []
    for i in range(description_start_idx, len(metadata_lines)):
        line = (metadata_lines[i] or '').strip()
        if not line:
            continue

        if re.match(r'^\d{1,2}:\d{2}:\d{2}\s+(?:Start|Stop|Video:|Audio:)', line, re.IGNORECASE):
            break
        if re.match(r'^(?:Total\s+Size|avior-go\s+info|VDR-U\b|OriginalPath:|Recorded/Length:|EncodeParams:|Module\s+Results:|Encoder\s+Info:|OutputPath:|Duration:|Parameters:)', line, re.IGNORECASE):
            break

        if TYPE2_COUNTRY_YEAR_FALLBACK_PATTERN.fullmatch(line) or LOG_META_LINE_STRICT_PATTERN.fullmatch(line):
            continue

        plot_lines.append(line)

    if not plot_lines:
        return None

    return " ".join(plot_lines).lower()


# ---------------------------------------------------------------------------
# High-level .txt metadata extractor (primary entry point)
# ---------------------------------------------------------------------------

def has_recording_metadata(txt_meta: dict | None) -> bool:
    """True, wenn `.txt`/`.log` eine Vergleichsbasis für die Score-Bewertung liefern.

    Geprüft werden nur Felder, die `compare_nfo_with_external()` tatsächlich
    auswertet: Jahr, Laufzeit, Plot, Länder und die Metazeilen (`Info=`/
    Description-Metazeile). Ein Dateiname allein reicht für keinen dieser Punkte.

    Bewusst **nicht** gezählt:
    - `channel` (z. B. `ServusTV HD Deutschland (AC3)`) — trägt nichts zur
      Bewertung bei, ist aber in Recorder-/Encoder-Logs fast immer gesetzt.
    - `title` — die Titelähnlichkeit allein erreicht die Annahmeschwelle nie
      (gemessen: nfo_score=3.5 bei threshold=12.0).
    - `genre` — wird von keinem Aufrufer ausgewertet (nur vom Extraktor
      geschrieben); der Non-Movie-Filter arbeitet mit `info_line` /
      `description_meta_line`.

    False bedeutet: es stehen nur Dateiname (Titel, ggf. Originaltitel in
    Klammern) und Jahr zur Verfügung; dann greift der Nur-Dateiname-Modus
    (siehe AGENTS.md §5.1) statt einer Bewertung ohne Vergleichsbasis.
    """
    if not txt_meta:
        return False
    for key in ("year", "duration", "description", "countries", "country",
                "info_line", "description_meta_line"):
        value = txt_meta.get(key)
        if isinstance(value, (list, tuple, set)):
            if any(entry for entry in value):
                return True
        elif value:
            return True
    return False


def extract_txt_metadata(base_path: str) -> dict[str, str | None | list[str]] | None:
    """Extract metadata from the associated .txt file (EPG data).

    Falls back to .log file when no .txt exists.

    Returns dict with keys: title, year, description, duration, channel,
    countries, genre, bracketed_text_from_infoline, info_line,
    description_meta_line.  Missing values are None, [], or "".
    """
    txt_path = base_path + ".txt"
    has_txt = os.path.exists(txt_path)

    if not has_txt:
        # Fallback: .log file in older format
        return _extract_log_metadata(base_path)

    try:
        lines = read_text(txt_path)
    except Exception:
        return _extract_log_metadata(base_path)

    result: dict[str, str | None | list[str]] = {
        "title": None, "year": None, "description": "", "duration": None,
        "channel": None, "countries": [], "genre": None,
        "bracketed_text_from_infoline": None,
        "info_line": "", "description_meta_line": "",
    }

    meta_year, meta_countries, meta_country_keys, info_line, description_meta_line = \
        extract_txt_meta_year_and_countries(lines, strict=True, unmatched_container=None)

    if meta_year is not None:
        result["year"] = meta_year
    if meta_countries:
        result["countries"] = meta_countries
    if info_line:
        result["info_line"] = info_line
    if description_meta_line:
        result["description_meta_line"] = description_meta_line

    # Try to extract genre from info_line or description_meta_line
    for candidate in (info_line, description_meta_line):
        if candidate and result["genre"] is None:
            m_type2 = TYPE2_GENRE_COUNTRY_YEAR_PATTERN.search(candidate)
            if m_type2:
                g = (m_type2.group('genre') or '').strip()
                if g:
                    result["genre"] = g
            else:
                # Also try TIMER_NAME_META_PATTERN for genre
                m_timer = TIMER_NAME_META_PATTERN.search(candidate)
                if m_timer:
                    g = (m_timer.group('genre') or '').strip()
                    if g:
                        result["genre"] = g

    # Extract bracketed text from info_line (skips purely numeric years)
    if info_line and result["bracketed_text_from_infoline"] is None:
        bracketed_match = re.search(r"\(([^)]*)\)", info_line)
        result["bracketed_text_from_infoline"] = _bracketed_title(bracketed_match)

    for line in lines:
        if line.startswith("Title="):
            result["title"] = line.replace("Title=", "", 1).strip()
        elif line.startswith("Description="):
            result["description"] = extract_description(line)
        elif line.startswith("Duration="):
            dur_str = line.replace("Duration=", "", 1).strip()
            m_dur = re.match(r'(\d+):(\d+):(\d+)', dur_str)
            if m_dur:
                result["duration"] = int(m_dur.group(1)) * 60 + int(m_dur.group(2))
            else:
                try:
                    result["duration"] = int(dur_str)
                except ValueError:
                    pass
        elif line.startswith("Channel="):
            result["channel"] = line.replace("Channel=", "", 1).strip()

    # If .txt has no year, use .log as supplement.
    # A missing TXT description must not be replaced by recorder log noise.
    log_meta = _extract_log_metadata(base_path)
    if log_meta:
        if result["year"] is None and log_meta.get("year"):
            result["year"] = log_meta["year"]

    return result


# ---------------------------------------------------------------------------
# Positive-selection movie genre filter (shared by Scraper and add_missing_md)
# ---------------------------------------------------------------------------

# Default positive-selection keywords. A movie_genres.yaml next to the working
# directory (or in the scanned source dir) overrides this list.
DEFAULT_MOVIE_GENRES: list[str] = [
    "spielfilm", "animationsfilm", "experimentalfilm", "kurzfilm", "drama",
    "komödie", "actionfilm", "thriller", "horrorfilm", "science-fiction",
    "fantasyfilm", "liebesfilm", "kriminalfilm", "abenteuerfilm", "western",
    "historienfilm", "kriegsfilm", "musikfilm", "musical", "biografie",
    "mystery", "psychothriller", "heimatfilm", "katastrophenfilm", "fernsehfilm",
]


def load_movie_genres(source_dir: str | None = None) -> list[str] | None:
    """Return the positive-selection genre keywords.

    Reads movie_genres.yaml from <source_dir>/ then ./ when present. When no
    config file exists, returns the DEFAULT_MOVIE_GENRES list. Returns None only
    when an explicit config exists but fails to parse (filter disabled).
    """
    candidates = [os.path.join(source_dir, "movie_genres.yaml")] if source_dir else []
    candidates.append("movie_genres.yaml")
    for candidate_path in candidates:
        if os.path.exists(candidate_path):
            try:
                with open(candidate_path, "r", encoding="utf-8") as fh:
                    data = yaml.safe_load(fh) or {}
                if isinstance(data, list):
                    kw = data
                else:
                    kw = data.get("movie_genres") or []
                parsed = [str(k).strip().lower() for k in (kw or []) if str(k).strip()]
                return parsed if parsed else list(DEFAULT_MOVIE_GENRES)
            except Exception:
                return None
    return list(DEFAULT_MOVIE_GENRES)


def is_movie_genre_match(info_line: str | None, description_meta_line: str | None,
                         movie_genres: list[str] | None) -> bool:
    """Return True when the metadata line matches at least one positive genre keyword.

    A keyword also matches its genre root (minus a trailing '-film'/'film'),
    so 'Abenteuerfilm' also matches a metadata line reading 'Abenteuer'.
    When no metadata line is available, return True (positive selection cannot apply).
    """
    if not movie_genres:
        return True
    meta_line = (
        f"{info_line or ''} {description_meta_line or ''}"
    ).strip()
    if not meta_line:
        return True
    meta_lower = meta_line.lower()
    for kw in movie_genres:
        if kw in meta_lower:
            return True
        root = re.sub(r"-?film$", "", kw)
        if len(root) >= 4 and root in meta_lower:
            return True
    return False
