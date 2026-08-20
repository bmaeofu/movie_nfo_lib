"""Pure text utilities: file reading, title normalization, similarity, parsing.

All functions extracted from add_rating.py with exact behavior preserved.
"""

import os
import re
import unicodedata
from difflib import SequenceMatcher

def normalize_title(title: str | None) -> str:
    """Lowercase, strip punctuation/whitespace, return empty string for falsy input."""
    if not title:
        return ""
    title = title.lower()
    title = re.sub(r"[^\w\s]", "", title)
    title = re.sub(r"\s+", " ", title)
    return title.strip()


def similarity(a: str | None, b: str) -> float:
    """SequenceMatcher ratio after normalize_title on both inputs.

    Returns 0.0 when `a` is None.
    """
    if a is None:
        return 0
    return SequenceMatcher(None, normalize_title(a), normalize_title(b)).ratio()


def parse_runtime(time_str: str) -> int | None:
    """Parse 'hh:mm' format to minutes.  Returns None on any parse failure."""
    try:
        h, m = map(int, time_str.split(":"))
        return h * 60 + m
    except Exception:
        return None


def read_text(path: str | os.PathLike[str]) -> list[str]:
    """Read a text file with utf-8 → cp1252 → latin-1 fallback.

    Returns a list of stripped, non-empty lines.
    Raises UnicodeDecodeError when no encoding works.
    """
    for enc in ("utf-8", "cp1252", "latin-1"):
        try:
            with open(path, "r", encoding=enc) as f:
                return [l.strip() for l in f if l.strip()]
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("unknown", b"", 0, 1, "No suitable encoding found")


def extract_description(text: str | None) -> str:
    """Extract plain-text description from a 'Description=...' string.

    Strips everything after the first '|' and the first '['.
    Returns empty string for falsy input.
    """
    if not text:
        return ""

    # Everything after '='
    if "=" in text:
        text = text.split("=", 1)[1]

    # Everything before first '['
    text = text.split("[", 1)[0]

    return text.strip()


def has_min_words(text: str | None, min_words: int = 10) -> bool:
    """Return True when `text` contains at least `min_words` word tokens."""
    words = re.findall(r"\b\w+\b", (text or "").strip())
    return len(words) >= min_words


def add_title_candidate(candidates: list[str], raw_title: str | None) -> None:
    """Safely add a candidate string to the list if non-empty and not already present."""
    if raw_title is None:
        return
    value = str(raw_title).strip()
    if value and value not in candidates:
        candidates.append(value)

def add_title_candidate_variants(candidates: list[str], raw_title: str | None) -> None:
    """Add title, hyphen parts, colon-rest, and German umlaut spelling variants."""
    add_title_candidate(candidates, raw_title)
    if raw_title is None:
        return
    value = str(raw_title).strip()
    # Teil nach dem Doppelpunkt als eigenen Suchtitel (z. B. 'Titel: Rest' → 'Rest').
    # Relevant für .txt-Titles wie 'Karl Ploberger: Der Frühling ist wieder da'.
    colon_idx = value.rfind(":")
    if colon_idx != -1:
        add_title_candidate(candidates, value[colon_idx + 1:].strip())
    for part in re.split(r"\s+[-–—:]\s+", value):
        add_title_candidate(candidates, part)
    transliterated = value.translate(str.maketrans({
        "ä": "ae", "ö": "oe", "ü": "ue", "Ä": "Ae", "Ö": "Oe", "Ü": "Ue", "ß": "ss",
    }))
    add_title_candidate(candidates, transliterated)
    ascii_title = re.sub(r"[\u0300-\u036f]", "", unicodedata.normalize("NFKD", value))
    add_title_candidate(candidates, ascii_title)
    for part in re.split(r"\s+[-–—:]\s+", transliterated):
        add_title_candidate(candidates, part)
    for part in re.split(r"\s+[-–—:]\s+", ascii_title):
        add_title_candidate(candidates, part)