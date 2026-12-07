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



def read_text_raw(path: str | os.PathLike[str]) -> str:
    """Read a sidecar as full text with the same encoding fallback as read_text.

    CRLF and lone CR are normalized to LF so log parsing sees one line ending.
    OSError and UnicodeDecodeError propagate; callers decide how to report them.
    """
    for enc in ("utf-8", "cp1252", "latin-1"):
        try:
            with open(path, "r", encoding=enc, newline="") as f:
                return f.read().replace("\r\n", "\n").replace("\r", "\n")
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("unknown", b"", 0, 1, "No suitable encoding found")

def extract_description(text: str | None) -> str:
    """Plain-text description from a single 'Description=...' line.

    Takes everything after the first '=' and drops a trailing bracketed part
    ('[more info]'). The '|' separators inside a DVBViewer description are kept:
    they split the metadata prefix ('USA 2003') from the plot, and callers pick
    the segment they need. Returns empty string for falsy input.

    This is a ONE-line helper - for a whole .txt/.log file use
    ``movie_metadata.metadata.epg_description``.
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

# Generische Untertitel-Füller, die als Suchbegriff keinen Sinn ergeben (z. B. 'Der Film').
_GENERIC_TITLE_PARTS = {
    "der film", "der trailer", "der kurzfilm", "der fernsehfilm", "der abendfüllende film",
    "die serie", "die miniserie", "der zweiteiler", "der mehrteiler", "der pilot",
    "das special", "die dokumentation", "der trailer",
    "teil 1", "teil 2", "teil 3", "teil i", "teil ii", "teil iii",
    "part 1", "part 2", "part 3", "part i", "part ii",
    "folge 1", "folge 2", "folge 3", "staffel 1", "staffel 2",
}

def _is_generic_title_part(part: str) -> bool:
    return normalize_title(part) in _GENERIC_TITLE_PARTS

def _add_split_parts(candidates: list[str], value: str) -> None:
    """Fügt durch '-/:/–' getrennte Teile hinzu, aber keine generischen Füller."""
    for part in re.split(r"\s+[-–—:]\s+", value):
        if not _is_generic_title_part(part):
            add_title_candidate(candidates, part)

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
        rest = value[colon_idx + 1:].strip()
        if not _is_generic_title_part(rest):
            add_title_candidate(candidates, rest)
    _add_split_parts(candidates, value)
    transliterated = value.translate(str.maketrans({
        "ä": "ae", "ö": "oe", "ü": "ue", "Ä": "Ae", "Ö": "Oe", "Ü": "Ue", "ß": "ss",
    }))
    add_title_candidate(candidates, transliterated)
    ascii_title = re.sub(r"[\u0300-\u036f]", "", unicodedata.normalize("NFKD", value))
    add_title_candidate(candidates, ascii_title)
    _add_split_parts(candidates, transliterated)
    _add_split_parts(candidates, ascii_title)

#: Jahres-Erkennung im Dateinamen (1888 = frühester Film, +2 Jahre Puffer für Ankündigungen).
_YEAR_IN_NAME_RE = re.compile(r"(?<!\d)(1[89]\d{2}|20\d{2})(?!\d)")


def year_from_filename(name: str) -> int | None:
    """Liest ein Produktionsjahr aus einem Dateinamen.

    Bevorzugt ein Klammer-Jahr (`Dogma (1999).mkv`), sonst das letzte
    Jahres-Vorkommen im Rumpf (`Film 1967.mkv`). Klammer-Inhalte, die kein
    plausibles Jahr sind (z. B. Originaltitel `(Mùi du du xanh)`), werden
    ignoriert.
    """
    stem = re.split(r"[\\/]", name or "")[-1]
    stem = os.path.splitext(stem)[0]

    for value in reversed(re.findall(r"\((\d{4})\)", stem)):
        year = int(value)
        if 1888 <= year <= 2100:
            return year

    matches = _YEAR_IN_NAME_RE.findall(stem)
    if matches:
        year = int(matches[-1])
        if 1888 <= year <= 2100:
            return year
    return None


#: Klammer-Tags von Recordern/Encodern — kein Originaltitel, sondern Qualitäts-Angabe.
#: Beispiele: `(HD)`, `(SD)`, `(UHD)`, `(4K)`, `(1080p)`, `(720i)`, `(1080p, ac3)`, `(720p, 5.1)`.
QUALITY_TAG_RE = re.compile(
    r"\s*\((?:sd|hd|uhd|4k|\d{3,4}[pi])(?:\s*,\s*[a-z0-9. ]+)?\)\s*$",
    re.IGNORECASE,
)

#: Inhalt eines Qualitäts-Tags ohne Klammern (für die Prüfung einzelner Klammern).
_QUALITY_TAG_INNER_RE = re.compile(
    r"(?:sd|hd|uhd|4k|\d{3,4}[pi])(?:\s*,\s*[a-z0-9. ]+)?",
    re.IGNORECASE,
)


def strip_quality_tags(text: str | None) -> str:
    """Entfernt abschließende Qualitäts-Tags aus einem Namen.

    `Film (1999) (1080p)` → `Film (1999)`; mehrere Tags hintereinander werden
    alle entfernt. Betrifft nur den Namen, nicht Verzeichnisse oder Dateiendung.
    """
    value = (text or "").strip()
    while True:
        cleaned = QUALITY_TAG_RE.sub("", value).strip()
        if cleaned == value:
            return value
        value = cleaned


def is_quality_tag(value: str | None) -> bool:
    """True, wenn der Klammerinhalt eine Qualitäts-Angabe ist (z. B. 'HD', '1080p, ac3')."""
    inner = (value or "").strip()
    return bool(inner) and bool(_QUALITY_TAG_INNER_RE.fullmatch(inner))


def original_title_from_brackets(text: str | None) -> str | None:
    """Erster Klammer-Ausdruck, der ein Originaltitel sein kann.

    Übersprungen werden reine Ziffern (Jahr) und Qualitäts-Tags (`(HD)`,
    `(1080p)`, `(4K, hdr)` …) — diese sind keine alternativen Suchtitel.
    """
    for match in re.finditer(r"\(([^)]*)\)", text or ""):
        value = match.group(1).strip()
        if not value or value.isdigit() or is_quality_tag(value):
            continue
        return value
    return None
