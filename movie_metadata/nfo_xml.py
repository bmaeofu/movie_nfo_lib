"""NFO/XML helpers: template loading, tag operations, ratings management, persistence."""

import io
import os
import stat
import datetime
import importlib.resources
import xml.etree.ElementTree as ET
import requests
from dataclasses import replace
from datetime import datetime as dt
from pathlib import Path
from typing import Any

from movie_metadata.config import RunConfig


# ---------------------------------------------------------------------------
# Template path resolution (lazy, replaces __file__-based loading)
# ---------------------------------------------------------------------------

def _get_default_template_path() -> str:
    """Resolve nfo_template.nfo via importlib.resources; fall back to sibling file."""
    try:
        with importlib.resources.path('movie_metadata', 'nfo_template.nfo') as p:
            return str(p)
    except Exception:
        return str(Path(__file__).resolve().with_name('nfo_template.nfo'))


# ---------------------------------------------------------------------------
# Tag-order cache (lazy, replaces eager TEMPLATE_TAG_ORDER global)
# ---------------------------------------------------------------------------

_TEMPLATE_TAG_ORDER_CACHE: list[str] | None = None
_TEMPLATE_TAG_ORDER_PATH: str | None = None


def get_template_tag_order(template_path: str | os.PathLike[str] | None = None) -> list[str]:
    """Return canonical tag order from nfo_template.nfo.

    The result is cached on first call; supply an explicit ``template_path``
    to read a different template (also cached per path).
    """
    global _TEMPLATE_TAG_ORDER_CACHE, _TEMPLATE_TAG_ORDER_PATH

    if template_path is None:
        template_path = _get_default_template_path()

    tp = str(template_path)
    if _TEMPLATE_TAG_ORDER_CACHE is not None and _TEMPLATE_TAG_ORDER_PATH == tp:
        return list(_TEMPLATE_TAG_ORDER_CACHE)

    try:
        tree = ET.parse(tp)
        root = tree.getroot()
        order = [child.tag for child in list(root)]
    except Exception:
        order = []

    _TEMPLATE_TAG_ORDER_CACHE = order
    _TEMPLATE_TAG_ORDER_PATH = tp
    return list(order)


# ---------------------------------------------------------------------------
# Status tags that should appear at the end of the NFO
# ---------------------------------------------------------------------------

STATUS_TAGS_AT_END: set[str] = {
    'nfo_updated',
    'rescrape_status',
    'rescrape_date',
    'plot_sim_score',
    'plot_sim_score_date',
    'plot_sim_score_model',
    'nfostatus',
}


# ---------------------------------------------------------------------------
# XLM indentation & serialization
# ---------------------------------------------------------------------------

def etree_indent(elem: ET.Element, level: int = 0, indent_str: str = "    ") -> None:
    """Pretty-print indentation for an ElementTree element (in-place)."""
    i = "\n" + level * indent_str
    if len(elem):
        if not elem.text or not elem.text.strip():
            elem.text = i + indent_str
        for idx, child in enumerate(elem):
            etree_indent(child, level + 1, indent_str)
            if idx < len(elem) - 1:
                if not child.tail or not child.tail.strip():
                    child.tail = i + indent_str
            else:
                if not child.tail or not child.tail.strip():
                    child.tail = i
    if level == 0:
        elem.tail = "\n"


def write_xml_tree(tree: ET.ElementTree, path: str, encoding: str = 'utf-8') -> None:
    """Write XML tree to file, handling Windows 'Hidden' attribute issue.

    On Windows, open(..., 'wb') fails on Hidden files (CREATE_ALWAYS rejects
    the attribute mismatch).  Workaround: serialize to bytes first, then write
    via 'r+b' + truncate.  If the file is marked read-only, clear that
    attribute and retry once.
    """
    buf = io.BytesIO()
    ET.indent(tree.getroot())
    tree.write(buf, encoding=encoding, xml_declaration=True)
    xml_bytes = buf.getvalue()

    def _write() -> None:
        try:
            with open(path, 'wb') as f:
                f.write(xml_bytes)
        except PermissionError:
            with open(path, 'r+b') as f:
                f.seek(0)
                f.truncate(0)
                f.write(xml_bytes)

    try:
        _write()
    except PermissionError:
        _clear_readonly(path)
        _write()


def _clear_readonly(path: str) -> None:
    """Clear the read-only file attribute (Windows, best effort)."""
    try:
        os.chmod(path, stat.S_IWRITE)
    except Exception:
        pass


def persist_nfo_and_refresh(
    tree: ET.ElementTree,
    nfo_path: str,
    base_path: str,
    root: ET.Element,
    outfile: Any,
    log_file: Any,
    cfg: RunConfig | None = None,
) -> bool:
    """Persist the ElementTree to disk and refresh .plot.txt files.

    Best-effort: do not raise on auxiliary file errors; returns True on
    successful write.
    """
    cfg = cfg or RunConfig()
    try:
        write_xml_tree(tree, nfo_path)
    except Exception as e:
        msg = f'ERROR writing {nfo_path}: {e}'
        print(msg)
        if outfile:
            outfile.write(msg + '\n')
        if log_file:
            log_file.write(msg + '\n')
        return False

    # Refresh .plot.txt via compare_nfo_with_external
    try:
        from movie_metadata.llm import compare_nfo_with_external  # noqa: E402

        refresh_cfg = replace(cfg, write_plot_comparison_data=True, print_score=False)
        compare_nfo_with_external(root, base_path, outfile, log_file, refresh_cfg)
    except Exception as e:
        msg = f'WARNING updating .plot.txt for {base_path}: {e}'
        print(msg)
        if outfile:
            outfile.write(msg + '\n')
        if log_file:
            log_file.write(msg + '\n')

    return True


# ---------------------------------------------------------------------------
# Ratings helpers – parsing, deduplication, lookup, upsert
# ---------------------------------------------------------------------------

def _parse_rating_numbers(rating_elem: ET.Element) -> tuple[float, int]:
    try:
        value = float(rating_elem.findtext('value') or 0)
    except (TypeError, ValueError):
        value = 0.0

    try:
        votes = int((rating_elem.findtext('votes') or '0').replace(',', ''))
    except (TypeError, ValueError, AttributeError):
        votes = 0

    return value, votes


def dedupe_ratings_by_name(ratings_node: ET.Element) -> bool:
    """Remove duplicate <rating> elements with the same normalized name.

    Keeps the entry with: highest votes → is_default → highest value → earliest
    position.  Returns True if any element was removed.
    """
    changed = False
    grouped: dict[str, list[tuple[int, ET.Element]]] = {}

    for idx, rating_elem in enumerate(list(ratings_node.findall('rating'))):
        rating_name = ((rating_elem.get('name') or '').strip()).lower()
        grouped.setdefault(rating_name, []).append((idx, rating_elem))

    for entries in grouped.values():
        if len(entries) <= 1:
            continue

        keep_idx, keep_elem = max(
            entries,
            key=lambda item: (
                _parse_rating_numbers(item[1])[1],
                1 if item[1].get('default') == 'true' else 0,
                _parse_rating_numbers(item[1])[0],
                -item[0],
            ),
        )

        for idx, rating_elem in entries:
            if idx == keep_idx:
                continue
            ratings_node.remove(rating_elem)
            changed = True

    return changed


def get_rating(
    ratings_node: ET.Element, name: str
) -> tuple[ET.Element | None, float, int]:
    """Return the <rating> element, value, and votes for the given name.

    Returns (None, 0.0, 0) when no matching rating is found.
    """
    normalized_name = (name or '').strip().lower()
    if not normalized_name:
        return None, 0.0, 0

    dedupe_ratings_by_name(ratings_node)

    for rating_elem in ratings_node.findall('rating'):
        if (rating_elem.get('name') or '').strip().lower() == normalized_name:
            value, votes = _parse_rating_numbers(rating_elem)
            return rating_elem, value, votes

    return None, 0.0, 0


def upsert_rating(
    ratings_node: ET.Element,
    *,
    name: str,
    max_value: int | str,
    value: float,
    votes: int,
    is_default: bool = False,
) -> tuple[ET.Element, bool, bool]:
    """Insert or update a <rating> child.

    Returns (rating_elem, created, changed).
    """
    dedupe_ratings_by_name(ratings_node)

    rating_elem, _, _ = get_rating(ratings_node, name)
    created = False
    changed = False

    if rating_elem is None:
        attrs: dict[str, str] = {'name': name, 'max': str(max_value)}
        if is_default:
            attrs['default'] = 'true'
        rating_elem = ET.SubElement(ratings_node, 'rating', attrs)
        created = True
        changed = True
    else:
        if (rating_elem.get('name') or '').strip() != str(name):
            rating_elem.set('name', str(name))
            changed = True
        if (rating_elem.get('max') or '').strip() != str(max_value):
            rating_elem.set('max', str(max_value))
            changed = True

        if is_default:
            if rating_elem.get('default') != 'true':
                rating_elem.set('default', 'true')
                changed = True
        elif 'default' in rating_elem.attrib:
            rating_elem.attrib.pop('default', None)
            changed = True

    value_text = f'{float(value):.6f}'
    votes_text = str(int(votes or 0))

    value_elem = rating_elem.find('value')
    if value_elem is None:
        value_elem = ET.SubElement(rating_elem, 'value')
        changed = True
    if (value_elem.text or '').strip() != value_text:
        value_elem.text = value_text
        changed = True

    votes_elem = rating_elem.find('votes')
    if votes_elem is None:
        votes_elem = ET.SubElement(rating_elem, 'votes')
        changed = True
    if (votes_elem.text or '').strip() != votes_text:
        votes_elem.text = votes_text
        changed = True

    return rating_elem, created, changed


# ---------------------------------------------------------------------------
# Element insertion helpers
# ---------------------------------------------------------------------------

def insert_ratings_after_originaltitle(root: ET.Element) -> ET.Element:
    """Ensure a <ratings> element exists directly after <originaltitle>."""
    ratings_node = root.find('ratings')
    originaltitle = root.find('originaltitle')
    if ratings_node is None:
        ratings_node = ET.SubElement(root, 'ratings')
    if originaltitle is not None:
        original_idx = list(root).index(originaltitle)
        current_idx = list(root).index(ratings_node)
        if current_idx != original_idx + 1:
            root.remove(ratings_node)
            root.insert(original_idx + 1, ratings_node)
    return ratings_node


def find_insert_index_before_fileinfo(root: ET.Element) -> int:
    """Return insert position immediately before <fileinfo>, or at the end."""
    children = list(root)
    fileinfo_elem = root.find('fileinfo')
    if fileinfo_elem is None:
        return len(children)
    return list(root).index(fileinfo_elem)


def find_insert_index_by_template(root: ET.Element, tag_name: str) -> int | None:
    """Determine insert index for *tag_name* using the template tag order.

    Strategy:
    - If *tag_name* is present in the template order:
      * Find the first template tag that appears after *tag_name* and exists in
        *root*; insert before that tag.
      * If none found, find the last template tag that appears before
        *tag_name* and exists; insert after that tag.
    - Return ``None`` when no template siblings are present.
    """
    order = get_template_tag_order()
    if not order:
        return None
    try:
        if tag_name in order:
            idx = order.index(tag_name)
            # look for next existing tag after desired position
            for later in order[idx + 1:]:
                existing = root.find(later)
                if existing is not None:
                    return list(root).index(existing)
            # look backwards to insert after previous existing tag
            for earlier in reversed(order[:idx]):
                existing = root.find(earlier)
                if existing is not None:
                    return list(root).index(existing) + 1
            return None
        else:
            return None
    except Exception:
        return None


def get_or_create_tag(
    root: ET.Element,
    tag_name: str,
    *,
    prefer_before_fileinfo: bool = False,
    prefer_at_end: bool = False,
) -> ET.Element:
    """Return the first ``<tag_name>`` child; create and insert if absent.

    Insertion logic:
    - *prefer_at_end* → ``root.append``.
    - *prefer_before_fileinfo* → before ``<fileinfo>`` (if present).
    - otherwise → before the first STATUS_TAGS_AT_END child, or before
      ``<status>``, or at the end.
    """
    elem = root.find(tag_name)
    if elem is None:
        elem = ET.Element(tag_name)
        if prefer_at_end:
            root.append(elem)
        elif prefer_before_fileinfo:
            insert_at = find_insert_index_before_fileinfo(root)
            root.insert(insert_at, elem)
        else:
            status_elem = root.find('status')
            if status_elem is not None:
                root.insert(list(root).index(status_elem), elem)
            else:
                insert_index = None
                for idx, child in enumerate(list(root)):
                    if child.tag in STATUS_TAGS_AT_END:
                        insert_index = idx
                        break
                if insert_index is not None:
                    root.insert(insert_index, elem)
                else:
                    root.append(elem)
    return elem


def set_tag_text(
    root: ET.Element,
    tag_name: str,
    text: str,
    *,
    prefer_before_fileinfo: bool = False,
    prefer_at_end: bool = False,
) -> ET.Element:
    """Create/update ``<tag_name>`` with the given text content."""
    elem = get_or_create_tag(
        root,
        tag_name,
        prefer_before_fileinfo=prefer_before_fileinfo,
        prefer_at_end=prefer_at_end,
    )
    elem.text = text
    return elem


# ---------------------------------------------------------------------------
# NFO building & template population
# ---------------------------------------------------------------------------

def build_nfo_root_from_tmdb_detail(detail: dict[str, Any]) -> ET.Element:
    """Build a minimal ``<movie>`` root from TMDb detail data.

    Used for scoring candidates via ``compare_nfo_with_external`` without
    writing a real NFO file.  Populates: title, originaltitle, year, country,
    runtime, actor/name+role, plot.
    """
    root = ET.Element('movie')

    def _sub(tag: str, text: Any) -> ET.Element:
        e = ET.SubElement(root, tag)
        e.text = str(text) if text is not None else ''
        return e

    _sub('title', detail.get('title') or '')
    _sub('originaltitle', detail.get('original_title') or '')

    release_date = detail.get('release_date') or ''
    year = release_date[:4] if release_date else ''
    _sub('year', year)

    runtime = detail.get('runtime')
    if runtime:
        _sub('runtime', str(runtime))

    _sub('plot', detail.get('overview') or '')

    credits_data = detail.get('credits') or {}

    # Countries
    for pc in (detail.get('production_countries') or []):
        _sub('country', pc.get('name') or pc.get('iso_3166_1') or '')

    # Actors (before <resume>)
    for actor_elem in list(root.findall('actor')):
        root.remove(actor_elem)

    resume_elem = root.find('resume')
    if resume_elem is not None:
        actor_insert_pos = list(root).index(resume_elem)
    else:
        actor_insert_pos = len(root)

    for cast_idx, member in enumerate(credits_data.get('cast') or []):
        if cast_idx >= 15:
            break

        actor_el = ET.Element('actor')
        name_el = ET.SubElement(actor_el, 'name')
        name_el.text = member.get('name') or ''
        role_el = ET.SubElement(actor_el, 'role')
        role_el.text = member.get('character') or ''
        order_el = ET.SubElement(actor_el, 'order')
        order_el.text = str(member.get('order', cast_idx))

        thumb_path = member.get('profile_path')
        if thumb_path:
            thumb_el = ET.SubElement(actor_el, 'thumb')
            thumb_el.text = f'http://image.tmdb.org/t/p/original{thumb_path}'

        root.insert(actor_insert_pos, actor_el)
        actor_insert_pos += 1

    return root


def load_and_populate_nfo_from_template(
    tmdb_detail: dict[str, Any],
    imdb_id: str | None = None,
    template_path: str | os.PathLike[str] | None = None,
) -> ET.Element | None:
    """Load the NFO template and populate it with TMDb detail data.

    Preserves the element order from the template.  Falls back to
    ``build_nfo_root_from_tmdb_detail`` when the template is absent or
    unreadable.

    Args:
        tmdb_detail: TMDb detail data (dict).
        imdb_id: Optional IMDb ID.
        template_path: Override path to the NFO template.  Defaults to the
            bundled ``movie_metadata/nfo_template.nfo``.

    Returns:
        ``ET.Element`` (movie root) or ``None`` on error.
    """
    if template_path is None:
        tp = _get_default_template_path()
    else:
        tp = str(template_path)

    if not os.path.exists(tp):
        return build_nfo_root_from_tmdb_detail(tmdb_detail)

    try:
        tree = ET.parse(tp)
        root = tree.getroot()
    except Exception as e:
        print(f'WARNING: Could not load NFO template {tp}: {e}. Using fallback.')
        return build_nfo_root_from_tmdb_detail(tmdb_detail)

    # Fill fixed text elements in template order
    set_tag_text(root, 'title', tmdb_detail.get('title') or '', prefer_at_end=False)
    set_tag_text(root, 'originaltitle', tmdb_detail.get('original_title') or '', prefer_at_end=False)

    release_date = (tmdb_detail.get('release_date') or '').strip()
    year = release_date[:4] if release_date else ''

    runtime = tmdb_detail.get('runtime')
    if runtime:
        set_tag_text(root, 'runtime', str(runtime), prefer_at_end=False)
    # Artwork: TMDb zuerst, OMDb-Poster als Fallback — jede URL wird vor dem
    # Schreiben geprüft; nicht erreichbare URLs werden verworfen.
    poster_path = (tmdb_detail.get('poster_path') or '').strip()
    poster_candidate = (
        f'https://image.tmdb.org/t/p/original{poster_path}'
        if poster_path
        else (tmdb_detail.get('omdb_poster_url') or '').strip()
    )
    poster_url = _checked_artwork_url(poster_candidate)
    poster_preview = (
        f'https://image.tmdb.org/t/p/w500{poster_path}'
        if poster_path and poster_url
        else poster_url
    )
    thumb_elem = root.find('thumb')
    if poster_url:
        if thumb_elem is None:
            thumb_elem = ET.Element('thumb')
            root.insert(find_insert_index_by_template(root, 'thumb') or 0, thumb_elem)
        thumb_elem.set('aspect', 'poster')
        thumb_elem.set('preview', poster_preview)
        thumb_elem.text = poster_url
    elif thumb_elem is not None:
        thumb_elem.attrib.clear()
        thumb_elem.text = None

    backdrop_path = (tmdb_detail.get('backdrop_path') or '').strip()
    backdrop_candidate = (
        f'https://image.tmdb.org/t/p/original{backdrop_path}' if backdrop_path else ''
    )
    backdrop_url = _checked_artwork_url(backdrop_candidate)
    fanart_elem = root.find('fanart')
    if backdrop_url:
        if fanart_elem is None:
            fanart_elem = ET.Element('fanart')
            root.insert(find_insert_index_by_template(root, 'fanart') or len(root), fanart_elem)
        fanart_thumb = fanart_elem.find('thumb')
        if fanart_thumb is None:
            fanart_thumb = ET.SubElement(fanart_elem, 'thumb')
        fanart_thumb.set('preview', f'https://image.tmdb.org/t/p/w780{backdrop_path}')
        fanart_thumb.text = backdrop_url
    elif fanart_elem is not None:
        fanart_elem.clear()

    set_tag_text(root, 'plot', tmdb_detail.get('overview') or '', prefer_at_end=False)

    tagline = (tmdb_detail.get('tagline') or '').strip()
    if tagline:
        set_tag_text(root, 'tagline', tagline, prefer_at_end=False)

    mpaa = (tmdb_detail.get('mpaa') or '').strip()
    if mpaa:
        set_tag_text(root, 'mpaa', mpaa, prefer_at_end=False)
    # Remove multi-value elements; re-insert before <status>
    # (target order in template: genre, country, credits, director,
    #  premiered, year, status — but keep in sync with existing NFO convention)
    for tag in ('genre', 'country', 'credits', 'director'):
        for elem in list(root.findall(tag)):
            root.remove(elem)

    status_elem = root.find('status')
    if status_elem is not None:
        insert_pos = list(root).index(status_elem)
    else:
        insert_pos = len(root)

    # Genres
    for genre in (tmdb_detail.get('genres') or []):
        genre_name = (genre.get('name') or '').strip()
        if genre_name:
            genre_el = ET.Element('genre')
            genre_el.text = genre_name
            root.insert(insert_pos, genre_el)
            insert_pos += 1

    # Countries
    for pc in (tmdb_detail.get('production_countries') or []):
        country_name = (pc.get('name') or pc.get('iso_3166_1') or '').strip()
        if country_name:
            country_el = ET.Element('country')
            country_el.text = country_name
            root.insert(insert_pos, country_el)
            insert_pos += 1

    # Credits (Screenplay, Writer, Story)
    credits_data = tmdb_detail.get('credits') or {}
    crew = credits_data.get('crew') or []
    for member in crew:
        if member.get('job') in ('Screenplay', 'Writer', 'Story'):
            credits_name = (member.get('name') or '').strip()
            if credits_name:
                credits_el = ET.Element('credits')
                credits_el.text = credits_name
                root.insert(insert_pos, credits_el)
                insert_pos += 1

    # Director
    for member in crew:
        if member.get('job') == 'Director':
            director_name = (member.get('name') or '').strip()
            if director_name:
                director_el = ET.Element('director')
                director_el.text = director_name
                root.insert(insert_pos, director_el)
                insert_pos += 1

    # Premiered / Year
    if release_date:
        set_tag_text(root, 'premiered', release_date, prefer_at_end=False)
    if year:
        set_tag_text(root, 'year', year, prefer_at_end=False)

    # Studio
    studio = (
        (tmdb_detail.get('production_companies') or [{}])[0].get('name', '').strip()
        if tmdb_detail.get('production_companies')
        else ''
    )
    if studio:
        set_tag_text(root, 'studio', studio, prefer_at_end=False)

    # Actors: remove old, insert before <resume>
    for actor_elem in list(root.findall('actor')):
        root.remove(actor_elem)


    resume_elem = root.find('resume')
    if resume_elem is not None:
        actor_insert_pos = list(root).index(resume_elem)
    else:
        actor_insert_pos = len(root)

    for cast_idx, member in enumerate(credits_data.get('cast') or []):
        if cast_idx >= 15:
            break

        actor_el = ET.Element('actor')
        name_el = ET.SubElement(actor_el, 'name')
        name_el.text = member.get('name') or ''
        role_el = ET.SubElement(actor_el, 'role')
        role_el.text = member.get('character') or ''
        order_el = ET.SubElement(actor_el, 'order')
        order_el.text = str(member.get('order', cast_idx))

        thumb_path = member.get('profile_path')
        if thumb_path:
            thumb_el = ET.SubElement(actor_el, 'thumb')
            thumb_el.text = f'http://image.tmdb.org/t/p/original{thumb_path}'

        root.insert(actor_insert_pos, actor_el)
        actor_insert_pos += 1

    return root
def update_missing_artwork_in_nfo(nfo_path: str, tmdb_detail: dict[str, Any]) -> bool:
    """Ergänzt fehlendes Poster/Fanart in einer bestehenden NFO.

    Vorhandene Artwork-Knoten werden nicht überschrieben. Gibt True zurück,
    wenn die Datei geändert und gespeichert wurde.
    """
    try:
        tree = ET.parse(nfo_path)
        root = tree.getroot()
    except (OSError, ET.ParseError):
        return False

    changed = _remove_legacy_movie_thumbs(root)
    poster_path = (tmdb_detail.get('poster_path') or '').strip()
    poster_candidate = (
        f'https://image.tmdb.org/t/p/original{poster_path}'
        if poster_path
        else (tmdb_detail.get('omdb_poster_url') or '').strip()
    )
    poster_url = _checked_artwork_url(poster_candidate)
    thumb = root.find('thumb')
    poster_present = bool(
        thumb is not None
        and thumb.get('aspect') == 'poster'
        and (thumb.text or '').strip()
    )
    if poster_url and not poster_present:
        if thumb is None:
            thumb = ET.Element('thumb')
            root.insert(find_insert_index_by_template(root, 'thumb') or 0, thumb)
        thumb.set('aspect', 'poster')
        thumb.set(
            'preview',
            f'https://image.tmdb.org/t/p/w500{poster_path}' if poster_path else poster_url,
        )
        thumb.text = poster_url
        changed = True

    backdrop_path = (tmdb_detail.get('backdrop_path') or '').strip()
    backdrop_url = _checked_artwork_url(
        f'https://image.tmdb.org/t/p/original{backdrop_path}' if backdrop_path else ''
    )
    fanart = root.find('fanart')
    fanart_thumb = fanart.find('thumb') if fanart is not None else None
    if backdrop_url and (fanart_thumb is None or not (fanart_thumb.text or '').strip()):
        if fanart is None:
            fanart = ET.Element('fanart')
            root.insert(find_insert_index_by_template(root, 'fanart') or len(root), fanart)
        if fanart_thumb is None:
            fanart_thumb = ET.SubElement(fanart, 'thumb')
        fanart_thumb.set('preview', f'https://image.tmdb.org/t/p/w780{backdrop_path}')
        fanart_thumb.text = backdrop_url
        changed = True

    if changed:
        write_xml_tree(tree, nfo_path)
    return changed

#: Veraltete Artwork-Hosts, die nicht mehr geladen werden können.
#: `d3gtl9l2a4fn1j.cloudfront.net` ist der alte TMDb-CDN (vor `image.tmdb.org`).
LEGACY_ARTWORK_HOSTS: tuple[str, ...] = (
    "imgobject.com",
    "ia.media-imdb.com",
    "media-imdb.com",
    "d3gtl9l2a4fn1j.cloudfront.net",
)


def _movie_poster_thumbs(root: ET.Element) -> list[ET.Element]:
    """Direkte Film-Poster (`aspect="poster"`), ohne Set-/Landscape-Artwork."""
    return [
        item for item in root.findall('thumb')
        if (item.get('aspect') or '').strip().lower() == 'poster'
    ]


def _remove_legacy_movie_thumbs(root: ET.Element, changes: list | None = None) -> bool:
    """Entfernt direkte Film-Thumbs mit veraltetem Host; Set-/Actor-Artwork bleibt."""
    changed = False
    for item in root.findall('thumb'):
        url = (item.text or '').strip()
        if any(host in url.lower() for host in LEGACY_ARTWORK_HOSTS):
            root.remove(item)
            changed = True
            if changes is not None:
                changes.append((item.get('aspect') or 'thumb', url, 'entfernt'))
    return changed

def _url_returns_image(url: str | None) -> bool:
    """HTTP-Prüfung: URL liefert tatsächlich ein Bild.

    Prüft ohne Host-Vertrauen — auch `image.tmdb.org` wird angefragt. Veraltete
    Hosts werden ohne Anfrage verworfen.
    """
    lowered = (url or '').lower()
    if not lowered:
        return False
    if any(host in lowered for host in LEGACY_ARTWORK_HOSTS):
        return False
    try:
        response = requests.get(url, stream=True, timeout=10)
        content_type = (response.headers.get("content-type") or "").lower()
        response.close()
        return 200 <= response.status_code < 300 and content_type.startswith("image/")
    except requests.RequestException:
        return False


def _checked_artwork_url(url: str | None) -> str:
    """URL für das Schreiben in die NFO — nur wenn sie erreichbar ist, sonst ''.

    Jede Artwork-URL (TMDb wie OMDb) wird vor dem Schreiben geprüft; was kein
    Bild liefert, wird verworfen statt in die NFO geschrieben.
    """
    candidate = (url or '').strip()
    if candidate and _url_returns_image(candidate):
        return candidate
    return ''


def _artwork_url_is_valid(url: str | None) -> bool:
    if not url:
        return False
    lowered = url.lower()
    # Bei der Bestandsprüfung gelten TMDb-URLs als verlässlich: sie wurden beim
    # Schreiben bereits geprüft, eine HTTP-Anfrage pro NFO wäre unverhältnismäßig.
    if "image.tmdb.org/" in lowered:
        return True
    return _url_returns_image(url)


def artwork_url_is_valid(url: str | None) -> bool:
    """Öffentliche Prüfung: URL erreichbar und liefert ein Bild."""
    return _artwork_url_is_valid(url)


def _movie_artwork_urls(root: ET.Element) -> list[str]:
    """Alle URL-Texte von Film-Thumbs (direkt + `fanart/thumb`), Actor-Thumbs ausgenommen."""
    urls = [(item.text or '').strip() for item in root.findall('thumb')]
    fanart = root.find('fanart')
    if fanart is not None:
        urls.extend((item.text or '').strip() for item in fanart.findall('thumb'))
    return urls


def movie_artwork_issues(root: ET.Element) -> list[str]:
    """Probleme des Film-Artworks als Liste.

    Mögliche Einträge: ``poster_missing``, ``poster_dead``, ``fanart_missing``,
    ``fanart_dead``, ``legacy_artwork``. Leere Liste = Poster und Fanart sind
    vorhanden und erreichbar.
    """
    issues: list[str] = []

    posters = _movie_poster_thumbs(root)
    if not posters:
        issues.append('poster_missing')
    elif not any(_artwork_url_is_valid((item.text or '').strip()) for item in posters):
        issues.append('poster_dead')

    fanart = root.find('fanart')
    fan_thumbs = fanart.findall('thumb') if fanart is not None else []
    if not fan_thumbs:
        issues.append('fanart_missing')
    elif not any(_artwork_url_is_valid((item.text or '').strip()) for item in fan_thumbs):
        issues.append('fanart_dead')

    if any(
        any(host in url.lower() for host in LEGACY_ARTWORK_HOSTS)
        for url in _movie_artwork_urls(root)
    ):
        issues.append('legacy_artwork')

    return issues


def validate_and_update_movie_artwork(
    nfo_path: str,
    tmdb_detail: dict[str, Any],
    omdb_poster_url: str | None = None,
    changes: list | None = None,
) -> bool:
    """Validiert/repariert nur Film-Poster und Fanart; Actor-Thumbs bleiben unverändert.

    Ersatz-URLs werden vor dem Schreiben geprüft. Ungültige vorhandene Einträge
    werden ersetzt oder - ohne gültige Ersatzquelle - entfernt.
    """
    try:
        tree = ET.parse(nfo_path)
        root = tree.getroot()
    except (OSError, ET.ParseError):
        return False
    changed = validate_movie_artwork_root(root, tmdb_detail, omdb_poster_url, changes)
    if changed:
        write_xml_tree(tree, nfo_path)
    return changed



def validate_movie_artwork_root(
    root: ET.Element,
    tmdb_detail: dict[str, Any],
    omdb_poster_url: str | None = None,
    changes: list | None = None,
) -> bool:
    """Prüft/repariert Film-Poster und Fanart in einem XML-Baum.

    TMDb-URLs gelten als verlässlich, OMDb-URLs werden vor der Verwendung
    geprüft. Ungültige Einträge werden ersetzt oder entfernt.
    """
    changed = False

    # --- Poster (alle `aspect="poster"`-Einträge, Set-Artwork ausgenommen) ---
    posters = _movie_poster_thumbs(root)
    valid_poster = next(
        (item for item in posters if _artwork_url_is_valid((item.text or '').strip())),
        None,
    )
    if valid_poster is None:
        tmdb_path = (tmdb_detail.get('poster_path') or '').strip()
        replacement = ''
        preview = ''
        if tmdb_path:
            replacement = _checked_artwork_url(f'https://image.tmdb.org/t/p/original{tmdb_path}')
            if replacement:
                preview = f'https://image.tmdb.org/t/p/w500{tmdb_path}'
        else:
            omdb_candidate = _checked_artwork_url(omdb_poster_url)
            if omdb_candidate:
                replacement = preview = omdb_candidate
        target = posters[0] if posters else None
        old_poster = (target.text or '').strip() if target is not None else ''
        if replacement:
            if target is None:
                target = ET.Element('thumb')
                root.insert(find_insert_index_by_template(root, 'thumb') or 0, target)
            target.set('aspect', 'poster')
            target.set('preview', preview)
            target.text = replacement
            changed = True
            if changes is not None:
                changes.append(('poster', old_poster or '-', replacement))
        for item in posters:
            if item is target and replacement:
                continue
            if not _artwork_url_is_valid((item.text or '').strip()):
                removed_url = (item.text or '').strip()
                root.remove(item)
                changed = True
                if changes is not None:
                    changes.append(('poster', removed_url, 'entfernt'))

    # --- Fanart (alle `fanart/thumb`) ---
    fanart = root.find('fanart')
    fan_thumbs = fanart.findall('thumb') if fanart is not None else []
    if not any(_artwork_url_is_valid((item.text or '').strip()) for item in fan_thumbs):
        backdrop = (tmdb_detail.get('backdrop_path') or '').strip()
        backdrop_url = _checked_artwork_url(
            f'https://image.tmdb.org/t/p/original{backdrop}' if backdrop else ''
        )
        if backdrop_url:
            if fanart is None:
                fanart = ET.Element('fanart')
                root.insert(find_insert_index_by_template(root, 'fanart') or len(root), fanart)
            target = fan_thumbs[0] if fan_thumbs else ET.SubElement(fanart, 'thumb')
            old_fanart = (target.text or '').strip()
            target.set('preview', f'https://image.tmdb.org/t/p/w780{backdrop}')
            target.text = backdrop_url
            changed = True
            if changes is not None:
                changes.append(('fanart', old_fanart or '-', backdrop_url))
        else:
            for item in fan_thumbs:
                removed_url = (item.text or '').strip()
                fanart.remove(item)
                changed = True
                if changes is not None:
                    changes.append(('fanart', removed_url, 'entfernt'))

    # Verbleibende nicht erreichbare Fanart-Thumbs entfernen (z. B. toter Zweit-Eintrag).
    fanart = root.find('fanart')
    if fanart is not None:
        for item in list(fanart.findall('thumb')):
            if _artwork_url_is_valid((item.text or '').strip()):
                continue
            removed_url = (item.text or '').strip()
            fanart.remove(item)
            changed = True
            if changes is not None:
                changes.append(('fanart', removed_url, 'entfernt'))

    if _remove_legacy_movie_thumbs(root, changes):
        changed = True
    return changed
# ---------------------------------------------------------------------------
# Highest-votes default & update-date
# ---------------------------------------------------------------------------

def set_default_to_highest_votes(
    ratings_node: ET.Element,
) -> tuple[bool, str | None, float | None, int | None]:
    """Set the default rating by votes, preferring IMDb then TMDb on ties."""
    ratings = ratings_node.findall('rating')
    if not ratings:
        return False, None, None, None

    def vote_count(rating: ET.Element) -> int:
        try:
            return int((rating.findtext('votes') or '0').replace(',', ''))
        except (ValueError, TypeError):
            return 0

    max_votes = max(vote_count(rating) for rating in ratings)
    top_ratings = [rating for rating in ratings if vote_count(rating) == max_votes]
    preferred_names = ('imdb', 'themoviedb')
    max_rating = next(
        (rating for name in preferred_names for rating in top_ratings if rating.get('name') == name),
        top_ratings[0],
    )

    try:
        max_value = float(max_rating.findtext('value') or 0)
    except (ValueError, TypeError):
        max_value = 0.0

    old_default = next(
        (rating.get('name') for rating in ratings if rating.get('default') == 'true'),
        None,
    )
    for rating in ratings:
        rating.attrib.pop('default', None)
    max_rating.set('default', 'true')
    new_default = max_rating.get('name')
    return old_default != new_default, new_default, max_value, max_votes


def update_nfo_updated_date(root: ET.Element) -> None:
    """Update or create the ``<nfo_updated>`` tag with today's date."""
    today_str = dt.now().strftime('%Y-%m-%d')
    set_tag_text(root, 'nfo_updated', today_str, prefer_at_end=True)


def ratings_map(path: str | os.PathLike[str]) -> dict[str, float | int | None]:
    """IMDb and TheMovieDB rating/votes from an NFO; missing values stay None.

    Uses get_rating internally, so vote-based deduplication has one owner.
    """
    result: dict[str, float | int | None] = {
        "imdb_rating": None,
        "imdb_votes": None,
        "tmdb_rating": None,
        "tmdb_votes": None,
    }
    try:
        root = ET.parse(path).getroot()
    except (OSError, ET.ParseError):
        return result
    ratings_node = root.find('ratings')
    if ratings_node is None:
        return result
    for key, name in (("imdb", "imdb"), ("tmdb", "themoviedb")):
        _element, value, votes = get_rating(ratings_node, name)
        result[f"{key}_rating"] = value or None
        result[f"{key}_votes"] = votes or None
    return result
