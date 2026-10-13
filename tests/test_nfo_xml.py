import xml.etree.ElementTree as ET

import pytest

from movie_metadata import nfo_xml
from movie_metadata.nfo_xml import set_default_to_highest_votes


@pytest.fixture(autouse=True)
def _offline_artwork_check(monkeypatch):
    """Erreichbarkeitsprüfung offline und deterministisch.

    Bildet die Produktionsregel nach: veraltete Hosts werden verworfen, alles
    andere gilt als erreichbar. Tests mit toten URLs überschreiben das gezielt.
    """
    def fake(url: str | None) -> bool:
        lowered = (url or '').lower()
        if not lowered:
            return False
        return not any(host in lowered for host in nfo_xml.LEGACY_ARTWORK_HOSTS)

    monkeypatch.setattr(nfo_xml, "_url_returns_image", fake)


def test_source_rating_wins_tie_with_existing_default() -> None:
    ratings = ET.fromstring(
        '<ratings>'
        '<rating name="default" default="true"><value>7.1</value><votes>48</votes></rating>'
        '<rating name="imdb"><value>7.1</value><votes>48</votes></rating>'
        '<rating name="themoviedb"><value>7.0</value><votes>1</votes></rating>'
        '</ratings>'
    )

    changed, name, value, votes = set_default_to_highest_votes(ratings)

    assert (changed, name, value, votes) == (True, "imdb", 7.1, 48)
    assert ratings.find('rating[@name="default"]').get('default') is None
    assert ratings.find('rating[@name="imdb"]').get('default') == 'true'


def test_imdb_wins_tie_with_themoviedb() -> None:
    ratings = ET.fromstring(
        '<ratings>'
        '<rating name="themoviedb"><value>7.0</value><votes>48</votes></rating>'
        '<rating name="imdb"><value>7.1</value><votes>48</votes></rating>'
        '</ratings>'
    )

    _, name, _, _ = set_default_to_highest_votes(ratings)

    assert name == "imdb"
    assert ratings.find('rating[@name="imdb"]').get('default') == 'true'


def test_non_tied_highest_votes_still_wins() -> None:
    ratings = ET.fromstring(
        '<ratings>'
        '<rating name="imdb"><value>7.1</value><votes>48</votes></rating>'
        '<rating name="themoviedb"><value>7.0</value><votes>49</votes></rating>'
        '</ratings>'
    )

    _, name, _, _ = set_default_to_highest_votes(ratings)

    assert name == "themoviedb"

from movie_metadata.nfo_xml import load_and_populate_nfo_from_template


def test_template_population_writes_tmdb_poster_and_fanart(tmp_path) -> None:
    template = tmp_path / 'template.nfo'
    template.write_text(
        '<movie><title /><thumb /><fanart><thumb /></fanart></movie>',
        encoding='utf-8',
    )
    root = load_and_populate_nfo_from_template(
        {
            'title': 'Example',
            'poster_path': '/poster.jpg',
            'backdrop_path': '/backdrop.jpg',
        },
        template_path=template,
    )
    assert root is not None
    poster = root.find('thumb')
    fanart = root.find('fanart/thumb')
    assert poster is not None
    assert poster.get('aspect') == 'poster'
    assert poster.get('preview') == 'https://image.tmdb.org/t/p/w500/poster.jpg'
    assert poster.text == 'https://image.tmdb.org/t/p/original/poster.jpg'
    assert fanart is not None
    assert fanart.get('preview') == 'https://image.tmdb.org/t/p/w780/backdrop.jpg'
    assert fanart.text == 'https://image.tmdb.org/t/p/original/backdrop.jpg'


def test_template_population_does_not_emit_missing_artwork_urls(tmp_path) -> None:
    template = tmp_path / 'template.nfo'
    template.write_text(
        '<movie><thumb old="value">old</thumb><fanart><thumb>old</thumb></fanart></movie>',
        encoding='utf-8',
    )
    root = load_and_populate_nfo_from_template({}, template_path=template)
    assert root is not None
    assert root.find('thumb').attrib == {}
    assert not root.findtext('thumb')
    assert not root.findtext('fanart/thumb')

def test_artwork_update_treats_thumb_without_poster_aspect_as_missing(tmp_path) -> None:
    from movie_metadata.nfo_xml import update_missing_artwork_in_nfo

    nfo = tmp_path / "legacy.nfo"
    nfo.write_text(
        '<movie><thumb>https://old.example/poster.jpg</thumb><fanart /></movie>',
        encoding='utf-8',
    )
    changed = update_missing_artwork_in_nfo(
        str(nfo), {"poster_path": "/new.jpg", "backdrop_path": None}
    )
    assert changed is True
    root = ET.parse(nfo).getroot()
    poster = root.find('thumb')
    assert poster is not None
    assert poster.get('aspect') == 'poster'
    assert poster.text == 'https://image.tmdb.org/t/p/original/new.jpg'

def test_artwork_update_removes_extra_direct_movie_thumbs(tmp_path) -> None:
    from movie_metadata.nfo_xml import validate_and_update_movie_artwork

    nfo = tmp_path / "duplicates.nfo"
    nfo.write_text(
        '<movie><thumb aspect="poster">https://image.tmdb.org/t/p/original/a.jpg</thumb>'
        '<thumb>http://imgobject.com/old.jpg</thumb><fanart /></movie>',
        encoding='utf-8',
    )
    assert validate_and_update_movie_artwork(str(nfo), {"poster_path": "/a.jpg"}) is True
    root = ET.parse(nfo).getroot()
    assert len(root.findall('thumb')) == 1
    assert root.find('thumb').get('aspect') == 'poster'


def test_artwork_update_replaces_legacy_url_and_reports_change(tmp_path) -> None:
    from movie_metadata.nfo_xml import validate_and_update_movie_artwork

    nfo = tmp_path / "legacy_host.nfo"
    nfo.write_text(
        '<movie><thumb aspect="poster" '
        'preview="https://ia.media-imdb.com/images/OLD.jpg">'
        'https://ia.media-imdb.com/images/OLD.jpg</thumb><fanart /></movie>',
        encoding='utf-8',
    )
    changed = validate_and_update_movie_artwork(
        str(nfo),
        {"poster_path": "/new.jpg", "backdrop_path": None},
        None,
    )
    assert changed is True
    root = ET.parse(nfo).getroot()
    assert root.findtext('thumb') == "https://image.tmdb.org/t/p/original/new.jpg"


def test_artwork_update_keeps_set_and_multiple_poster_entries(tmp_path) -> None:
    from movie_metadata.nfo_xml import validate_and_update_movie_artwork

    nfo = tmp_path / "set_artwork.nfo"
    nfo.write_text(
        '<movie>'
        '<thumb aspect="set.poster">https://image.tmdb.org/t/p/original/set.jpg</thumb>'
        '<thumb aspect="set.fanart">https://image.tmdb.org/t/p/original/setf.jpg</thumb>'
        '<thumb aspect="poster">https://image.tmdb.org/t/p/original/p1.jpg</thumb>'
        '<thumb aspect="poster">https://image.tmdb.org/t/p/original/p2.jpg</thumb>'
        '<thumb aspect="landscape">https://image.tmdb.org/t/p/original/l1.jpg</thumb>'
        '<fanart><thumb>https://image.tmdb.org/t/p/original/f1.jpg</thumb></fanart>'
        '</movie>',
        encoding='utf-8',
    )
    changed = validate_and_update_movie_artwork(
        str(nfo), {"poster_path": None, "backdrop_path": None}
    )
    assert changed is False
    root = ET.parse(nfo).getroot()
    assert len(root.findall('thumb')) == 5
    assert root.find('fanart').findall('thumb')


def test_artwork_update_removes_only_legacy_thumb_among_many(tmp_path) -> None:
    from movie_metadata.nfo_xml import validate_and_update_movie_artwork

    nfo = tmp_path / "mixed.nfo"
    nfo.write_text(
        '<movie>'
        '<thumb aspect="set.poster">https://image.tmdb.org/t/p/original/set.jpg</thumb>'
        '<thumb aspect="poster">https://image.tmdb.org/t/p/original/ok.jpg</thumb>'
        '<thumb aspect="poster">http://cf2.imgobject.com/t/p/original/old.jpg</thumb>'
        '<fanart><thumb>https://image.tmdb.org/t/p/original/f1.jpg</thumb></fanart>'
        '</movie>',
        encoding='utf-8',
    )
    assert validate_and_update_movie_artwork(
        str(nfo), {"poster_path": None, "backdrop_path": None}
    ) is True
    root = ET.parse(nfo).getroot()
    thumbs = [t.get('aspect') for t in root.findall('thumb')]
    assert 'set.poster' in thumbs
    assert thumbs.count('poster') == 1


def test_artwork_update_reports_recorded_changes(tmp_path) -> None:
    from movie_metadata.nfo_xml import validate_movie_artwork_root
    import xml.etree.ElementTree as ET

    root = ET.fromstring(
        '<movie>'
        '<thumb aspect="poster">http://cf2.imgobject.com/old.jpg</thumb>'
        '</movie>'
    )
    changes: list = []
    assert validate_movie_artwork_root(
        root, {"poster_path": "/new.jpg", "backdrop_path": None}, None, changes
    ) is True
    assert changes
    kind, old_value, new_value = changes[0]
    assert kind == 'poster'
    assert 'imgobject.com' in old_value
    assert new_value == 'https://image.tmdb.org/t/p/original/new.jpg'


def test_new_fanart_uses_template_order(tmp_path) -> None:
    import xml.etree.ElementTree as ET
    from movie_metadata.nfo_xml import validate_movie_artwork_root

    root = ET.fromstring(
        '<movie><title>T</title><thumb aspect="poster">'
        'https://image.tmdb.org/t/p/original/p.jpg</thumb>'
        '<playcount>0</playcount></movie>'
    )
    assert validate_movie_artwork_root(
        root, {"poster_path": None, "backdrop_path": "/b.jpg"}
    ) is True
    tags = [child.tag for child in root]
    assert tags.index('fanart') == tags.index('thumb') + 1
    assert tags.index('fanart') < tags.index('playcount')


def test_artwork_update_removes_invalid_entry_without_source(tmp_path) -> None:
    from movie_metadata.nfo_xml import validate_and_update_movie_artwork

    nfo = tmp_path / "dead_poster.nfo"
    nfo.write_text(
        '<movie><thumb aspect="poster" '
        'preview="https://ia.media-imdb.com/images/OLD.jpg">'
        'https://ia.media-imdb.com/images/OLD.jpg</thumb><fanart /></movie>',
        encoding='utf-8',
    )
    changed = validate_and_update_movie_artwork(
        str(nfo),
        {"poster_path": None, "backdrop_path": None},
        "https://ia.media-imdb.com/images/ALSO_DEAD.jpg",
    )
    assert changed is True
    root = ET.parse(nfo).getroot()
    assert root.find('thumb') is None


def test_movie_artwork_issues_flags_old_tmdb_cloudfront_host() -> None:
    import xml.etree.ElementTree as ET
    from movie_metadata.nfo_xml import movie_artwork_issues

    root = ET.fromstring(
        '<movie>'
        '<thumb aspect="poster" preview="http://d3gtl9l2a4fn1j.cloudfront.net/t/p/w500/a.jpg">'
        'http://d3gtl9l2a4fn1j.cloudfront.net/t/p/original/a.jpg</thumb>'
        '<fanart><thumb>http://d3gtl9l2a4fn1j.cloudfront.net/t/p/original/b.jpg</thumb></fanart>'
        '</movie>'
    )

    issues = movie_artwork_issues(root)
    assert 'poster_dead' in issues
    assert 'fanart_dead' in issues
    assert 'legacy_artwork' in issues


def test_movie_artwork_issues_empty_for_reachable_tmdb_artwork() -> None:
    import xml.etree.ElementTree as ET
    from movie_metadata.nfo_xml import movie_artwork_issues

    root = ET.fromstring(
        '<movie>'
        '<thumb aspect="poster">https://image.tmdb.org/t/p/original/p.jpg</thumb>'
        '<fanart><thumb>https://image.tmdb.org/t/p/original/f.jpg</thumb></fanart>'
        '</movie>'
    )

    assert movie_artwork_issues(root) == []


def test_artwork_update_replaces_old_tmdb_cloudfront_poster(tmp_path) -> None:
    from movie_metadata.nfo_xml import validate_and_update_movie_artwork

    nfo = tmp_path / "cloudfront.nfo"
    nfo.write_text(
        '<movie>'
        '<thumb aspect="poster">'
        'http://d3gtl9l2a4fn1j.cloudfront.net/t/p/original/old.jpg</thumb>'
        '<fanart>'
        '<thumb>http://d3gtl9l2a4fn1j.cloudfront.net/t/p/original/b1.jpg</thumb>'
        '<thumb>http://d3gtl9l2a4fn1j.cloudfront.net/t/p/original/b2.jpg</thumb>'
        '</fanart>'
        '</movie>',
        encoding='utf-8',
    )

    assert validate_and_update_movie_artwork(
        str(nfo), {"poster_path": "/new.jpg", "backdrop_path": "/back.jpg"}
    ) is True

    root = ET.parse(nfo).getroot()
    assert root.findtext('thumb') == "https://image.tmdb.org/t/p/original/new.jpg"
    fan_thumbs = root.find('fanart').findall('thumb')
    assert len(fan_thumbs) == 1
    assert fan_thumbs[0].text == "https://image.tmdb.org/t/p/original/back.jpg"


DEAD_AMAZON_POSTER = (
    'https://m.media-amazon.com/images/M/MV5BYWY0MjdkMTAtZGIyMy00MGFmLWJjMTMt'
    'MTIyYjRmMDNjNjlhXkEyXkFqcGdeQXVyMDM1MzIyMQ@@._V1_SX300.jpg'
)


def test_template_population_rejects_unreachable_omdb_poster(tmp_path, monkeypatch) -> None:
    from movie_metadata import nfo_xml

    monkeypatch.setattr(nfo_xml, "_url_returns_image", lambda _url: False)
    template = tmp_path / 'template.nfo'
    template.write_text(
        '<movie><thumb>alt</thumb><fanart><thumb>alt</thumb></fanart></movie>',
        encoding='utf-8',
    )

    root = load_and_populate_nfo_from_template(
        {'title': 'Die Konferenz', 'omdb_poster_url': DEAD_AMAZON_POSTER},
        template_path=template,
    )

    assert root is not None
    assert not root.findtext('thumb')
    assert not root.findtext('fanart/thumb')


def test_artwork_update_rejects_unreachable_omdb_poster(tmp_path, monkeypatch) -> None:
    from movie_metadata import nfo_xml
    from movie_metadata.nfo_xml import update_missing_artwork_in_nfo

    monkeypatch.setattr(nfo_xml, "_url_returns_image", lambda _url: False)
    nfo = tmp_path / "dead_omdb.nfo"
    nfo.write_text('<movie><fanart /></movie>', encoding='utf-8')

    changed = update_missing_artwork_in_nfo(str(nfo), {'omdb_poster_url': DEAD_AMAZON_POSTER})

    assert changed is False
    root = ET.parse(nfo).getroot()
    assert not root.findtext('thumb')


def test_template_population_rejects_dead_tmdb_artwork(tmp_path, monkeypatch) -> None:
    """Auch TMDb-URLs werden vor dem Schreiben geprüft (Anforderung: kein toter Link in der NFO)."""
    monkeypatch.setattr(nfo_xml, "_url_returns_image", lambda _url: False)
    template = tmp_path / 'template.nfo'
    template.write_text(
        '<movie><thumb>alt</thumb><fanart><thumb>alt</thumb></fanart></movie>',
        encoding='utf-8',
    )

    root = load_and_populate_nfo_from_template(
        {'title': 'Tot', 'poster_path': '/dead.jpg', 'backdrop_path': '/dead_back.jpg'},
        template_path=template,
    )

    assert root is not None
    assert not root.findtext('thumb')
    assert not root.findtext('fanart/thumb')


def test_template_population_checks_each_url_once(tmp_path, monkeypatch) -> None:
    """Pro Bild genau eine Prüfung: Original geprüft, Vorschau aus demselben Pfad abgeleitet."""
    calls: list[str] = []

    def record(url: str | None) -> bool:
        calls.append(url or '')
        return True

    monkeypatch.setattr(nfo_xml, "_url_returns_image", record)
    template = tmp_path / 'template.nfo'
    template.write_text('<movie><thumb /><fanart><thumb /></fanart></movie>', encoding='utf-8')

    root = load_and_populate_nfo_from_template(
        {'poster_path': '/poster.jpg', 'backdrop_path': '/backdrop.jpg'},
        template_path=template,
    )

    assert calls == [
        'https://image.tmdb.org/t/p/original/poster.jpg',
        'https://image.tmdb.org/t/p/original/backdrop.jpg',
    ]
    assert root.find('thumb').get('preview') == 'https://image.tmdb.org/t/p/w500/poster.jpg'
    assert root.findtext('thumb') == 'https://image.tmdb.org/t/p/original/poster.jpg'


def test_artwork_update_rejects_dead_tmdb_poster(tmp_path, monkeypatch) -> None:
    """Reparatur schreibt nur erreichbare Ersatz-URLs."""
    from movie_metadata.nfo_xml import update_missing_artwork_in_nfo

    monkeypatch.setattr(nfo_xml, "_url_returns_image", lambda _url: False)
    nfo = tmp_path / "dead_tmdb.nfo"
    nfo.write_text('<movie><fanart /></movie>', encoding='utf-8')

    changed = update_missing_artwork_in_nfo(str(nfo), {'poster_path': '/dead.jpg'})

    assert changed is False
    assert not ET.parse(nfo).getroot().findtext('thumb')


def test_validator_drops_poster_when_replacement_is_dead(tmp_path, monkeypatch) -> None:
    """Totes Ersatz-Artwork wird verworfen; unerreichbares Poster wird entfernt."""
    from movie_metadata.nfo_xml import validate_and_update_movie_artwork

    monkeypatch.setattr(nfo_xml, "_url_returns_image", lambda _url: False)
    nfo = tmp_path / "replacement_dead.nfo"
    nfo.write_text(
        '<movie><thumb aspect="poster">http://imgobject.com/old.jpg</thumb><fanart /></movie>',
        encoding='utf-8',
    )

    changed = validate_and_update_movie_artwork(str(nfo), {'poster_path': '/dead.jpg'})

    assert changed is True
    assert not ET.parse(nfo).getroot().findtext('thumb')


def test_year_from_filename_variants() -> None:
    from movie_metadata.text_utils import year_from_filename

    assert year_from_filename("Dogma (1999).mkv") == 1999
    assert year_from_filename("Der Duft der grünen Papaya (Mùi du du xanh) (1993).mkv") == 1993
    assert year_from_filename("Film 1967.mkv") == 1967
    assert year_from_filename("Ohne Jahr.mkv") is None


def test_has_recording_metadata_requires_scoreable_fields() -> None:
    from movie_metadata.metadata import has_recording_metadata

    assert has_recording_metadata(None) is False
    assert has_recording_metadata({}) is False
    assert has_recording_metadata({"title": None, "description": "", "countries": []}) is False
    # Nicht als Vergleichsbasis gewertet:
    assert has_recording_metadata({"title": "Dogma"}) is False
    assert has_recording_metadata({"channel": "ServusTV HD Deutschland (AC3)"}) is False
    assert has_recording_metadata({"genre": "Spielfilm"}) is False
    # Vergleichsbasis vorhanden:
    assert has_recording_metadata({"description": "Plot"}) is True
    assert has_recording_metadata({"countries": ["USA"]}) is True
    assert has_recording_metadata({"year": 1999}) is True
    assert has_recording_metadata({"duration": 112}) is True
    assert has_recording_metadata({"info_line": "Spielfilm USA 1999"}) is True
def test_plot_score_model_follows_plot_score_in_template_order():
    order = nfo_xml.get_template_tag_order()

    assert order.index("plot_sim_score_model") == order.index("plot_sim_score_date") + 1
    assert "plot_sim_score_model" in nfo_xml.STATUS_TAGS_AT_END
