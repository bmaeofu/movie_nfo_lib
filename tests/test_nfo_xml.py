import xml.etree.ElementTree as ET

from movie_metadata.nfo_xml import set_default_to_highest_votes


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
