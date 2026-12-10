"""Unit tests for movie_metadata.metadata."""
import pytest
from movie_metadata.metadata import (
    extract_txt_meta_year_and_countries,
    extract_log_meta_year_and_countries,
    split_country_list,
    canonical_country_keys,
    normalize_country_shorthand_text,
    split_country_list_simple,
    is_probably_episode_filename,
)


class TestExtractTxtMetaYearAndCountries:
    def test_info_line_country_year(self):
        lines = ["Info=(The Insider) - Spielfilm USA 1999", "Description=Plot text"]
        year, countries, keys, info_line, desc_line = extract_txt_meta_year_and_countries(lines)
        assert year == "1999"
        assert "united states of america" in keys

    def test_description_prefix_before_pipe(self):
        lines = ["Description=Historienfilm, Tschechien 2017|Martin Luther schlaegt vor 500 Jahren..."]
        year, countries, keys, info_line, desc_line = extract_txt_meta_year_and_countries(lines)
        assert year == "2017"

    def test_trailing_metadata_after_plot(self):
        lines = ["Description=Plot text|Grossbritannien, 1998"]
        year, countries, keys, info_line, desc_line = extract_txt_meta_year_and_countries(lines)
        assert year == "1998"

    def test_england_1554_not_metadata(self):
        lines = ["Description=England 1554. Unter der Herrschaft der katholischen Koenigin Mary..."]
        year, countries, keys, info_line, desc_line = extract_txt_meta_year_and_countries(lines)
        assert year is None or "1554" not in str(year)

    def test_empty_lines(self):
        year, countries, keys, info_line, desc_line = extract_txt_meta_year_and_countries([])
        assert year is None



    def test_description_narrative_country_year_is_not_metadata(self):
        lines = [
            "Info=",
            "Description=Korea, 1950: Der junge Draufgängertyp Jin-tae ist nach dem Tod des Vaters ...|[16:9] [HD]",
        ]
        year, countries, keys, info_line, desc_line = extract_txt_meta_year_and_countries(lines)
        assert year is None
        assert countries == []
        assert keys == set()

    def test_log_ple_year_and_country(self):
        result = extract_log_meta_year_and_countries(
            ["arte HD 16.05.2011", "01:20..02:50", "Fernsehfilm PLE 2005 (Attente)"],
            split_country_list_func=split_country_list_simple,
        )
        assert result is not None
        year, countries, keys, _genre, original, _line = result
        assert year == "2005"
        assert "ple" in countries
        assert "palestine" in keys
        assert original == "Attente"

    def test_timer_name_title_year_is_not_production_year(self):
        lines = [
            "Device: Tvheadend:9983 20d48b009f 6",
            "Timer Name: Oktoberfest 1900 - 1. Die Vision / 2. Die Zeichen der Zeit",
            "Timer Start: 14/09/2023 23:28:00",
        ]
        result = extract_log_meta_year_and_countries(lines)
        assert result is None or result[0] is None

    def test_timer_name_genre_only_year_is_accepted(self):
        result = extract_log_meta_year_and_countries(["Timer Name: Spielfilm 2019"])
        assert result is not None
        assert result[0] == "2019"
class TestSplitCountryList:
    def test_single(self):
        result = split_country_list("USA")
        assert "usa" in result or "USA" in result

    def test_comma_not_separator(self):
        """Comma is NOT a separator in split_country_list (uses slash/und only)."""
        result = split_country_list("USA, Frankreich")
        assert "usa, frankreich" in result or "USA, Frankreich" in result

    def test_slash_separated(self):
        result = split_country_list("USA/Frankreich")
        assert len(result) >= 2

    def test_empty(self):
        assert split_country_list("") == []


class TestCanonicalCountryKeys:
    def test_usa_maps(self):
        keys = canonical_country_keys(["USA"])
        assert len(keys) >= 1

    def test_germany_maps(self):
        keys = canonical_country_keys(["Deutschland"])
        assert len(keys) >= 1

    def test_empty_list(self):
        assert canonical_country_keys([]) == set()


class TestNormalizeCountryShorthand:
    def test_lowercase(self):
        result = normalize_country_shorthand_text("  USA  ")
        assert result == "usa"

    def test_empty(self):
        assert normalize_country_shorthand_text("") == ""


class TestSplitCountryListSimple:
    def test_comma(self):
        result = split_country_list_simple("USA, Frankreich")
        assert len(result) >= 2

    def test_empty(self):
        assert split_country_list_simple("") == []


class TestIsProbablyEpisode:
    def test_s01e02(self):
        assert is_probably_episode_filename("Series S01E02") is True

    def test_2x07(self):
        assert is_probably_episode_filename("Show 2x07") is True

    def test_parenthesized_episode(self):
        assert is_probably_episode_filename("Show (7)") is True

    def test_year_is_not_episode(self):
        assert is_probably_episode_filename("Film (2011)") is False

    def test_plain_movie(self):
        assert is_probably_episode_filename("The Matrix") is False

    def test_dot_in_title_s01_e01(self):
        # Punkt im Titel (Mr.) darf splitext nicht abschneiden.
        assert is_probably_episode_filename("Der Verdacht des Mr. Whicher (S01_E01)") is True

    def test_dot_in_title_with_extension(self):
        assert is_probably_episode_filename("Der Verdacht des Mr. Whicher (S01_E01).mkv") is True
