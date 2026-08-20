"""Tests for movie_metadata.config defaults."""
from movie_metadata.config import RunConfig


class TestRunConfigDefaults:
    def test_max_year_offset_default_is_2(self):
        # Begrenzter Jahr-Fallback: reduziert wiederholte TMDb-Suchen erheblich.
        assert RunConfig().max_year_offset == 2

    def test_max_year_offset_can_be_overridden(self):
        assert RunConfig(max_year_offset=1).max_year_offset == 1
