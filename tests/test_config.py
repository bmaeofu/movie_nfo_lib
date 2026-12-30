"""Tests for movie_metadata.config defaults."""
from movie_metadata.config import RunConfig


class TestRunConfigDefaults:
    def test_max_year_offset_default_is_2(self):
        # Begrenzter Jahr-Fallback: reduziert wiederholte TMDb-Suchen erheblich.
        assert RunConfig().max_year_offset == 2

    def test_max_year_offset_can_be_overridden(self):
        assert RunConfig(max_year_offset=1).max_year_offset == 1

    def test_plot_llm_threshold_default_is_0_80(self):
        assert RunConfig().plot_llm_threshold == 0.80

    def test_plot_llm_threshold_can_be_overridden(self):
        assert RunConfig(plot_llm_threshold=0.7).plot_llm_threshold == 0.7

    def test_yearless_fallback_default_is_false(self):
        # Jahr-loser TMDB-Fallback ist default AUS (nur via --yearless-fallback aktivierbar).
        assert RunConfig().yearless_fallback is False

    def test_multilevel_query_default_is_false(self):
        # Default ist die neue Einzel-Query-Strategie; die alte per-Jahr nur via --multilevel-query.
        assert RunConfig().multilevel_query is False

    def test_exclude_failed_days_default_is_60(self):
        assert RunConfig().exclude_failed_days == 60

    def test_use_runtime_validation_default_is_false(self):
        assert RunConfig().use_runtime_validation is False

    def test_runtime_tolerance_defaults(self):
        c = RunConfig()
        assert c.runtime_upper_pct == 10
        assert c.runtime_lower_pct_short == 30
        assert c.runtime_lower_pct_mid == 20
        assert c.runtime_lower_pct_long == 15

    def test_delete_scrapefail_marker_default_is_false(self):
        assert RunConfig().delete_scrapefail_marker is False
