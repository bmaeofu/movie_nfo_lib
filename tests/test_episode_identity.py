"""Series + episode name is the only stable episode identity."""

from __future__ import annotations

from movie_metadata.episode_identity import work_identity


def test_episode_markers_are_removed_from_the_work_identity() -> None:
    assert work_identity("Kommissar Freytag (11_39)", "Dora tanzt - Richard hängt") == (
        "Kommissar Freytag - Dora tanzt - Richard hängt"
    )
    assert work_identity("Kommissar Freytag (11/39)", "Dora tanzt - Richard hängt") == (
        "Kommissar Freytag - Dora tanzt - Richard hängt"
    )
    assert work_identity("Watzmann ermittelt (51_60)", "Schnee von gestern") == (
        "Watzmann ermittelt - Schnee von gestern"
    )


def test_a_keep_list_series_keeps_its_episode_marker() -> None:
    """Generic episode names need the number: Smeilingen is on the keep list."""
    assert work_identity("Smeilingen (2_6)", "Ein Dorf wie Du und ich") == (
        "Smeilingen (2_6) - Ein Dorf wie Du und ich"
    )
    assert work_identity("Kabarettgipfel (2_2)", "Wiener Stadthalle, 2022") == (
        "Kabarettgipfel (2_2) - Wiener Stadthalle, 2022"
    )
