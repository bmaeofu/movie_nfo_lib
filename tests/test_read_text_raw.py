"""Raw sidecar reading for consumers that need the full text with line breaks."""

from __future__ import annotations

from movie_metadata.text_utils import read_text_raw


def test_read_text_raw_decodes_cp1252_and_normalizes_line_endings(tmp_path) -> None:
    path = tmp_path / "sample.txt"
    path.write_bytes("Grüße\r\nZweite\rZeile".encode("cp1252"))
    assert read_text_raw(path) == "Grüße\nZweite\nZeile"


def test_read_text_raw_prefers_utf8(tmp_path) -> None:
    path = tmp_path / "sample.txt"
    path.write_bytes("Grüße\n".encode("utf-8"))
    assert read_text_raw(path) == "Grüße\n"
