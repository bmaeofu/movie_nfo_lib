"""Plot-comparison report accuracy for cached scores and fallback models."""
from __future__ import annotations

import io
from datetime import date
import xml.etree.ElementTree as ET

from movie_metadata import llm
from movie_metadata.config import RunConfig


def _write_inputs(tmp_path, *, cached_score: bool) -> tuple[ET.Element, str]:
    base = tmp_path / "La main du diable"
    (tmp_path / "La main du diable.txt").write_text(
        "Description=Une femme découvre un secret inquiétant et cherche à sauver sa famille.\n",
        encoding="utf-8",
    )
    cached_tags = (
        f"<plot_sim_score>0.9500</plot_sim_score><plot_sim_score_date>{date.today():%Y-%m-%d}</plot_sim_score_date>"
        if cached_score
        else ""
    )
    root = ET.fromstring(
        "<movie><title>La main du diable</title><year>1943</year>"
        "<plot>In 1942, a woman discovers a disturbing secret and struggles to protect her family.</plot>"
        f"{cached_tags}</movie>"
    )
    return root, str(base)


def _config() -> RunConfig:
    return RunConfig(
        use_plot_similarity=True,
        low_score_threshold=1_000_000,
        llm_candidate_min_score=0,
        max_days_plot=30,
        write_plot_comparison_data=True,
    )


def test_cached_score_report_explains_reuse_even_without_score_logging(tmp_path, monkeypatch):
    root, base = _write_inputs(tmp_path, cached_score=True)

    def unexpected_llm_call(*_args, **_kwargs):
        raise AssertionError("A fresh LLM call is not expected for a current cached score")

    monkeypatch.setattr(llm, "smart_compare_cached", unexpected_llm_call)
    result = llm.compare_nfo_with_external(
        root,
        base,
        io.StringIO(),
        io.StringIO(),
        _config(),
        plot_report_used_instance=llm.FALLBACK,
        plot_report_used_model="gemma3:4b-it-q4_K_M",
        plot_report_used_time="0.542s",
    )

    report = (tmp_path / "La main du diable.plot.txt").read_text(encoding="utf-8")
    assert result[3] == "cached"
    assert result[4] == f"Reusing plot similarity score from an earlier comparison in this run with model gemma3:4b-it-q4_K_M; Time deepcompare: 0.542s dated {date.today():%Y-%m-%d}"
    assert "Time deepcompare: 0.542s" in report
    header = report.splitlines()[0]
    assert "Requested Deep Model:" in header
    assert f"Used Instance: {llm.FALLBACK}" in header
    assert "Used Model: gemma3:4b-it-q4_K_M" in header
    assert "Deep Model: gemma3:4b-it-q4_K_M" not in header


def test_report_names_model_used_on_fallback_instance(tmp_path, monkeypatch):
    root, base = _write_inputs(tmp_path, cached_score=False)
    fallback_model = "gemma3:4b-it-q4_K_M"
    monkeypatch.setattr(llm, "active_client_key", llm.FALLBACK)
    monkeypatch.setitem(
        llm.CLIENTS[llm.FALLBACK],
        "base_url",
        "https://user:secret@fallback.example:11435/v1?token=hidden",
    )
    monkeypatch.setitem(llm.CLIENTS[llm.FALLBACK], "model", fallback_model)
    monkeypatch.setattr(llm, "smart_compare_cached", lambda *_args, **_kwargs: (0.95, "same plot"))

    llm.compare_nfo_with_external(root, base, io.StringIO(), io.StringIO(), _config())

    report = (tmp_path / "La main du diable.plot.txt").read_text(encoding="utf-8")
    assert f"Used Instance: {llm.FALLBACK}" in report.splitlines()[0]
    assert "Used URL: https://fallback.example:11435/v1" in report.splitlines()[0]
    assert "user:secret@" not in report
    assert "token=hidden" not in report
    assert f"Used Model: {fallback_model}" in report.splitlines()[0]


def test_cached_comparison_reports_original_instance_after_router_switch(tmp_path, monkeypatch):
    root, base = _write_inputs(tmp_path, cached_score=False)
    monkeypatch.setattr(llm, "active_client_key", llm.FALLBACK)
    monkeypatch.setitem(llm.CLIENTS[llm.PREFERRED], "base_url", "https://primary.example/v1")
    monkeypatch.setattr(
        llm,
        "smart_compare_cached",
        lambda *_args, **_kwargs: (
            0.95,
            f"Deep model used: original-model\nDeep instance used: {llm.PREFERRED}\n",
        ),
    )
    outfile = io.StringIO()
    llm.compare_nfo_with_external(root, base, outfile, io.StringIO(), _config())
    header = (tmp_path / "La main du diable.plot.txt").read_text(encoding="utf-8").splitlines()[0]
    assert f"Used Instance: {llm.PREFERRED}" in header
    assert "Used Model: original-model" in header
    assert "url=https://primary.example/v1" in outfile.getvalue()

def test_cached_nfo_score_reports_persisted_origin_model(tmp_path, monkeypatch):
    root, base = _write_inputs(tmp_path, cached_score=True)
    ET.SubElement(root, "plot_sim_score_model").text = "gemma3:4b-it-q4_K_M"

    def unexpected_llm_call(*_args, **_kwargs):
        raise AssertionError("A fresh LLM call is not expected for a current cached score")

    monkeypatch.setattr(llm, "smart_compare_cached", unexpected_llm_call)
    result = llm.compare_nfo_with_external(root, base, io.StringIO(), io.StringIO(), _config())

    report = (tmp_path / "La main du diable.plot.txt").read_text(encoding="utf-8")
    header = report.splitlines()[0]
    assert "Used Model: gemma3:4b-it-q4_K_M" in header
    assert "Requested Deep Model:" in header
    assert "previous comparison" in result[4]

def test_llm_execution_time_and_endpoint_are_written_to_output_and_log(
    tmp_path, monkeypatch, capsys
):
    root, base = _write_inputs(tmp_path, cached_score=False)
    monkeypatch.setattr(llm, "active_client_key", llm.PREFERRED)
    monkeypatch.setitem(
        llm.CLIENTS[llm.PREFERRED], "base_url", "http://primary.example:11434/v1"
    )
    monkeypatch.setattr(
        llm,
        "smart_compare_cached",
        lambda *_args, **_kwargs: (0.95, "Deep model used: gemma3:4b-it-q4_K_M\\nTime deepcompare: 0.542s\\n"),
    )
    outfile = io.StringIO()
    log_file = io.StringIO()

    llm.compare_nfo_with_external(root, base, outfile, log_file, _config())

    timing_line = "LLM plot comparison time: 0.542s"
    instance_line = "LLM instance used: ollama_instance url=http://primary.example:11434/v1"
    assert timing_line in outfile.getvalue()
    assert timing_line in log_file.getvalue()
    assert instance_line in outfile.getvalue()
    assert instance_line in log_file.getvalue()
    assert instance_line in capsys.readouterr().out
