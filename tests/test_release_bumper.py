"""Verify the avior-dedup release ref update against its supported file shapes."""

import os
import subprocess
import sys
from pathlib import Path

import yaml


WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "release-library-ref-bumps.yml"


def _update_script() -> str:
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    steps = workflow["jobs"]["bump-avior-dedup"]["steps"]
    run = next(step["run"] for step in steps if step["name"] == "Update pinned library refs")
    return run.split("python3 - <<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]


def _write_inputs(path: Path) -> None:
    (path / "Dockerfile").write_text("ARG MOVIE_NFO_LIB_REF=v1.2.2\n", encoding="utf-8")
    (path / "pyproject.toml").write_text(
        'movie-metadata = { git = "https://github.com/bmaeofu/movie_nfo_lib", tag = "v1.2.2" }\n',
        encoding="utf-8",
    )
    (path / "README.md").write_text(
        "environment: `GIT_TOKEN` and `MOVIE_NFO_LIB_REF` (image default `v1.2.2`, shown\n",
        encoding="utf-8",
    )


def test_avior_release_bumper_updates_all_three_pins(tmp_path):
    _write_inputs(tmp_path)
    result = subprocess.run(
        [sys.executable, "-c", _update_script()],
        cwd=tmp_path,
        env={**os.environ, "LIBRARY_REF": "v1.2.6"},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    for name in ("Dockerfile", "pyproject.toml", "README.md"):
        assert "v1.2.6" in (tmp_path / name).read_text(encoding="utf-8")


def test_avior_release_bumper_rejects_duplicate_pins(tmp_path):
    _write_inputs(tmp_path)
    (tmp_path / "Dockerfile").write_text(
        "ARG MOVIE_NFO_LIB_REF=v1.2.2\nARG MOVIE_NFO_LIB_REF=v1.2.2\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        [sys.executable, "-c", _update_script()],
        cwd=tmp_path,
        env={**os.environ, "LIBRARY_REF": "v1.2.6"},
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "found 2" in result.stderr
