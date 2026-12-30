"""Exercise the release workflow's pin updates against consumer file formats."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml


WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "release-library-ref-bumps.yml"


def _update_script(job: str = "bump-avior-dedup") -> str:
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    steps = workflow["jobs"][job]["steps"]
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


def _bump_service(path: Path, repo: str) -> subprocess.CompletedProcess[str]:
    job = "bump-service-refs"
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    targets = workflow["jobs"][job]["strategy"]["matrix"]["include"]
    target = next(item for item in targets if item["repo"] == repo)
    return subprocess.run(
        [sys.executable, "-c", _update_script(job)],
        cwd=path,
        env={**os.environ, "LIBRARY_REF": "v1.2.21", "PIN_FILES": target["files"]},
        capture_output=True,
        text=True,
    )


def test_avior_go_updates_both_defaults_and_preserves_overrides(tmp_path: Path) -> None:
    docker = tmp_path / "Dockerfile"
    compose = tmp_path / "compose.yaml"
    docker.write_text("ARG MOVIE_NFO_LIB_REF=v1.2.20\nENV MOVIE_NFO_LIB_REF=${MOVIE_NFO_LIB_REF}\n")
    compose.write_text("        MOVIE_NFO_LIB_REF: ${MOVIE_NFO_LIB_REF:-v1.2.20}\n")
    result = _bump_service(tmp_path, "avior-go")
    assert result.returncode == 0, result.stderr
    assert docker.read_text() == "ARG MOVIE_NFO_LIB_REF=v1.2.21\nENV MOVIE_NFO_LIB_REF=${MOVIE_NFO_LIB_REF}\n"
    assert compose.read_text() == "        MOVIE_NFO_LIB_REF: ${MOVIE_NFO_LIB_REF:-v1.2.21}\n"


@pytest.mark.parametrize("count", [0, 2])
def test_avior_go_rejects_ambiguous_compose_without_partial_update(tmp_path: Path, count: int) -> None:
    docker = tmp_path / "Dockerfile"
    docker.write_text("ARG MOVIE_NFO_LIB_REF=v1.2.20\n")
    (tmp_path / "compose.yaml").write_text("        MOVIE_NFO_LIB_REF: ${MOVIE_NFO_LIB_REF:-v1.2.20}\n" * count)
    result = _bump_service(tmp_path, "avior-go")
    assert result.returncode != 0
    assert f"compose.yaml; found {count}" in result.stderr
    assert docker.read_text() == "ARG MOVIE_NFO_LIB_REF=v1.2.20\n"


def test_mediamanagement_preserves_dependency_format(tmp_path: Path) -> None:
    project = tmp_path / "pyproject.toml"
    pin = '    "movie-metadata @ git+https://github.com/bmaeofu/movie_nfo_lib.git@v1.2.20",\n'
    project.write_text(pin)
    result = _bump_service(tmp_path, "Avior-Mediamanagement")
    assert result.returncode == 0, result.stderr
    assert project.read_text() == pin.replace("v1.2.20", "v1.2.21")


def test_llm_service_updates_only_movie_metadata(tmp_path: Path) -> None:
    requirements = tmp_path / "requirements.txt"
    other = "another @ git+https://github.com/example/another.git@v1.2.20\n"
    pin = "movie-metadata @ git+https://github.com/bmaeofu/movie_nfo_lib.git@"
    requirements.write_text(other + pin + "v1.2.20\n")
    result = _bump_service(tmp_path, "llm_service")
    assert result.returncode == 0, result.stderr
    assert requirements.read_text() == other + pin + "v1.2.21\n"


@pytest.mark.parametrize("count", [0, 2])
def test_llm_service_rejects_missing_or_duplicate_pins(tmp_path: Path, count: int) -> None:
    requirements = tmp_path / "requirements.txt"
    contents = "movie-metadata @ git+https://github.com/bmaeofu/movie_nfo_lib.git@v1.2.20\n" * count
    requirements.write_text(contents)
    result = _bump_service(tmp_path, "llm_service")
    assert result.returncode != 0
    assert f"requirements.txt; found {count}" in result.stderr
    assert requirements.read_text() == contents
