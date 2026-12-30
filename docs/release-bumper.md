# Release-Bumper: Consumer-Refs automatisch aktualisieren

`.github/workflows/release-library-ref-bumps.yml` proposes a library tag in a
separate pull request for each consumer. Only the pull requests for
`Avior-Mediamanagement` and `avior-dedup` are merged automatically, after their
tests passed (see section 2). The workflow never deploys changes.

## 1. Auslöser

| Auslöser | Verhalten |
|---|---|
| Push eines Tags `vX.Y.Z` | Dieser Tag wird vorgeschlagen. |
| `workflow_dispatch` mit `library_ref` | Beliebiger **bereits existierender** Tag, z. B. `v1.0.79`. Nützlich zum Nachziehen oder Testen. |

Der Lauf validiert den Ref gegen `^v[0-9]+\.[0-9]+\.[0-9]+$` und prüft per
`git ls-remote`, dass der Tag auf `origin` existiert. Beides muss zutreffen,
sonst bricht der Lauf vor jedem Repo-Zugriff ab.

Vor einem neuen Release `movie_metadata.__version__` in
`movie_metadata/__init__.py` auf die Version des geplanten Tags setzen und
committen. Setuptools übernimmt diesen Wert als Paketversion; der Tag muss
weiterhin separat erstellt und gepusht werden.

## 2. Ablauf

```mermaid
flowchart TD
  A[Tag vX.Y.Z oder workflow_dispatch] --> B[Ref validieren: Format + Tag existiert]
  B --> C[Create one App token per consumer]
  C --> D[Check out each consumer's target branch]
  D --> E[Python: gepinnte Library-Refs ersetzen<br/>genau 1 Treffer je Datei]
  E --> F[create-pull-request je Repo<br/>Branch automation/movie-nfo-lib-X.Y.Z]
  F --> G[Avior-Mediamanagement und avior-dedup:<br/>Merge nach bestandenen Tests]
```

**Avior-Mediamanagement** und **avior-dedup** verhalten sich anders als die
übrigen Consumer:

- Der Branch heißt immer `automation/movie-nfo-lib`. Eine neue Version
  aktualisiert den offenen PR, statt einen weiteren anzulegen.
- Vor dem PR installiert der Job die App mit der neuen Library und führt die
  Tests aus: bei Avior-Mediamanagement die Dateien aus `merge_after_tests`, bei
  avior-dedup alle bis auf die im Workflow per `--deselect` ausgenommenen. Diese
  scheitern unter Linux auch ohne neue Library (Windows-Pfade und -Dateinamen, fehlende
  Log-Fixtures). Bei Erfolg wird der PR per Squash gemergt. Bei einem Fehler
  bleibt er offen und der Job schlägt fehl.
- Ist der Tag nicht neuer als der Pin in `main`, wird nichts automatisch
  gemergt. Ein älterer Tag per `workflow_dispatch` erzeugt nur den PR.
- Ausgerollt wird weiterhin in Komodo.

Für die übrigen Consumer gilt:

- Each pin must match exactly once. Missing or duplicate pins fail the affected
  job before it opens a pull request.
- Die PRs entstehen mit dem **App-Token**, nicht mit `GITHUB_TOKEN`. Dadurch
  laufen die normalen PR-Checks der Consumer-Repos an.
- `delete-branch: true` entfernt den Automations-Branch, wenn der PR gemerged
  oder geschlossen wird.
- `add-paths` restricts each pull request to the files listed for that consumer.
- `avior-dedup` wird in einem separaten Job aktualisiert: Dockerfile,
  `pyproject.toml` und `uv.lock` werden zusammen angepasst. Die
  GitHub-App benötigt dafür Zugriff auf `avior-dedup`; fehlt dieser, schlägt
  nur dieser Job fehl und die übrigen Consumer-PRs bleiben erhalten.

After tag validation, each consumer runs independently. A missing permission
for one repository does not cancel the other updates.
Install `movie-nfo-release-bumper` under each owner and grant access to:

| Repository | PR base | Files |
|---|---|---|
| `bmaeofu/Avior-Mediamanagement` | `main` | `pyproject.toml` |
| `bmaeofu/avior-dedup` | `main` | `Dockerfile`, `pyproject.toml`, `uv.lock` |
| `bmaeofu/llm_service` | `main` | `requirements.txt` |
| `Spiritreader/avior-go` | `feat/dual-os` | `Dockerfile`, `compose.yaml` |

For `avior-go`, the PR updates both build defaults together. To use the merged
version, remove any `MOVIE_NFO_LIB_REF` override from each Komodo stack, then
rebuild and deploy. Restarting an existing container does not update the library.

## 3. Credentials

| Name | Ort | Zweck |
|---|---|---|
| `RELEASE_BUMPER_CLIENT_ID` | Repository-**Variable** im Library-Repo | Client-ID der GitHub App |
| `RELEASE_BUMPER_PRIVATE_KEY` | Repository-**Secret** im Library-Repo | Private Key derselben App |

Die GitHub App heißt `movie-nfo-release-bumper` und braucht:

- **Repository permissions:** `Contents: Read and write`, `Pull requests: Read and write`
- **Installation:** Zugriff auf jedes Consumer-Repo (oder `All repositories`)

Das Token wird im Workflow auf `owner` plus die Liste unter `repositories:`
begrenzt. Ein Repo, das dort fehlt, ist für den Lauf unsichtbar — der Checkout
scheitert dann mit 404, obwohl die Installation existiert.

## 4. Weiteres Consumer-Repo hinzufügen

1. Grant the GitHub App access to the repository under its owner.
2. Add `owner`, `repo`, `base` and `files` to the `bump-service-refs` matrix.
   List one path per line. The same paths limit the pull request.
3. Check that the target branch has exactly one supported pin per file. Add a
   pattern and a test in `tests/test_release_bumper.py` for new file formats.
   Use a separate job for custom tooling such as the `avior-dedup` lock update.
4. To propose an existing tag without releasing a new version, use *Actions* →
   *Open consumer PRs for library releases* → *Run workflow* on `master`.
   Set `library_ref` to the desired tag. This runs for all active consumers.

5. To merge automatically, set `merge_after_tests` to the test files and
   `branch` to a fixed name. The test step expects a `test` extra and the
   library pin in `pyproject.toml`.

## 5. Prüfen, ob der Bumper gearbeitet hat

```shell
git -C <consumer-repo> ls-remote --heads origin 'automation/movie-nfo-lib-*'
git -C <consumer-repo> diff --stat origin/<base-branch> origin/automation/movie-nfo-lib-vX.Y.Z
```

- Branch vorhanden → der App-Token funktioniert und der PR wurde erzeugt.
- No diff against the target branch means the pin is already current.
- Branch vorhanden, aber kein PR → *Pull requests* des Repos prüfen; ohne
  `pull-requests: write` scheitert nur der PR-Step.

## 6. Stolpersteine

- **API-404 beim Prüfen:** private Repos sind ohne Anmeldung nicht lesbar. Das
  ist kein Hinweis auf einen fehlgeschlagenen Lauf — Branch-Prüfung nach
  Abschnitt 5 nutzen.
- **`gh` fehlt lokal:** kein Problem, der Workflow läuft serverseitig; Status im
  Browser unter *Actions*.
- **Zwei `ARG MOVIE_NFO_LIB_REF`-Zeilen** im Dockerfile: der Lauf bricht ab.
  Der `ENV MOVIE_NFO_LIB_REF=${MOVIE_NFO_LIB_REF}`-Verweis ist davon nicht
  betroffen, weil das Muster auf `^ARG ` ankert.
- **Dokumentations-Only-Commit in der Library:** kein neuer Tag und kein
  Bump nötig; Tags markieren Code-Stände, die Consumer installieren.
