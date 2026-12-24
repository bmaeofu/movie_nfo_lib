# Release-Bumper: Consumer-Refs automatisch aktualisieren

Der Workflow `.github/workflows/release-library-ref-bumps.yml` hält die
Consumer-Repos auf dem neuesten Library-Tag. Er aktualisiert je nach Repo den
Dockerfile-Build-Argument-Ref oder den `movie-metadata`-Pin in `pyproject.toml`.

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
  B --> C[App-Token erzeugen<br/>Contents+PR write, nur gelistete Repos]
  C --> D[Consumer-Repos @ main auschecken]
  D --> E[Python: gepinnte Library-Refs ersetzen<br/>genau 1 Treffer je Datei]
  E --> F[create-pull-request je Repo<br/>Branch automation/movie-nfo-lib-X.Y.Z]
```

- Der Python-Schritt verlangt **genau einen** Treffer je Ziel-Datei. Das betrifft
  die UI-Dockerfiles und `Avior-Mediamanagement/pyproject.toml`. Bei 0 oder 2
  Treffern bricht der Lauf ab, statt ein falsches Repo zu ändern.
- Die PRs entstehen mit dem **App-Token**, nicht mit `GITHUB_TOKEN`. Dadurch
  laufen die normalen PR-Checks der Consumer-Repos an.
- `delete-branch: true` entfernt den Automations-Branch, wenn der PR gemerged
  oder geschlossen wird.
- `add-paths` begrenzt jeden PR auf die geänderte Datei (`Dockerfile` bzw.
  `pyproject.toml`).
- `avior-dedup` wird in einem separaten Job aktualisiert: Dockerfile,
  `pyproject.toml`, README und `uv.lock` werden zusammen angepasst. Die
  GitHub-App benötigt dafür Zugriff auf `avior-dedup`; fehlt dieser, schlägt
  nur dieser Job fehl und die übrigen Consumer-PRs bleiben erhalten.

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

1. **App-Installation erweitern:** App → *Install App* → Repository-Zugriff um
   das neue Repo ergänzen. Neue Credentials sind nicht nötig.
2. **Workflow an vier Stellen ergänzen:**

   | Stelle | Änderung |
   |---|---|
   | `Create scoped GitHub App token` → `repositories:` | Repo-Namen ergänzen (exakter GitHub-Name) |
   | Neuer `Check out …`-Step | `repository: bmaeofu/<repo>`, `ref: main`, lokaler `path`, App-Token und `persist-credentials: false` |
   | `Update pinned library refs` (Python) | Datei und passendes Muster für Dockerfile-ARG oder `pyproject.toml` ergänzen |
   | Neuer PR-Step | `create-pull-request` mit lokalem `path`, `base: main`, `branch: automation/movie-nfo-lib-${{ steps.release.outputs.library_ref }}` und `add-paths` für die geänderte Datei |

   Derzeitige Ziele: `add_rating-ui` und `movie-scraper-ui` (je `Dockerfile`),
   `Avior-Mediamanagement` (`pyproject.toml`) und `avior-dedup` (separater
   Job für Dockerfile, `pyproject.toml`, README und `uv.lock`).

3. **Ziel-Repo vorbereiten:** Auf `main` genau eine passende Pin-Zeile. Im
   Dockerfile: `ARG MOVIE_NFO_LIB_REF=…`; in `pyproject.toml`:
   `"movie-metadata @ git+https://github.com/bmaeofu/movie_nfo_lib.git@vX.Y.Z"`.
   Die GitHub App muss Zugriff auf jedes gelistete Repo haben; sonst scheitert
   der Token-Schritt oder Checkout und der gesamte Job stoppt, bevor PRs öffnen.
4. **Prüfen ohne neuen Tag:** *Actions* → *Open consumer PRs for library
   releases* → *Run workflow* → `library_ref` z. B. `v1.0.80`.

## 5. Prüfen, ob der Bumper gearbeitet hat

```shell
git -C <consumer-repo> ls-remote --heads origin 'automation/movie-nfo-lib-*'
git -C <consumer-repo> diff --stat origin/main origin/automation/movie-nfo-lib-vX.Y.Z
```

- Branch vorhanden → der App-Token funktioniert und der PR wurde erzeugt.
- Kein Diff gegen `main` → der Ref ist bereits manuell nachgezogen; der PR ist
  gegenstandslos und kann geschlossen werden.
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
