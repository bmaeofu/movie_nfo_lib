#!/usr/bin/env python3
"""Vergleicht zwei Ollama-Instanzen beim Plot-Vergleich (LLM).

Nutzt denselben Pfad wie die Pipeline: `compare_nfo_with_external()` liest den
Kandidaten-Plot aus der `.nfo` und die Beschreibung aus `.txt`/`.log`, und ruft
den Plot-Vergleich über `smart_compare_cached()` auf. Die Schwellen werden so
gesetzt, dass der LLM-Vergleich in jedem Fall läuft — sonst würde er bei einem
bereits ausreichenden Score übersprungen.

Aufruf (aus dem Repo-Wurzelverzeichnis):

    python tools/compare_llm_instances.py --cases C:/repos/scraper/Test/tobescraped

Instanzen und Modell kommen per Default aus der Umgebung
(`OLLAMA_BASE_URL`, `OLLAMA_BASE_URL_FALLBACK`, `OLLAMA_MODEL`) und können mit
`--instance-a`, `--instance-b`, `--model-a`, `--model-b` überschrieben werden.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from openai import OpenAI  # noqa: E402

from movie_metadata import llm  # noqa: E402
from movie_metadata.config import RunConfig  # noqa: E402


def _force_instance(base_url: str, model: str | None) -> None:
    """Setzt eine Instanz als einzige aktive (Client-Objekt neu aufbauen!)."""
    llm.CLIENTS[llm.PREFERRED]["base_url"] = base_url
    llm.CLIENTS[llm.PREFERRED]["model"] = model
    llm.CLIENTS[llm.PREFERRED]["client"] = OpenAI(base_url=base_url, api_key="ollama")
    llm.CLIENTS[llm.FALLBACK]["base_url"] = ""
    llm.CLIENTS[llm.FALLBACK]["model"] = None
    llm.CLIENTS[llm.FALLBACK]["client"] = None
    llm.VERIFIED_MODELS_BY_CLIENT.clear()
    llm.UNAVAILABLE_MODELS_BY_CLIENT.clear()
    llm.SMART_COMPARE_CACHE.clear()
    llm.active_client_key = None
    llm._active_client_model = None


def _probe(base_url: str, model: str | None) -> tuple[bool, bool]:
    probe = llm.check_ollama_instance_and_model(base_url, model=model, api_key="ollama", timeout=15)
    return bool(probe.get("instance_available")), bool(probe.get("model_available"))


def _cases(cases_dir: Path, limit: int | None) -> list[Path]:
    """NFOs mit Plot, die eine Beschreibung daneben haben (.txt oder .log).

    Die Endung wird per String abgeschnitten, nicht mit ``Path.with_suffix()``:
    bei Dateinamen mit Punkt (z. B. ``Dr. Sommerfeld - ...``) hält Path sonst
    alles ab dem letzten Punkt für die Endung und die Beschreibung wird nicht
    gefunden.
    """
    found = []
    for nfo in sorted(cases_dir.glob("*.nfo")):
        base = cases_dir / nfo.name[: -len(".nfo")]
        if not ((cases_dir / f"{base.name}.txt").exists() or (cases_dir / f"{base.name}.log").exists()):
            continue
        try:
            plot = (ET.parse(nfo).getroot().findtext("plot") or "").strip()
        except ET.ParseError:
            continue
        if len(plot.split()) < 10:
            continue
        found.append(base)
    return found[:limit] if limit else found


def _measure(base_path: Path, max_tokens_deep: int) -> dict:
    """Ein Plot-Vergleich über den Pipeline-Pfad, mit Ausgabe-Mitschnitt."""
    cfg = RunConfig(
        use_plot_similarity=True,
        low_score_threshold=10**6,      # Plot-Pfad erzwingen
        llm_candidate_min_score=0.0,    # keine Vorab-Ablehnung
        plot_min_words=10,
        print_score=False,
        max_tokens_deep=max_tokens_deep,
    )
    buffer = io.StringIO()
    started = time.perf_counter()
    with contextlib.redirect_stdout(buffer):
        try:
            root = ET.parse(f"{base_path}.nfo").getroot()
        except (OSError, ET.ParseError) as exc:
            return {"error": f"NFO unlesbar: {exc}"}
        devnull = io.StringIO()
        score, plot_sim, _year_diff, status, explanation = llm.compare_nfo_with_external(
            root, str(base_path), devnull, devnull, cfg
        )
    elapsed = time.perf_counter() - started

    log = buffer.getvalue()
    budgets = [int(m) for m in re.findall(r"Calling LLM .* with max_tokens=(\d+)", log)]
    return {
        "score": score,
        "plot_sim": plot_sim,
        "status": status,
        "elapsed": elapsed,
        "budgets": budgets,
        "retries": len(re.findall(r"Retrying llm model", log)),
        "truncated": len(re.findall(r"cut off due to max_tokens", log)),
        "tokens": (re.search(r"tokens used=(\S+)", log) or [None, None])[1],
        "instance": (re.search(r"LLM instance used: (\S+)", log) or [None, "-"])[1],
        "explanation": explanation,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", required=True, help="Verzeichnis mit .nfo/.txt/.log-Testdateien")
    parser.add_argument("--instance-a", default=os.environ.get("OLLAMA_BASE_URL", ""))
    parser.add_argument("--instance-b", default=os.environ.get("OLLAMA_BASE_URL_FALLBACK", ""))
    parser.add_argument("--model-a", default=os.environ.get("OLLAMA_MODEL") or None)
    parser.add_argument("--model-b", default=os.environ.get("OLLAMA_MODEL_FALLBACK") or None)
    parser.add_argument("--limit", type=int, default=None, help="max. Anzahl Testfälle")
    parser.add_argument(
        "--max-tokens-deep", type=int, default=600,
        help=(
            "Token-Budget je Fall (Default 600). Gemessen: gemma4:e4b/e2b-it-qat "
            "schneiden bei 100-150 Tokens ab und liefern keinen parsbaren Score; "
            "ab ~600 gelingt der erste Aufruf."
        ),
    )
    parser.add_argument(
        "--retries", action="store_true",
        help="Token-Eskalation zulassen (langsam); Default: genau EIN Aufruf je Fall",
    )
    args = parser.parse_args()

    if not args.retries:
        # Ein Aufruf je Fall: vergleichbar und schnell. Ohne Abschaltung eskaliert
        # run_llm_with_retries() das Budget bei abgeschnittenen Antworten.
        def _single_shot(model, system_prompt, prompt, step=100, max_tokens_cap=1000,
                         max_tokens_deep=100, cfg=None):
            start = int(getattr(cfg, "max_tokens_deep", max_tokens_deep) or max_tokens_deep)
            # Gleiche Log-Zeile wie run_llm_with_retries, damit die Auswertung einheitlich ist.
            print(f"Calling LLM {model} on {llm.active_client_key or 'single-shot'} with max_tokens={start}")
            raw, finish, tokens, _elapsed, name = llm.run_llm(model, system_prompt, prompt, max_tokens=start)
            return raw, finish, tokens

        llm.run_llm_with_retries = _single_shot

    cases = _cases(Path(args.cases), args.limit)
    if not cases:
        print(f"Keine Testfälle mit Plot + Beschreibung in {args.cases}")
        return 2

    instanzen = [("A", args.instance_a, args.model_a), ("B", args.instance_b, args.model_b)]
    aktive = []
    for name, url, model in instanzen:
        if not url:
            print(f"Instanz {name}: keine URL gesetzt — übersprungen")
            continue
        erreichbar, modell_da = _probe(url, model)
        effektiv = llm.model_for_client(llm.PREFERRED, model)  # nur Doku: Instanzmodell gilt
        print(
            f"Instanz {name}: {url} erreichbar={erreichbar} modell={model!r} "
            f"modell_vorhanden={modell_da}"
        )
        if erreichbar and modell_da:
            aktive.append((name, url, model))
        else:
            print(f"  -> übersprungen ({'Dienst nicht erreichbar' if not erreichbar else 'Modell fehlt'})")
    if not aktive:
        print("Keine nutzbare Instanz — Abbruch.")
        return 1

    modus = "Token-Eskalation" if args.retries else "1 Aufruf je Fall"
    print(
        f"\nTestfälle: {len(cases)}  |  Instanzen: {', '.join(n for n, _, _ in aktive)}  |  "
        f"Budget={args.max_tokens_deep} Tokens  |  {modus}\n"
    )
    ergebnisse: dict[str, list[dict]] = {name: [] for name, _, _ in aktive}

    for name, url, model in aktive:
        _force_instance(url, model)
        for base in cases:
            result = _measure(base, args.max_tokens_deep)
            result["case"] = base.name
            result["instance_label"] = name
            ergebnisse[name].append(result)

    kopf = f"{'Film':44s}"
    for name, _, model in aktive:
        kopf += f" | {name} ({model or 'Rollmodell'})".ljust(30)
    print(kopf)
    print("-" * len(kopf))
    for index, base in enumerate(cases):
        zeile = f"{base.name[:44]:44s}"
        for name, _, _ in aktive:
            r = ergebnisse[name][index]
            if "error" in r:
                zeile += f" | {r['error'][:28]:28s}"
            else:
                budget = ",".join(str(b) for b in r["budgets"]) or "-"
                zeile += (
                    f" | sim={r['plot_sim'] if r['plot_sim'] is None else round(float(r['plot_sim']), 3)}"
                    f" tries={len(r['budgets'])}{'!' if r['truncated'] else ''}"
                    f" {r['elapsed']:.1f}s b={budget}"
                ).ljust(30)
        print(zeile)

    print("\n--- Zusammenfassung ---")
    for name, url, model in aktive:
        rows = [r for r in ergebnisse[name] if "error" not in r]
        sims = [float(r["plot_sim"]) for r in rows if r["plot_sim"] is not None]
        zeiten = [r["elapsed"] for r in rows]
        tries = sum(len(r["budgets"]) for r in rows)
        trunc = sum(r["truncated"] for r in rows)
        print(
            f"{name}: {url} modell={model}\n"
            f"   Fälle={len(rows)} Ø_sim={sum(sims)/len(sims):.3f} ({len(sims)} mit Ergebnis) "
            f"Ø_zeit={sum(zeiten)/len(zeiten):.2f}s LLM-Aufrufe={tries} abgeschnitten={trunc}"
        )
    if len(aktive) == 2:
        a, b = (ergebnisse[n] for n, _, _ in aktive)
        gleich = sum(
            1
            for ra, rb in zip(a, b)
            if ra.get("plot_sim") is not None and ra.get("plot_sim") == rb.get("plot_sim")
        )
        print(f"\nÜbereinstimmung (identischer plot_sim): {gleich}/{len(cases)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
