# -*- coding: utf-8 -*-
"""TMDb candidate search and matching for movie metadata."""

import os
import re
from dataclasses import replace

from movie_metadata.apis import fetch_tmdb_bundle, search_tmdb_by_title
from movie_metadata.config import RunConfig
from movie_metadata.llm import (
    PromptConfigurationError,
    compare_nfo_with_external,
    smart_compare_cached,
)
from movie_metadata.nfo_xml import build_nfo_root_from_tmdb_detail
from movie_metadata.text_utils import has_min_words, normalize_title, similarity


def search_tmdb_candidates_for_titles(titles_to_try, year=None, outfile=None, log_file=None):
    candidates = []
    seen_ids = set()

    for search_title in titles_to_try or []:
        results = search_tmdb_by_title(search_title, str(year) if year else None)
        raw_count = len(results)
        raw_titles = [
            (item.get("title") or item.get("original_title") or "?")
            for item in results
        ]
        new_unique_count = 0
        for item in results:
            item_id = item.get("id")
            if item_id in seen_ids:
                continue
            candidates.append(item)
            seen_ids.add(item_id)
            new_unique_count += 1

        found = ", ".join(f"'{t}'" for t in raw_titles)
        # Eindeutige Meldung: Treffer namentlich nennen und deutlich machen, ob
        # der Treffer neu ist oder bereits über einen früheren Suchtitel erfasst wurde.
        if raw_count == 0:
            msg = f"    Search title '{search_title}' -> 0 TMDb-Treffer (keine Ergebnisse)"
        elif new_unique_count == 0:
            msg = (
                f"    Search title '{search_title}' -> {raw_count} TMDb-Treffer {found}, "
                f"bereits als Kandidat erfasst (kein neuer)"
            )
        elif new_unique_count == raw_count:
            msg = (
                f"    Search title '{search_title}' -> {raw_count} TMDb-Treffer {found}, "
                f"{new_unique_count} neuer Kandidat"
            )
        else:
            dup_count = raw_count - new_unique_count
            msg = (
                f"    Search title '{search_title}' -> {raw_count} TMDb-Treffer {found}, "
                f"{new_unique_count} neue Kandidaten ({dup_count} bereits erfasst)"
            )
        print(msg)
        if outfile:
            outfile.write(msg + '\n')
        if log_file:
            log_file.write(msg + '\n')

    return candidates


def find_matching_candidate_with_year_fallback(
    titles_to_try,
    txt_year,
    txt_description,
    max_year_offset,
    outfile,
    log_file,
    min_plot_words=10,
    *,
    base_path,
    cfg: RunConfig | None = None,
):
    """Sucht den besten TMDB-Kandidaten per Jahr-Fallback-Strategie.


    Suchreihenfolge (wenn txt_year vorhanden):
    ...
    """
    cfg = cfg or RunConfig()

    def _title_similarity_inputs(raw_titles):
        normalized = []
        seen = set()
        for raw_title in raw_titles or []:
            value = (raw_title or '').strip()
            if not value:
                continue
            candidates = [value]
            bracket_match = re.search(r"\(([^)]*)\)", value)
            if bracket_match:
                inner = bracket_match.group(1).strip()
                # Heuristics: only treat parenthesized content as a title
                # when it looks like a plausible film title and not like
                # episode markers, fractions or simple numeric codes.
                def _looks_like_title(s: str) -> bool:
                    if not s:
                        return False
                    # exclude pure fractions like 4/4
                    if re.fullmatch(r"\d+\s*/\s*\d+", s):
                        return False
                    # exclude simple numeric years or short numbers
                    if re.fullmatch(r"\d{1,4}", s):
                        return False
                    # exclude typical season/episode markers: S01E13, S01_E13, (1x13), etc.
                    if re.search(
                        r"(^|\b)(S\d{1,2}[_\- ]?E\d{1,2}|\d+x\d{1,2}|S\d{1,2}E\d{1,2}|S\d{1,2}_E\d{1,2})(\b|$)",
                        s,
                        re.IGNORECASE,
                    ):
                        return False
                    if re.search(
                        r"(^|\b)(S(?:taffel|t)\.?\s?\d{1,2}|Folge|Episode|Ep|Eps)\b",
                        s,
                        re.IGNORECASE,
                    ):
                        return False
                    # require at least one alphabetic character (avoid codes)
                    if not re.search(r"[A-Za-zÄÖÜäöüß]", s):
                        return False
                    # likely a title if length reasonable (>=3 chars after stripping)
                    if len(s) < 3:
                        return False
                    return True

                if _looks_like_title(inner):
                    candidates.append(inner)
            plain_value = re.sub(r"\s*\([^)]*\)", "", value).strip()
            if plain_value:
                candidates.append(plain_value)

            for candidate in candidates:
                cleaned = re.sub(r"[^\w\s]", " ", candidate)
                cleaned = re.sub(r"\s+", " ", cleaned).strip()
                if cleaned and cleaned not in seen:
                    normalized.append(cleaned)
                    seen.add(cleaned)
        return normalized

    def _candidate_title_similarity(candidate, raw_titles):
        candidate_title = (candidate.get("title") or "").strip()
        candidate_original_title = (candidate.get("original_title") or "").strip()
        title_inputs = _title_similarity_inputs(raw_titles)
        if not title_inputs:
            return 0.0

        sims = []
        for title_input in title_inputs:
            sims.append(similarity(title_input, candidate_title))
            sims.append(similarity(title_input, candidate_original_title))
        return max(sims) if sims else 0.0

    msg = f"SEARCH (mit Jahr-Fallback): txt_year={txt_year}, max_offset={max_year_offset}"
    print(msg)
    if outfile:
        outfile.write(msg + '\n')
    if log_file:
        log_file.write(msg + '\n')

    # Suchreihenfolge: von innen nach aussen (txt_year, +1, -1, +2, -2, ...).
    # Grund: Naechstliegende Jahre sind wahrscheinlicher korrekt; ein fruehzeitiger
    # Treffer vermeidet unnoetige TMDB-Requests und LLM-Calls fuer weite Jahres-Offsets.
    years_to_try = []
    if txt_year:
        years_to_try.append(int(txt_year))
        for offset in range(1, max_year_offset + 1):
            years_to_try.append(int(txt_year) + offset)
            years_to_try.append(int(txt_year) - offset)
    else:
        msg_warn = (
            "  RESCRAPE WARN: No year found in .txt/.log - "
            "searching without year filter (more candidates, lower confidence)"
        )
        print(msg_warn)
        if outfile:
            outfile.write(msg_warn + '\n')
        if log_file:
            log_file.write(msg_warn + '\n')
        years_to_try = [None]  # Search without year filter

    # --- Vorfilter-Schwellenwerte ---
    # min_title_similarity: Kandidaten mit zu geringer Titel-Aehnlichkeit werden vor
    #   dem teuren TMDB-Detailabruf verworfen.
    min_title_similarity = 0.55
    # max_year_drift: Erlaubte Abweichung zwischen year_to_try (Suchparameter) und
    #   dem tatsaechlichen Release-Jahr des Kandidaten. Fuer exakte Jahressuchen ist
    #   ein Drift von 1 sinnvoll, da TMDB manchmal leicht abweicht.
    max_year_drift = 1
    # max_candidates_per_year: Begrenzung der pro Suchjahr bewerteten Kandidaten,
    #   um API-Kosten und LLM-Zeit zu begrenzen (sortiert nach Titel-Similarity).
    max_candidates_per_year = 12
    # max_abs_year_deviation: Harte Grenze relativ zu txt_year. Kandidaten, die weiter
    #   als ±4 Jahre vom gesuchten Jahr liegen, werden generell verworfen – unabhaengig
    #   davon, welches Fallback-Jahr gerade geprueft wird.
    max_abs_year_deviation = 4

    best_candidate = None
    best_score = None
    devnull_file = None
    # evaluated_candidates: Cache aller bereits bewerteten TMDB-IDs (id -> Score-Dict).
    # Verhindert, dass dieselbe ID bei mehreren Fallback-Jahren neu abgerufen und
    # bewertet wird (spart TMDB-Requests und LLM-Calls).
    evaluated_candidates = {}
    # near_year_offset_limit: Kandidaten innerhalb dieser Jahres-Distanz zu txt_year
    # gelten als "nah". In dieser Zone wird bei Score >= cfg.low_score_threshold
    # sofort abgebrochen (EARLY EXIT), um teure weitere Fallback-Jahre zu sparen.
    near_year_offset_limit = 2
    txt_year_int_for_near = int(txt_year) if txt_year else None
    near_best_candidate = None
    near_best_score = -1
    try:
        devnull_file = open(os.devnull, 'w')

        for year_to_try in years_to_try:
            year_label = f"year={year_to_try}" if year_to_try else "no year"
            msg_year = f"  Trying: {year_label}"
            print(msg_year)
            if outfile:
                outfile.write(msg_year + '\n')
            if log_file:
                log_file.write(msg_year + '\n')

            # Alle Kandidaten für dieses Jahr sammeln (Roh-Ergebnisse zwischenspeichern
            # damit wir im Relaxed-Fallback nicht erneut dieselbe TMDb-Suche ausführen
            # und dadurch doppelte Log-Ausgaben erzeugen).
            candidates_for_year_raw = search_tmdb_candidates_for_titles(
                titles_to_try,
                year_to_try,
                outfile=outfile,
                log_file=log_file,
            )

            filtered_candidates = []
            skipped_low_title = 0
            skipped_year_mismatch = 0
            skipped_abs_year = 0
            skipped_already_checked = 0
            target_year = int(year_to_try) if year_to_try is not None else None
            txt_year_int = int(txt_year) if txt_year else None

            for c in candidates_for_year_raw:
                candidate_id = c.get("id")
                title_sim = _candidate_title_similarity(c, titles_to_try)
                release_year = (c.get("release_date") or "")[:4]
                cand_year_int = int(release_year) if release_year.isdigit() else None

                if title_sim < min_title_similarity:
                    skipped_low_title += 1
                    continue

                # Harte Jahresgrenze: Kandidaten mehr als ±4 Jahre von txt_year entfernt verwerfen
                if txt_year_int is not None and cand_year_int is not None:
                    if abs(cand_year_int - txt_year_int) > max_abs_year_deviation:
                        skipped_abs_year += 1
                        continue

                if target_year is not None:
                    if cand_year_int is None or abs(cand_year_int - target_year) > max_year_drift:
                        skipped_year_mismatch += 1
                        continue

                if candidate_id in evaluated_candidates:
                    skipped_already_checked += 1
                    continue

                enriched = dict(c)
                enriched["_title_sim"] = title_sim
                filtered_candidates.append(enriched)

            filtered_candidates.sort(
                key=lambda item: float(item.get("_title_sim") or 0.0),
                reverse=True,
            )

            dropped_by_cap = max(0, len(filtered_candidates) - max_candidates_per_year)
            candidates_for_year = filtered_candidates[:max_candidates_per_year]

            # If we got raw TMDb results but filtering removed all candidates
            # (often due to low multilingual title similarity), relax the
            # title similarity threshold and retry with a lower bound so that
            # promising candidates (e.g. original-language titles) are
            # still evaluated.
            # If filtering removed all candidates, try the relaxed fallback using the
            # already-fetched raw TMDb results instead of re-calling the API (avoids
            # duplicate search log lines and extra requests).
            if not candidates_for_year and len(filtered_candidates) == 0 and cfg.yearless_fallback:
                fallback_raw = candidates_for_year_raw
                if fallback_raw:
                    relaxed_list = []
                    for item in fallback_raw:
                        title_sim = _candidate_title_similarity(item, titles_to_try)
                        release_year = (item.get("release_date") or "")[:4]
                        cand_year_int = int(release_year) if release_year.isdigit() else None
                        # Apply the same hard abs-year rejection as the primary filter:
                        # candidates more than ±max_abs_year_deviation from txt_year
                        # must be discarded even in the relaxed fallback.
                        if txt_year_int is not None and cand_year_int is not None:
                            if abs(cand_year_int - txt_year_int) > max_abs_year_deviation:
                                skipped_abs_year += 1
                                continue
                        enriched = dict(item)
                        enriched["_title_sim"] = title_sim
                        # In the relaxed fallback we do not filter by title similarity;
                        # evaluate remaining raw candidates via LLM plot similarity instead.
                        relaxed_list.append(enriched)

                    relaxed_list.sort(
                        key=lambda item: float(item.get("_title_sim") or 0.0), reverse=True
                    )
                    if relaxed_list:
                        plot_llm_threshold = float(getattr(cfg, "plot_llm_threshold", 0.80))
                        msg_relax = (
                            f"    -> Relaxed fallback applied: evaluating {len(relaxed_list)} raw TMDb candidate(s) "
                            f"(title_sim retained only for ordering, not for filtering) via LLM plot similarity "
                            f"(threshold={plot_llm_threshold:.2f})"
                        )
                        print(msg_relax)
                        if outfile:
                            outfile.write(msg_relax + '\n')
                        if log_file:
                            log_file.write(msg_relax + '\n')

                        # Before accepting relaxed candidates, run LLM-based plot similarity
                        # for raw fallback results: use `smart_compare` to compare the
                        # candidate TMDb plot with the .txt description. If plot_sim >=
                        # `plot_llm_threshold`, evaluate the candidate fully via
                        # `compare_nfo_with_external` and accept on nfo_score >= accept.
                        scoring_cfg = replace(cfg, write_plot_comparison_data=False, print_score=False)
                        devnull = open(os.devnull, 'w')
                        try:
                            for cand in relaxed_list:
                                cand_id = cand.get('id')
                                bundle = fetch_tmdb_bundle(cand_id, media_type=cand.get('media_type', 'movie'), current_plot=cand.get('overview')) or {}
                                cand_title = (
                                    (bundle.get('detail') or {}).get('title')
                                    or (bundle.get('detail') or {}).get('original_title')
                                    or cand.get('title')
                                    or cand.get('original_title')
                                    or f"id:{cand_id}"
                                )
                                cand_plot = (
                                    (bundle or {}).get('plot')
                                    or (bundle.get('detail') or {}).get('overview')
                                    or ''
                                )
                                if not cand_plot or not (txt_description or '').strip():
                                    continue
                                try:
                                    plot_sim_score, plot_expl = smart_compare_cached(
                                        cand_plot, txt_description, cfg
                                    )
                                except PromptConfigurationError:
                                    raise
                                except Exception as e:
                                    plot_sim_score = None
                                    plot_expl = f"LLM error: {e}"

                                msg_ps = (
                                    f"    -> Candidate '{cand_title}' llm_plot_sim={plot_sim_score!r}"
                                )
                                print(msg_ps)
                                if outfile:
                                    outfile.write(msg_ps + '\n')
                                if log_file:
                                    log_file.write(msg_ps + '\n')

                                if plot_sim_score is not None and plot_sim_score >= plot_llm_threshold:
                                    temp_nfo_root = build_nfo_root_from_tmdb_detail(
                                        bundle.get('detail') or {}
                                    )
                                    nfo_score, plot_sim_score2, _, plot_sim_status, plot_sim_explanation = compare_nfo_with_external(
                                        temp_nfo_root,
                                        base_path,
                                        devnull,
                                        devnull,
                                        scoring_cfg,
                                        precomputed_plot_similarity_score=plot_sim_score,
                                        precomputed_plot_similarity_explanation=plot_expl,
                                        precomputed_plot_similarity_status="llm",
                                    )
                                    msg_eval = (
                                        f"    -> Candidate '{cand_title}' evaluated: nfo_score={nfo_score:.1f}"
                                    )
                                    print(msg_eval)
                                    if outfile:
                                        outfile.write(msg_eval + '\n')
                                    if log_file:
                                        log_file.write(msg_eval + '\n')
                                    if nfo_score >= 7:
                                        return cand, nfo_score
                        finally:
                            try:
                                devnull.close()
                            except Exception:
                                pass

                        candidates_for_year = relaxed_list[:max_candidates_per_year]

            # Prepare a short preview of kept candidate titles for easier debugging
            try:
                candidate_titles = [
                    (c.get('title') or c.get('original_title') or f"id:{c.get('id')}")
                    for c in candidates_for_year
                ]
                titles_preview = ', '.join(candidate_titles[:5]) + (
                    ', ...' if len(candidate_titles) > 5 else ''
                )
            except Exception:
                titles_preview = ''

            msg_filter = (
                f"    -> Filtered candidates: kept={len(candidates_for_year)} titles=[{titles_preview}] "
                f"(title_sim>={min_title_similarity}, year_drift<={max_year_drift}, abs_year<={max_abs_year_deviation}); "
                f"skipped_title={skipped_low_title}, skipped_year={skipped_year_mismatch}, "
                f"skipped_abs_year={skipped_abs_year}, "
                f"skipped_already_checked={skipped_already_checked}, dropped_by_cap={dropped_by_cap}"
            )
            print(msg_filter)
            if outfile:
                outfile.write(msg_filter + '\n')
            if log_file:
                log_file.write(msg_filter + '\n')

            if not candidates_for_year:
                msg_no_results = f"    -> No results found"
                print(msg_no_results)
                if outfile:
                    outfile.write(msg_no_results + '\n')
                if log_file:
                    log_file.write(msg_no_results + '\n')
                continue

            msg_found = (
                f"    -> {len(candidates_for_year)} candidate(s) found, evaluating via compare_nfo_with_external..."
            )
            print(msg_found)
            if outfile:
                outfile.write(msg_found + '\n')
            if log_file:
                log_file.write(msg_found + '\n')

            # Jeden Kandidaten via compare_nfo_with_external bewerten.
            # Dazu: TMDb-Volldetails laden → In-Memory-NFO bauen → Score ermitteln.
            # Threshold: exaktes TXT-Jahr → 7, sonst 10.
            #
            # scoring_cfg: write_plot_comparison_data=False verhindert, dass für jeden
            # Kandidaten dieselbe Datei bei base_path überschrieben wird.
            # print_score=False unterdrückt redundante Verbose-Ausgaben aus compare_nfo_with_external.
            # use_plot_similarity bleibt unverändert: TMDb-overview vs. EPG-Text ist eine
            # sinnvolle Disambiguierung, wenn die strukturellen Signale (Jahr, Land, Schauspieler)
            # allein nicht reichen.
            scoring_cfg = replace(cfg, write_plot_comparison_data=False, print_score=False)

            best_nfo_score_candidate = None
            best_nfo_score = -1
            for idx, c in enumerate(candidates_for_year, 1):
                candidate_title = c.get("title") or c.get("original_title") or "?"
                candidate_year = (c.get("release_date") or "")[:4] if c.get("release_date") else "?"
                candidate_id = c.get("id")
                candidate_title_sim = float(c.get("_title_sim") or 0.0)
                # Log which candidate we are about to evaluate via compare_nfo_with_external
                eval_msg = (
                    f"      -> Evaluating candidate [{idx}/{len(candidates_for_year)}]: "
                    f"'{candidate_title}' (id={candidate_id}) via compare_nfo_with_external..."
                )
                print(eval_msg)
                if outfile:
                    outfile.write(eval_msg + '\n')
                if log_file:
                    log_file.write(eval_msg + '\n')

                # Volldetails von TMDb holen (Laufzeit, Länder, Credits)
                bundle = fetch_tmdb_bundle(candidate_id, media_type=c.get('media_type', 'movie')) or {}
                detail = bundle.get('detail') or {}

                # In-Memory-NFO aus TMDb-Daten bauen und per compare_nfo_with_external bewerten
                temp_nfo_root = build_nfo_root_from_tmdb_detail(detail)
                nfo_score, plot_sim_score, _, plot_sim_status, plot_sim_explanation = compare_nfo_with_external(
                    temp_nfo_root, base_path,
                    devnull_file, devnull_file, scoring_cfg
                )
                evaluated_candidates[candidate_id] = {
                    "nfo_score": nfo_score,
                    "plot_sim_score": plot_sim_score,
                    "plot_sim_status": plot_sim_status,
                    "plot_sim_explanation": plot_sim_explanation,
                }
                if "error" in plot_sim_status:
                    print(
                        f"      -> LLM plot similarity error for candidate "
                        f"'{candidate_title}' ({candidate_year}): {plot_sim_explanation}"
                    )
                    if "llm response cut off" in plot_sim_explanation.lower():
                        print(
                            "-> This likely means the LLM response exceeded the token limit, "
                            "which can happen with long plots or verbose explanations. "
                            "Consider increasing the token limit or simplifying the input."
                        )

                is_exact_year = (
                    txt_year and candidate_year and str(txt_year) == str(candidate_year)
                )
                is_near_year = False
                if txt_year and candidate_year:
                    try:
                        is_near_year = abs(int(txt_year) - int(candidate_year)) <= 1
                    except (TypeError, ValueError):
                        is_near_year = False

                # Acceptance threshold is always the configured low_score_threshold
                accept_threshold = float(getattr(cfg, 'low_score_threshold', 12.0))
                threshold_reason = "low-score-threshold"

                msg_score = (
                    f"      [{idx}] '{candidate_title}' ({candidate_year}): "
                    f"title_sim={candidate_title_sim:.2f} "
                    f"nfo_score={nfo_score:.1f} (threshold={accept_threshold}, mode={threshold_reason})"
                )
                print(msg_score)
                if outfile:
                    outfile.write(msg_score + '\n')
                if log_file:
                    log_file.write(msg_score + '\n')

                if cfg.use_plot_similarity:
                    if plot_sim_status in ("llm", "error"):
                        llm_msg = "         LLM plot similarity attempted"
                        print(llm_msg)
                        if outfile:
                            outfile.write(llm_msg + '\n')
                        if log_file:
                            log_file.write(llm_msg + '\n')
                    if plot_sim_score is None:
                        plot_msg = (
                            f"         plot-similarity={plot_sim_status}; "
                            f"explanation={plot_sim_explanation}"
                        )
                    else:
                        plot_msg = (
                            f"         plot-similarity={plot_sim_status} "
                            f"score={float(plot_sim_score):.4f}; explanation={plot_sim_explanation}"
                        )
                    print(plot_msg)
                    if outfile:
                        outfile.write(plot_msg + '\n')
                    if log_file:
                        log_file.write(plot_msg + '\n')

                if nfo_score < accept_threshold:
                    reject_msg = (
                        f"         rejected: nfo_score {nfo_score:.1f} < threshold {accept_threshold}"
                    )
                    print(reject_msg)
                    if outfile:
                        outfile.write(reject_msg + '\n')
                    if log_file:
                        log_file.write(reject_msg + '\n')

                if nfo_score >= accept_threshold and nfo_score > best_nfo_score:
                    best_nfo_score = nfo_score
                    best_nfo_score_candidate = c

            is_near_year_range = (
                txt_year_int_for_near is not None
                and year_to_try is not None
                and abs(int(year_to_try) - txt_year_int_for_near) <= near_year_offset_limit
            )

            if best_nfo_score_candidate is not None:
                bt = (
                    best_nfo_score_candidate.get('title')
                    or best_nfo_score_candidate.get('original_title')
                    or '?'
                )
                by = (best_nfo_score_candidate.get('release_date') or '')[:4]

                if is_near_year_range:
                    # Near-Jahr: bestes Ergebnis akkumulieren, nur bei low_score_threshold sofort zurück
                    if best_nfo_score > near_best_score:
                        near_best_score = best_nfo_score
                        near_best_candidate = best_nfo_score_candidate

                    if near_best_score >= cfg.low_score_threshold:
                        msg_early = (
                            f"      -> EARLY EXIT near-year (±{near_year_offset_limit}): "
                            f"score {near_best_score:.1f} >= low_score_threshold {cfg.low_score_threshold:.1f} "
                            f"-> '{bt}' ({by})"
                        )
                        print(msg_early)
                        if outfile:
                            outfile.write(msg_early + '\n')
                        if log_file:
                            log_file.write(msg_early + '\n')
                        # Re-evaluate the selected near-best candidate using the full
                        # compare_nfo_with_external on a freshly built in-memory NFO.
                        try:
                            cid = near_best_candidate.get('id')
                            bundle = fetch_tmdb_bundle(
                                cid,
                                media_type=near_best_candidate.get('media_type', 'movie'),
                                current_plot=near_best_candidate.get('overview')
                            ) or {}
                            temp_nfo_root = build_nfo_root_from_tmdb_detail(
                                bundle.get('detail') or {}
                            )
                            final_scoring_cfg = replace(
                                cfg, write_plot_comparison_data=False, print_score=False
                            )
                            final_score, final_plot_sim, _, final_plot_status, final_plot_expl = compare_nfo_with_external(
                                temp_nfo_root, base_path, outfile, log_file, final_scoring_cfg
                            )
                            # Use global configured low_score_threshold as accept threshold
                            accept_threshold = float(getattr(cfg, 'low_score_threshold', 12.0))
                            msg_final_eval = (
                                f"      -> Near-year re-eval final_score={final_score:.1f} "
                                f"accept_threshold={accept_threshold} plot_sim={final_plot_sim!r} "
                                f"plot_status={final_plot_status}"
                            )
                            print(msg_final_eval)
                            if outfile:
                                outfile.write(msg_final_eval + '\n')
                            if log_file:
                                log_file.write(msg_final_eval + '\n')
                            if final_score >= accept_threshold:
                                return near_best_candidate, final_score
                            else:
                                msg_reject = (
                                    f"      -> Near-year re-eval rejected: final_score {final_score:.1f} "
                                    f"< accept_threshold {accept_threshold}"
                                )
                                print(msg_reject)
                                if outfile:
                                    outfile.write(msg_reject + '\n')
                                if log_file:
                                    log_file.write(msg_reject + '\n')
                                # Continue searching other years
                        except Exception as e:
                            # If re-eval fails, fallback to returning the previously
                            # computed near_best_candidate and score (best-effort).
                            print(f"      -> Near-year re-eval error: {e}")
                            if outfile:
                                outfile.write(f"Near-year re-eval error: {e}\n")
                            if log_file:
                                log_file.write(f"Near-year re-eval error: {e}\n")
                            return near_best_candidate, near_best_score

                    msg_near = (
                        f"      -> Near-year candidate kept (score {best_nfo_score:.1f} < low_score_threshold "
                        f"{cfg.low_score_threshold:.1f}): '{bt}' ({by}) – continuing to next year"
                    )
                    print(msg_near)
                    if outfile:
                        outfile.write(msg_near + '\n')
                    if log_file:
                        log_file.write(msg_near + '\n')
                else:
                    # Fern-Jahr: sofortige Rückgabe bei accept_threshold (bestehendes Verhalten)
                    msg_win = (
                        f"      -> Selected far-year (nfo_score={best_nfo_score:.1f}): '{bt}' ({by})"
                    )
                    print(msg_win)
                    if outfile:
                        outfile.write(msg_win + '\n')
                    if log_file:
                        log_file.write(msg_win + '\n')
                    return best_nfo_score_candidate, best_nfo_score

            # Kein Kandidat hat den Threshold erreicht – nächstes Jahr versuchen

        # Alle Jahre durch: near-best als Fallback zurückgeben wenn vorhanden
        if near_best_candidate is not None:
            nbt = near_best_candidate.get('title') or near_best_candidate.get('original_title') or '?'
            nby = (near_best_candidate.get('release_date') or '')[:4]
            msg_near_fallback = (
                f"      -> Near-year fallback: best score {near_best_score:.1f} "
                f"(below low_score_threshold {cfg.low_score_threshold:.1f}): '{nbt}' ({nby})"
            )
            print(msg_near_fallback)
            if outfile:
                outfile.write(msg_near_fallback + '\n')
            if log_file:
                log_file.write(msg_near_fallback + '\n')
            # Before returning the near-best fallback, perform a final
            # re-evaluation using compare_nfo_with_external on the in-memory
            # NFO. Accept only if the re-evaluated score meets the normal
            # per-candidate accept threshold.
            try:
                cid = near_best_candidate.get('id')
                bundle = fetch_tmdb_bundle(
                    cid,
                    media_type=near_best_candidate.get('media_type', 'movie'),
                    current_plot=near_best_candidate.get('overview')
                ) or {}
                temp_nfo_root = build_nfo_root_from_tmdb_detail(bundle.get('detail') or {})
                final_scoring_cfg = replace(
                    cfg, write_plot_comparison_data=False, print_score=False
                )
                final_score, final_plot_sim, _, final_plot_status, final_plot_expl = compare_nfo_with_external(
                    temp_nfo_root, base_path, outfile, log_file, final_scoring_cfg
                )
                candidate_year = (near_best_candidate.get('release_date') or '')[:4]
                candidate_title_sim = float(near_best_candidate.get('_title_sim') or 0.0)
                is_exact_year = (
                    txt_year and candidate_year and str(txt_year) == str(candidate_year)
                )
                # Use global configured low_score_threshold as accept threshold
                accept_threshold = float(getattr(cfg, 'low_score_threshold', 12.0))
                msg_final_eval = (
                    f"      -> Near-year final re-eval final_score={final_score:.1f} "
                    f"accept_threshold={accept_threshold} plot_sim={final_plot_sim!r} "
                    f"plot_status={final_plot_status}"
                )
                print(msg_final_eval)
                if outfile:
                    outfile.write(msg_final_eval + '\n')
                if log_file:
                    log_file.write(msg_final_eval + '\n')

                if final_score >= accept_threshold:
                    return near_best_candidate, final_score
                else:
                    msg_reject = (
                        f"      -> Near-year final re-eval rejected: final_score {final_score:.1f} "
                        f"< accept_threshold {accept_threshold}"
                    )
                    print(msg_reject)
                    if outfile:
                        outfile.write(msg_reject + '\n')
                    if log_file:
                        log_file.write(msg_reject + '\n')
                    return None, None
            except Exception as e:
                print(f"      -> Near-year final re-eval error: {e}")
                if outfile:
                    outfile.write(f"Near-year final re-eval error: {e}\n")
                if log_file:
                    log_file.write(f"Near-year final re-eval error: {e}\n")
                return near_best_candidate, near_best_score

        msg_fail = f"RESCRAPE: No suitable match found."
        print(msg_fail)
        if outfile:
            outfile.write(msg_fail + '\n')
        if log_file:
            log_file.write(msg_fail + '\n')

        return None, None
    finally:
        if devnull_file is not None:
            devnull_file.close()


def _evaluate_title_contains_candidates(
    candidates,
    titles_to_try,
    txt_description,
    outfile,
    log_file,
    min_plot_words,
    base_path,
    scoring_cfg,
    threshold,
    recording_duration,
    cfg,
):
    """Bewertet vorab geladene Kandidaten per Title-Contains + Plot-Länge (Fallback)."""
    def _matches(candidate, raw_titles):
        cand_titles = []
        for value in (candidate.get("title"), candidate.get("original_title")):
            n = normalize_title(value or "")
            if n:
                cand_titles.append(n)
        if not cand_titles:
            return False, None
        for raw in raw_titles or []:
            n = normalize_title(raw or "")
            if not n:
                continue
            for ct in cand_titles:
                if n in ct or ct in n:
                    return True, n
        return False, None

    best_candidate, best_score = None, -1.0
    matched_count = 0
    evaluated_count = 0
    plot_skipped_count = 0
    devnull_file = None
    try:
        devnull_file = open(os.devnull, "w")
        for c in candidates:
            candidate_title = (c.get("title") or "").strip()
            candidate_year = (c.get("release_date") or "")[:4] or "?"
            matches, _matched = _matches(c, titles_to_try)
            if not matches:
                continue
            matched_count += 1
            tmdb_bundle = fetch_tmdb_bundle(c.get("id"), media_type=c.get("media_type", "movie"))
            tmdb_detail = (tmdb_bundle or {}).get("detail") or {}
            candidate_plot = ((tmdb_bundle or {}).get("plot") or tmdb_detail.get("overview") or "").strip()
            if not has_min_words(candidate_plot, min_plot_words):
                plot_skipped_count += 1
                continue
            evaluated_count += 1
            temp_nfo_root = build_nfo_root_from_tmdb_detail(tmdb_detail)
            nfo_score, _plot_sim, _, _status, _expl = compare_nfo_with_external(
                temp_nfo_root, base_path, devnull_file, devnull_file, scoring_cfg,
            )
            runtime_ok = True
            if cfg.use_runtime_validation:
                runtime_ok = _runtime_matches(tmdb_detail.get("runtime"), recording_duration, cfg)
            if nfo_score >= threshold and runtime_ok:
                print(f"    TITLE-CONTAINS FALLBACK: akzeptiert '{candidate_title}' ({candidate_year}), "
                      f"evaluated={evaluated_count}, score={nfo_score:.1f}")
                if outfile:
                    outfile.write(f"    TITLE-CONTAINS FALLBACK: akzeptiert '{candidate_title}' ({candidate_year}), evaluated={evaluated_count}, score={nfo_score:.1f}\n")
                if log_file:
                    log_file.write(f"    TITLE-CONTAINS FALLBACK: akzeptiert '{candidate_title}' ({candidate_year}), evaluated={evaluated_count}, score={nfo_score:.1f}\n")
                return c, nfo_score
            if nfo_score > best_score:
                best_score, best_candidate = nfo_score, c
    finally:
        if devnull_file is not None:
            devnull_file.close()
    print(
        f"    TITLE-CONTAINS FALLBACK: kein Treffer, matched={matched_count}, "
        f"evaluated={evaluated_count}, plot_skipped={plot_skipped_count}, "
        f"best_score={best_score:.1f}"
    )
    if outfile:
        outfile.write(
            f"    TITLE-CONTAINS FALLBACK: kein Treffer, matched={matched_count}, "
            f"evaluated={evaluated_count}, plot_skipped={plot_skipped_count}, "
            f"best_score={best_score:.1f}\n"
        )
    if log_file:
        log_file.write(
            f"    TITLE-CONTAINS FALLBACK: kein Treffer, matched={matched_count}, "
            f"evaluated={evaluated_count}, plot_skipped={plot_skipped_count}, "
            f"best_score={best_score:.1f}\n"
        )
    return None, None


def _runtime_matches(candidate_runtime: int | None, recording_duration: int | None, cfg: RunConfig | None = None) -> bool:
    """True, wenn die Kandidaten-Laufzeit plausibel zur Recording-Länge passt.

    Grenzen kommen aus der Konfiguration (Default-Werte):
      - Obergrenze: Kandidat max. ``runtime_upper_pct`` % länger als Recording.
      - Untergrenze (Minus-Toleranz ``runtime_lower_pct_*``):
          * Recording <= 15 min: ``runtime_lower_pct_short`` %.
          * 15 < Recording <= 60 min: ``runtime_lower_pct_mid`` %.
          * Recording > 60 min: ``runtime_lower_pct_long`` %.
    """
    if candidate_runtime is None or recording_duration is None:
        return True  # unbekannte Laufzeit → kein Runtime-Gate
    cfg = cfg or RunConfig()
    upper_pct = float(getattr(cfg, "runtime_upper_pct", 10))
    lower_short = float(getattr(cfg, "runtime_lower_pct_short", 30))
    lower_mid = float(getattr(cfg, "runtime_lower_pct_mid", 20))
    lower_long = float(getattr(cfg, "runtime_lower_pct_long", 15))

    if candidate_runtime > recording_duration * (1 + upper_pct / 100.0):
        return False

    if recording_duration <= 15:
        lower_pct = lower_short
    elif recording_duration <= 60:
        lower_pct = lower_mid
    else:
        lower_pct = lower_long
    if candidate_runtime < recording_duration * (1 - lower_pct / 100.0):
        return False
    return True


def find_matching_candidate_single_query(
    titles_to_try,
    txt_year,
    txt_description,
    outfile,
    log_file,
    min_plot_words=10,
    *,
    base_path,
    txt_duration: int | None = None,
    cfg: RunConfig | None = None,
    filename_only: bool = False,
):
    """NEUE Standard-Suche: EIN no-year Query über alle Titel, lokale Jahr-Filterung.

    Ersetzt die per-Jahr-Queries (5 pro Titel) durch einen einzigen no-year Call und
    filtert lokal anhand der echten release_date (txt_year ± max_year_offset).
    Optional (cfg.yearless_fallback) folgt der Jahr-lose Title-Contains-Fallback auf
    denselben bereits geladenen Kandidaten.

    `filename_only=True` (keine `.txt`/`.log`-Metadaten): Die Score-Bewertung wird
    übersprungen, weil ihr die Vergleichsbasis fehlt. Stattdessen gewinnt der
    nächstliegende TMDb-Treffer — Jahr als Filter, Titelähnlichkeit als Kriterium,
    bei Gleichstand die TMDb-Reihenfolge.
    """
    cfg = cfg or RunConfig()
    offset = cfg.max_year_offset
    threshold = float(getattr(cfg, "low_score_threshold", 12.0))
    min_title_similarity = 0.55

    def _emit(msg):
        print(msg)
        if outfile:
            outfile.write(msg + "\n")
        if log_file:
            log_file.write(msg + "\n")

    def _release_year(c):
        y = (c.get("release_date") or "")[:4]
        return int(y) if y.isdigit() else None

    def _title_similarity(c):
        ct = (c.get("title") or "").strip()
        co = (c.get("original_title") or "").strip()
        best = 0.0
        for t in titles_to_try or []:
            best = max(best, similarity(t, ct), similarity(t, co))
        return best

    def _describe(candidates, limit: int = 10) -> str:
        """Kandidaten lesbar auflisten: 'Titel' (Jahr, id=…)."""
        parts = []
        for c in candidates[:limit]:
            label = (c.get("title") or c.get("original_title") or "?").strip()
            parts.append(f"'{label}' ({_release_year(c) or '?'}, id={c.get('id')})")
        if len(candidates) > limit:
            parts.append(f"… (+{len(candidates) - limit} weitere)")
        return ", ".join(parts)

    txt_year_int = int(txt_year) if txt_year is not None else None

    if txt_year is not None:
        _emit(f"SINGLE-QUERY: no-year Suche (txt_year={txt_year}, ±{offset})")
    else:
        _emit("SINGLE-QUERY: no-year Suche (ohne txt_year)")

    # 1) EIN no-year Query über alle Titel-Varianten
    all_candidates = search_tmdb_candidates_for_titles(
        titles_to_try, None, outfile=outfile, log_file=log_file,
    )
    if not all_candidates:
        _emit("    -> keine Kandidaten")
        return None, None

    # 2) Jahr-Runde: zuerst mit Titel-Similarity, bei null Treffern als
    # kontrollierter Fallback nur nach Jahr filtern.
    title_similarity_fallback = False
    if txt_year is not None:
        year_candidates = []
        candidates_to_score = []
        for c in all_candidates:
            candidate_title = (c.get("title") or c.get("original_title") or "?").strip()
            candidate_id = c.get("id")
            release_year = _release_year(c)
            if release_year is None:
                _emit(f"      FILTER: '{candidate_title}' (id={candidate_id}) verworfen: kein release_year")
                continue
            if abs(release_year - txt_year_int) > offset:
                _emit(
                    f"      FILTER: '{candidate_title}' (id={candidate_id}) verworfen: "
                    f"Jahr {release_year} außerhalb {txt_year_int}±{offset}"
                )
                continue
            year_candidates.append(c)
            title_sim = _title_similarity(c)
            if title_sim >= min_title_similarity:
                candidates_to_score.append(c)
            else:
                _emit(
                    f"      FILTER: '{candidate_title}' (id={candidate_id}) verworfen: "
                    f"Titelähnlichkeit {title_sim:.2f} < {min_title_similarity:.2f}"
                )
        if not candidates_to_score and year_candidates:
            candidates_to_score = year_candidates
            title_similarity_fallback = True
            _emit(
                f"    -> Fallback: {len(candidates_to_score)} Kandidaten innerhalb "
                f"txt_year±{offset} ohne Title-Sim-Filter"
            )
        else:
            _emit(
                f"    -> {len(candidates_to_score)} Kandidaten innerhalb txt_year±{offset}: "
                f"{_describe(candidates_to_score)}"
            )
    else:
        candidates_to_score = []
        for c in all_candidates:
            title_sim = _title_similarity(c)
            candidate_title = (c.get("title") or c.get("original_title") or "?").strip()
            if title_sim >= min_title_similarity:
                candidates_to_score.append(c)
            else:
                _emit(
                    f"      FILTER: '{candidate_title}' (id={c.get('id')}) verworfen: "
                    f"Titelähnlichkeit {title_sim:.2f} < {min_title_similarity:.2f}"
                )
        if not candidates_to_score and all_candidates:
            candidates_to_score = all_candidates
            title_similarity_fallback = True
            _emit(
                f"    -> Fallback: {len(candidates_to_score)} Kandidaten ohne "
                "Jahr- und Title-Sim-Filter"
            )
        else:
            _emit(
                f"    -> {len(candidates_to_score)} Kandidaten (kein txt_year): "
                f"{_describe(candidates_to_score)}"
            )
    # Wenn die no-year-Suche keinen Kandidaten im Jahresfenster liefert,
    # gezielt mit dem Aufnahmejahr suchen. TMDb rankt seltene Filme sonst
    # unter Umständen außerhalb der ersten Ergebnis-Seite (z. B. Jaffa 2009).
    if txt_year is not None and (not candidates_to_score or title_similarity_fallback):
        targeted_candidates = search_tmdb_candidates_for_titles(
            titles_to_try, txt_year, outfile=outfile, log_file=log_file,
        )
        existing_ids = {c.get("id") for c in all_candidates}
        for candidate in targeted_candidates:
            if candidate.get("id") not in existing_ids:
                all_candidates.append(candidate)
                existing_ids.add(candidate.get("id"))
        if targeted_candidates:
            candidates_to_score = [
                c for c in all_candidates
                if _release_year(c) is not None
                and abs(_release_year(c) - txt_year_int) <= offset
            ]
            title_similarity_fallback = True
            _emit(
                f"    -> Fallback: gezielte TMDb-Jahressuche für {txt_year}, "
                f"{len(candidates_to_score)} Kandidaten im Jahresfenster: "
                f"{_describe(candidates_to_score)}"
            )

    # 3) Nur-Dateiname-Modus: Score hat keine Vergleichsbasis (kein .txt/.log)
    # → nächstliegenden TMDb-Treffer nehmen: Jahr filtert, Titel entscheidet.
    if filename_only:
        pool = all_candidates
        if txt_year_int is not None:
            in_year = [
                c for c in all_candidates
                if _release_year(c) is not None
                and abs(_release_year(c) - txt_year_int) <= offset
            ]
            if in_year:
                pool = in_year
            else:
                _emit(
                    f"      HINWEIS: kein Kandidat in {txt_year_int}±{offset} "
                    "→ nächstliegender Titel aus allen Treffern"
                )
        _emit(f"    -> Auswahl aus {len(pool)} Kandidaten: {_describe(pool)}")
        best_c, best_sim, best_release = None, -1.0, None
        for c in pool:
            sim = _title_similarity(c)
            if sim > best_sim:
                best_c, best_sim, best_release = c, sim, _release_year(c)
        if best_c is None:
            _emit("    -> keine Kandidaten")
            return None, None
        chosen_title = (best_c.get("title") or best_c.get("original_title") or "?").strip()
        _emit(
            f"SINGLE-QUERY: nur Dateiname (keine .txt/.log-Metadaten) -> Score übersprungen; "
            f"nächster TMDb-Treffer: '{chosen_title}' (id={best_c.get('id')}, "
            f"{best_release or '?'}) [Titelähnlichkeit {best_sim:.2f}]"
        )
        if txt_year_int is not None and best_release != txt_year_int:
            _emit(f"      HINWEIS: Jahr {best_release} weicht von {txt_year_int} ab")
        return best_c, best_sim

    # 3) Score + akzeptieren
    scoring_cfg = replace(cfg, write_plot_comparison_data=False, print_score=False)
    best_candidate, best_score = None, -1.0
    devnull_file = None
    try:
        devnull_file = open(os.devnull, "w")
        for idx, c in enumerate(candidates_to_score, 1):
            candidate_title = (c.get("title") or "").strip()
            candidate_year = _release_year(c) or "?"
            tmdb_bundle = fetch_tmdb_bundle(c.get("id"), media_type=c.get("media_type", "movie"))
            tmdb_detail = (tmdb_bundle or {}).get("detail") or {}
            tmdb_runtime = tmdb_detail.get("runtime")
            temp_nfo_root = build_nfo_root_from_tmdb_detail(tmdb_detail)
            nfo_score, _plot_sim, _, _status, _expl = compare_nfo_with_external(
                temp_nfo_root, base_path, devnull_file, devnull_file, scoring_cfg,
            )
            mode = " [Fallback ohne Title-Sim]" if title_similarity_fallback else ""
            _emit(
                f"      [{idx}] '{candidate_title}' ({candidate_year}): "
                f"nfo_score={nfo_score:.1f} (threshold={threshold:.1f}, runtime={tmdb_runtime}){mode}"
            )
            runtime_ok = True
            if cfg.use_runtime_validation:
                runtime_ok = _runtime_matches(tmdb_runtime, txt_duration, cfg)
            if nfo_score >= threshold and runtime_ok:
                _emit(f"      -> AKZEPTIERT: '{candidate_title}' (id={c.get('id')})")
                return c, nfo_score
            if nfo_score >= threshold and not runtime_ok:
                _emit(
                    f"      -> verworfen (Runtime-Plausibilität): runtime={tmdb_runtime} "
                    f"vs recording={txt_duration}"
                )
            if nfo_score > best_score:
                best_score, best_candidate = nfo_score, c

        # 4) Jahr-loser Fallback auf denselben Daten (nur wenn cfg.yearless_fallback)
        if cfg.yearless_fallback and txt_year is not None:
            _emit("    -> Fallback (jahr-los, Title-Contains) auf gespeicherten Kandidaten...")
            fb_cand, fb_score = _evaluate_title_contains_candidates(
                all_candidates, titles_to_try, txt_description, outfile, log_file,
                min_plot_words, base_path, scoring_cfg, threshold, txt_duration, cfg,
            )
            if fb_cand is not None:
                return fb_cand, fb_score
    finally:
        if devnull_file is not None:
            devnull_file.close()

    # Kein Kandidat hat die Annahmeschwelle erreicht → kein Match.
    return None, None


def find_matching_candidate_by_title_contains_plot_fallback(
    titles_to_try,
    txt_description,
    outfile,
    log_file,
    min_plot_words=10,
    *,
    base_path,
    cfg: RunConfig | None = None,
):
    """Fallback fuer create-missing-nfo nach CREATE NFO FAIL.
    Bewertet alle TMDb-Kandidaten ohne Jahresfilter, wenn deren Titel einen der
    gesuchten Titel enthaelt (oder umgekehrt) und ein ausreichend langer Plot
    aus den Volldetails vorliegt.
    """

    def _matches_title_contains(candidate, raw_titles):
        candidate_titles = []
        for value in (candidate.get("title"), candidate.get("original_title")):
            normalized = normalize_title(value or "")
            if normalized:
                candidate_titles.append(normalized)

        if not candidate_titles:
            return False, None

        for raw_title in raw_titles or []:
            normalized_search = normalize_title(raw_title or "")
            if not normalized_search:
                continue
            for normalized_candidate in candidate_titles:
                if normalized_search in normalized_candidate or normalized_candidate in normalized_search:
                    return True, normalized_search
        return False, None

    msg = (
        "CREATE NFO FALLBACK: retrying without year filter for title-contained candidates "
        "with sufficient plot"
    )
    print(msg)
    if outfile:
        outfile.write(msg + '\n')
    if log_file:
        log_file.write(msg + '\n')

    cfg = cfg or RunConfig()
    if not cfg.yearless_fallback:
        return None, None

    candidates = search_tmdb_candidates_for_titles(
        titles_to_try,
        year=None,
        outfile=outfile,
        log_file=log_file,
    )
    if not candidates:
        msg = "    -> Fallback search returned no candidates"
        print(msg)
        if outfile:
            outfile.write(msg + '\n')
        if log_file:
            log_file.write(msg + '\n')
        return None, None

    scoring_cfg = replace(cfg, write_plot_comparison_data=False, print_score=False)

    best_candidate = None
    best_score = -1.0
    fallback_accept_threshold = float(getattr(cfg, 'low_score_threshold', 12.0))
    devnull_file = None
    try:
        devnull_file = open(os.devnull, 'w')

        evaluated_count = 0
        for idx, candidate in enumerate(candidates, 1):
            candidate_title = candidate.get("title") or candidate.get("original_title") or "?"
            candidate_year = (
                (candidate.get("release_date") or "")[:4] if candidate.get("release_date") else "?"
            )
            matches_title, matched_search_title = _matches_title_contains(candidate, titles_to_try)

            if not matches_title:
                continue

            tmdb_bundle = fetch_tmdb_bundle(
                candidate.get("id"),
                media_type=candidate.get("media_type", "movie"),
                current_plot=candidate.get("overview")
            ) or {}
            tmdb_detail = (tmdb_bundle or {}).get("detail") or {}
            candidate_plot = (
                (tmdb_bundle or {}).get("plot") or tmdb_detail.get("overview") or ""
            ).strip()
            if not has_min_words(candidate_plot, min_plot_words):
                msg_skip = (
                    f"    [{idx}] '{candidate_title}' ({candidate_year}): skipped in fallback "
                    f"(title contains '{matched_search_title}', but plot too short)"
                )
                print(msg_skip)
                if outfile:
                    outfile.write(msg_skip + '\n')
                if log_file:
                    log_file.write(msg_skip + '\n')
                continue

            temp_nfo_root = build_nfo_root_from_tmdb_detail(tmdb_detail)
            nfo_score, plot_sim_score, _, plot_sim_status, plot_sim_explanation = compare_nfo_with_external(
                temp_nfo_root,
                base_path,
                devnull_file,
                devnull_file,
                scoring_cfg,
            )
            evaluated_count += 1

            msg_eval = (
                f"    [{idx}] '{candidate_title}' ({candidate_year}): fallback-eval "
                f"title contains '{matched_search_title}', nfo_score={nfo_score:.1f}"
            )
            print(msg_eval)
            if outfile:
                outfile.write(msg_eval + '\n')
            if log_file:
                log_file.write(msg_eval + '\n')

            if cfg.use_plot_similarity:
                if plot_sim_status in ("llm", "error"):
                    llm_msg = "         LLM plot similarity attempted"
                    print(llm_msg)
                    if outfile:
                        outfile.write(llm_msg + '\n')
                    if log_file:
                        log_file.write(llm_msg + '\n')
                elif "error" in plot_sim_status:
                    llm_msg = (
                        f"      -> LLM plot similarity error for candidate "
                        f"'{candidate_title}' ({candidate_year}): {plot_sim_explanation}"
                    )
                    print(llm_msg)
                    if outfile:
                        outfile.write(llm_msg + '\n')
                    if log_file:
                        log_file.write(llm_msg + '\n')

                if plot_sim_score is None:
                    plot_msg = (
                        f"         plot-similarity={plot_sim_status}; "
                        f"explanation={plot_sim_explanation}"
                    )
                else:
                    plot_msg = (
                        f"         plot-similarity={plot_sim_status} "
                        f"score={float(plot_sim_score):.4f}; "
                        f"explanation={plot_sim_explanation}"
                    )
                print(plot_msg)
                if outfile:
                    outfile.write(plot_msg + '\n')
                if log_file:
                    log_file.write(plot_msg + '\n')

            if nfo_score > best_score:
                best_score = nfo_score
                best_candidate = candidate

        if evaluated_count == 0:
            msg = "    -> Fallback found no title-contained candidates with sufficient plot"
            print(msg)
            if outfile:
                outfile.write(msg + '\n')
            if log_file:
                log_file.write(msg + '\n')
            return None, None

        if best_candidate is not None and best_score >= fallback_accept_threshold:
            best_title = best_candidate.get("title") or best_candidate.get("original_title") or "?"
            best_year = (
                (best_candidate.get("release_date") or "")[:4]
                if best_candidate.get("release_date")
                else "?"
            )
            msg = (
                f"    -> Fallback selected best title-contained candidate: "
                f"'{best_title}' ({best_year}) with nfo_score={best_score:.1f}"
            )
            print(msg)
            if outfile:
                outfile.write(msg + '\n')
            if log_file:
                log_file.write(msg + '\n')
            return best_candidate, best_score

        msg = (
            f"    -> Fallback evaluated {evaluated_count} candidate(s), but best nfo_score "
            f"{best_score:.1f} stayed below threshold {fallback_accept_threshold:.1f}"
        )
        print(msg)
        if outfile:
            outfile.write(msg + '\n')
        if log_file:
            log_file.write(msg + '\n')
        return None, None
    finally:
        if devnull_file is not None:
            devnull_file.close()
