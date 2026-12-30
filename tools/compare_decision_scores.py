#!/usr/bin/env python3
"""Compare saved .plot.txt scores with the configured decision endpoint."""

import argparse
import random
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from movie_metadata import llm
from movie_metadata.config import DEEPMODEL
from movie_metadata.llm_provider import ConfiguredEndpoint, DECISION_PROTOCOLS
from movie_metadata.text_utils import read_text_raw

_PLOT_RE = re.compile(r"(?s)^NFO:\r?\n(.*?)\r?\n______\r?\n\r?\nTXT:\r?\n(.*?)\r?\n#####", re.MULTILINE)
_SCORE_RE = re.compile(r"^similarity_score:[ \t]*([0-9]+(?:\.[0-9]+)?)[ \t]*$", re.MULTILINE)


def read_case(path: Path) -> tuple[str, str, float] | None:
    """Read the exact compared texts and the saved score from a plot report."""
    content = read_text_raw(path)
    plots = _PLOT_RE.search(content)
    score = _SCORE_RE.search(content)
    if not plots or not score:
        return None
    nfo, txt = plots.group(1).strip(), plots.group(2).strip()
    value = float(score.group(1))
    if not 0 <= value <= 1 or not llm.has_meaningful_content(nfo, 10) or not llm.has_meaningful_content(txt, 10):
        return None
    return nfo, txt, value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", required=True, type=Path, help="Directory containing .plot.txt reports")
    parser.add_argument("--limit", type=int, default=20, help="Maximum number of reports (default: 20)")
    parser.add_argument("--seed", type=int, default=42, help="Random sample seed (default: 42)")
    args = parser.parse_args()
    if args.limit <= 0 or not args.cases.is_dir():
        parser.error("--limit must be positive and --cases must be an existing directory")
    cases = []
    for path in sorted(args.cases.rglob("*.plot.txt")):
        case = read_case(path)
        if case is not None:
            cases.append((path, case))
    if not cases:
        print("No comparable plot reports found.", file=sys.stderr)
        return 1
    for info in llm.CLIENTS.values():
        if info.get("disabled"):
            continue
        endpoint = info.get("endpoint")
        if not isinstance(endpoint, ConfiguredEndpoint) or endpoint.api not in DECISION_PROTOCOLS:
            print("Configure only Decisions endpoints for this comparison.", file=sys.stderr)
            return 1
    selected = random.Random(args.seed).sample(cases, min(args.limit, len(cases)))
    llm.ensure_llm_preflight(DEEPMODEL)
    differences = []
    changes = {threshold: 0 for threshold in (0.7, 0.75, 0.8, 0.9)}
    for path, (nfo, txt, old_score) in selected:
        new_score, explanation = llm.smart_compare_cached(nfo, txt)
        if explanation.startswith("LLM error:"):
            print(f"ERROR {path.name}: {explanation}", file=sys.stderr)
            return 1
        differences.append(abs(new_score - old_score))
        for threshold in changes:
            changes[threshold] += (old_score >= threshold) != (new_score >= threshold)
        print(f"{path.name}: saved={old_score:.4f} new={new_score:.4f}")
    print(f"Compared {len(differences)} of {len(cases)} eligible reports; mean absolute difference={statistics.mean(differences):.4f}")
    for threshold, count in changes.items():
        print(f"Threshold {threshold:.2f}: {count} changed decisions")
    print("Saved scores are not ground-truth labels; this comparison does not establish accuracy.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
