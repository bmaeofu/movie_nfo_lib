"""Caller-side genre questions, messages and answer parsing."""

from __future__ import annotations

import json
import math
from typing import Any, Sequence

UNKNOWN = "unknown"

_REASON_KEYS = ("grund", "reason", "begruendung", "begründung", "rationale")


def _reason_of(item: dict[str, Any]) -> str:
    """First non-empty reason field of one assignment (the prompt asks 'grund')."""
    for key in _REASON_KEYS:
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return " ".join(value.split())[:200]
    return ""


def _parse_assignments(text: str, count: int) -> dict[int, tuple[str, str]]:
    """Lenient JSON parsing: documented shape, plain index map, optional reason."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in the answer")
    data = json.loads(cleaned[start:end + 1])
    if not isinstance(data, dict):
        raise ValueError("answer is not a JSON object")

    result: dict[int, tuple[str, str]] = {}
    assignments = data.get("assignments")
    if isinstance(assignments, list):
        for item in assignments:
            if not isinstance(item, dict):
                continue
            index, genre = item.get("index"), item.get("genre")
            if isinstance(index, int) and isinstance(genre, str):
                result[index] = (genre.strip().lower(), _reason_of(item))
    if not result:
        # Fallback shape: {"1": "dok", "2": "unknown"}
        for key, value in data.items():
            if isinstance(key, str) and key.isdigit() and isinstance(value, str):
                result[int(key)] = (value.strip().lower(), "")
    return {index: pair for index, pair in result.items() if 1 <= index <= count}



def _decision_genre_code(genre: str, offered: Sequence[str]) -> str:
    """Three-letter code; fall back to the full key only on collisions."""
    short = genre[:3]
    if sum(1 for other in offered if other[:3] == short) == 1:
        return short
    return genre


def _decision_question_key(
    index: int,
    genre: str,
    count: int,
    offered: Sequence[str],
) -> str:
    """Readable Decision ID; the entry prefix is needed only for multi-item chunks."""
    code = _decision_genre_code(genre, offered)
    return code if count == 1 else f"{index}_{code}"



def questions_for(specs: dict, count: int) -> dict:
    """Renumber the caller's question templates for each unresolved subset."""
    labels = list(specs)
    questions = {}
    for number in range(1, count + 1):
        for label, spec in specs.items():
            key = _decision_question_key(number, label, count, labels)
            question = {"type": "noul", "instructions": spec["instructions"].replace("{index}", str(number))}
            if "criteria" in spec:
                question["criteria"] = {k: v.replace("{index}", str(number)) for k, v in spec["criteria"].items()}
            questions[key] = question
    return questions


def _decision_probability(answer: Any) -> float | None:
    if not isinstance(answer, dict) or answer.get("type") != "noul":
        return None
    value = answer.get("noul")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    probability = float(value)
    if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
        return None
    return probability


def _decision_assignments(
    answers: Any,
    count: int,
    offered: Sequence[str],
    threshold: float,
) -> dict[int, tuple[str, str]]:
    if not isinstance(answers, dict):
        raise ValueError("Decisions response is not an object")
    assignments: dict[int, tuple[str, str]] = {}
    for index in range(1, count + 1):
        scored: list[tuple[float, int, str]] = []
        for genre_index, genre in enumerate(offered):
            key = _decision_question_key(index, genre, count, offered)
            probability = _decision_probability(answers.get(key))
            if probability is not None:
                scored.append((probability, -genre_index, genre))
        if not scored:
            raise ValueError(f"missing valid genre answer for entry {index}")
        best_probability, _negative_index, genre = max(scored)
        if best_probability < threshold:
            assignments[index] = (
                UNKNOWN,
                f"Decision max p={best_probability:.2f}",
            )
        else:
            assignments[index] = (genre, f"Decision p={best_probability:.2f}")
    return assignments



def _messages(system: str, menu: str, records: list[dict]) -> list[dict[str, str]]:
    payload = [dict(record, index=i) for i, record in enumerate(records, 1)]
    text = menu + "\n\nAufnahmen:\n" + json.dumps(payload, ensure_ascii=False, indent=1)
    return [{"role": "system", "content": system},
            {"role": "user", "content": text + "\n\nAntworte mit dem JSON-Objekt aus der Anweisung."}]
