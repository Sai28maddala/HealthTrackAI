"""Parse and validate user-supplied symptom text.

This module is deliberately free of any ML dependency: it only turns messy
user input ("Tummy ache,  runny nose; FEVER") into clean, canonical symptom
names that match the model's vocabulary.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

MAX_INPUT_LENGTH = 500
MAX_SYMPTOMS = 15

# Everyday phrases -> canonical vocabulary term.
SYNONYMS: dict[str, str] = {
    "temperature": "fever",
    "high temperature": "fever",
    "feverish": "fever",
    "tummy ache": "abdominal pain",
    "stomach ache": "abdominal pain",
    "stomach pain": "abdominal pain",
    "belly pain": "abdominal pain",
    "throwing up": "vomiting",
    "puking": "vomiting",
    "nauseous": "nausea",
    "feeling sick": "nausea",
    "tired": "fatigue",
    "tiredness": "fatigue",
    "exhaustion": "fatigue",
    "weakness": "fatigue",
    "coughing": "cough",
    "stuffy nose": "congestion",
    "blocked nose": "congestion",
    "nasal congestion": "congestion",
    "sneezes": "sneezing",
    "dizzy": "dizziness",
    "lightheaded": "dizziness",
    "short of breath": "shortness of breath",
    "breathlessness": "shortness of breath",
    "difficulty breathing": "shortness of breath",
    "wheeze": "wheezing",
    "body ache": "body aches",
    "muscle aches": "muscle pain",
    "aching muscles": "muscle pain",
    "joint aches": "joint pain",
    "loose stools": "diarrhea",
    "diarrhoea": "diarrhea",
    "itchy skin": "itching",
    "itchy": "itching",
    "peeing a lot": "frequent urination",
    "burning urination": "painful urination",
    "pain when urinating": "painful urination",
    "thirsty": "increased thirst",
    "excessive thirst": "increased thirst",
    "weight loss": "unexplained weight loss",
    "pale": "pale skin",
    "swollen lymph nodes": "swollen glands",
    "pain when swallowing": "painful swallowing",
    "light sensitivity": "sensitivity to light",
    "photophobia": "sensitivity to light",
    "blurry vision": "blurred vision",
    "phlegm": "mucus production",
    "sputum": "mucus production",
    "rashes": "rash",
    "headaches": "headache",
}

_SPLIT_PATTERN = re.compile(r"[,;\n]+")
_ALLOWED_PATTERN = re.compile(r"^[a-z][a-z \-']*$")


class SymptomInputError(ValueError):
    """Raised when the user's symptom input is invalid."""


@dataclass
class ParsedSymptoms:
    """Result of parsing: recognised symptoms and anything we did not recognise."""

    known: list[str] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)


def normalize(term: str) -> str:
    """Lower-case, trim, collapse whitespace and resolve synonyms."""
    cleaned = re.sub(r"\s+", " ", term.strip().lower())
    return SYNONYMS.get(cleaned, cleaned)


def split_input(raw: str | None) -> list[str]:
    """Split raw text on commas / semicolons / newlines and validate each term.

    Raises SymptomInputError when the input is empty, too long, has too many
    entries, or contains characters that are not plausible in a symptom name.
    """
    if raw is None or not raw.strip():
        raise SymptomInputError("Enter at least one symptom.")
    if len(raw) > MAX_INPUT_LENGTH:
        raise SymptomInputError(f"Symptom text is too long (max {MAX_INPUT_LENGTH} characters).")

    terms: list[str] = []
    for piece in _SPLIT_PATTERN.split(raw):
        term = normalize(piece)
        if not term:
            continue
        if not _ALLOWED_PATTERN.match(term):
            raise SymptomInputError(
                f"'{piece.strip()[:40]}' is not a valid symptom. Use letters, spaces and hyphens only."
            )
        if term not in terms:  # de-duplicate, preserve order
            terms.append(term)

    if not terms:
        raise SymptomInputError("Enter at least one symptom.")
    if len(terms) > MAX_SYMPTOMS:
        raise SymptomInputError(f"Enter at most {MAX_SYMPTOMS} symptoms.")
    return terms


def parse_symptoms(raw: str | None, vocabulary: set[str] | frozenset[str]) -> ParsedSymptoms:
    """Split raw input and separate terms the model knows from those it does not."""
    parsed = ParsedSymptoms()
    for term in split_input(raw):
        (parsed.known if term in vocabulary else parsed.unknown).append(term)
    return parsed
