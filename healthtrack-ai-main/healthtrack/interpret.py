"""Read free text the way a person writes it: negations ("no fever") and typos ("hedache").

Nothing here is applied silently. interpret() only proposes a reading; the app shows it and the
user confirms or edits it before any prediction. Suggestions are made with difflib (standard
library), and a suggestion is used only if the user explicitly accepts that exact (typo, choice)
pair, which the server re-derives itself, so the browser cannot invent a correction.
No ML imports: this sits beside symptoms.py at the bottom of the stack.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Collection, Iterable
from dataclasses import dataclass

from healthtrack.symptoms import (
    _ALLOWED_PATTERN,
    _SPLIT_PATTERN,
    MAX_INPUT_LENGTH,
    SYNONYMS,
    SymptomInputError,
)

MIN_TYPO_LENGTH = 4  # shorter words give nonsense matches
SUGGESTION_CUTOFF = 0.75  # difflib similarity needed to propose a correction
MAX_SUGGESTIONS = 3

_NEGATION = re.compile(
    r"^(?:no|not|without|never had|denies|don't have|do not have|dont have|haven't had|have no)\s+(.+)$"
)
_CLAUSE_SPLIT = re.compile(r"\s+but\s+")  # "no fever but chills" -> two clauses
_LIST_SPLIT = re.compile(r"\s+(?:and|or|nor)\s+")  # "no fever or cough", "fever and cough"


@dataclass(frozen=True)
class Item:
    original: str  # what the user wrote for this part
    term: str  # lower-cased text without the negation word, synonyms resolved
    negated: bool
    status: str  # "recognised" | "suggested" | "unknown"
    suggestions: tuple[str, ...] = ()  # canonical symptom names to offer when status == "suggested"


@dataclass(frozen=True)
class Resolved:
    positives: list[str]  # symptoms the user has
    negated: list[str]  # symptoms the user says they do not have
    unknown: list[str]  # not recognised and not corrected: reported later as left out
    skipped: list[str]  # typos the user did not confirm: left out
    conflicts: list[str]  # entered both as present and absent: treated as present

    @property
    def text(self) -> str:
        """The symptom text to hand to the normal pipeline (unknown words stay so they are reported)."""
        return ", ".join([*self.positives, *self.unknown])


@dataclass(frozen=True)
class Interpretation:
    items: list[Item]

    @property
    def needs_confirmation(self) -> bool:
        """Negations and proposed corrections always need a look before predicting."""
        return any(i.negated or i.status == "suggested" for i in self.items)

    def fixes(self) -> set[tuple[str, str]]:
        """Every (typo, choice) pair this reading would offer."""
        return {(i.term, choice) for i in self.items if i.status == "suggested" for choice in i.suggestions}

    def resolve(self, accepted: Collection[tuple[str, str]] = ()) -> Resolved:
        """Apply the reading. `accepted` holds the (typo, choice) pairs the user confirmed; pairs this
        reading would not itself offer are ignored, and unconfirmed typos are skipped, never guessed."""
        offered = self.fixes()
        chosen = {typo: choice for typo, choice in accepted if (typo, choice) in offered}
        positives: list[str] = []
        negated: list[str] = []
        unknown: list[str] = []
        skipped: list[str] = []
        for item in self.items:
            term, target = item.term, None
            if item.status == "recognised":
                target = term
            elif item.status == "suggested":
                target = chosen.get(term)
                if target is None:
                    skipped.append(item.original)
                    continue
            else:
                if not item.negated:
                    unknown.append(term)
                continue
            bucket = negated if item.negated else positives
            if target not in bucket:
                bucket.append(target)
        conflicts = [s for s in negated if s in positives]
        return Resolved(positives, [s for s in negated if s not in positives], unknown, skipped, conflicts)


def suggest(term: str, vocabulary: Collection[str]) -> tuple[str, ...]:
    """Up to three canonical symptom names close to a misspelt `term`, best first."""
    if len(term) < MIN_TYPO_LENGTH:
        return ()
    candidates = sorted(set(vocabulary) | set(SYNONYMS))
    close = difflib.get_close_matches(term, candidates, n=MAX_SUGGESTIONS, cutoff=SUGGESTION_CUTOFF)
    canonical = [SYNONYMS.get(c, c) for c in close]
    return tuple(dict.fromkeys(c for c in canonical if c in vocabulary))


def _classify(original: str, term: str, negated: bool, vocabulary: Collection[str]) -> Item:
    canonical = SYNONYMS.get(term, term)
    if canonical in vocabulary:
        return Item(original, canonical, negated, "recognised")
    options = suggest(term, vocabulary)
    return Item(original, term, negated, "suggested" if options else "unknown", options)


def interpret(raw: str | None, vocabulary: Collection[str]) -> Interpretation:
    """Propose a reading of `raw`. Raises SymptomInputError for empty, over-long or odd-looking input."""
    if raw is None or not raw.strip():
        raise SymptomInputError("Enter at least one symptom.")
    if len(raw) > MAX_INPUT_LENGTH:
        raise SymptomInputError(f"Symptom text is too long (max {MAX_INPUT_LENGTH} characters).")

    items: list[Item] = []
    for piece in _SPLIT_PATTERN.split(raw):
        for clause in _CLAUSE_SPLIT.split(re.sub(r"\s+", " ", piece.strip().lower())):
            if not clause:
                continue
            if not _ALLOWED_PATTERN.match(clause):
                raise SymptomInputError(
                    f"'{clause[:40]}' is not a valid symptom. Use letters, spaces and hyphens only."
                )
            items.extend(_read_clause(clause, vocabulary))
    if not items:
        raise SymptomInputError("Enter at least one symptom.")
    return Interpretation(items)


def _read_clause(clause: str, vocabulary: Collection[str]) -> Iterable[Item]:
    if SYNONYMS.get(clause, clause) in vocabulary:  # "cold hands and feet" must not be split
        return [_classify(clause, clause, False, vocabulary)]
    match = _NEGATION.match(clause)
    negated, body = (True, match.group(1)) if match else (False, clause)
    if SYNONYMS.get(body, body) in vocabulary:
        parts = [body]
    else:
        parts = [p for p in _LIST_SPLIT.split(body) if p]
    return [_classify(part, part, negated, vocabulary) for part in parts]
