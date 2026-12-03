import pytest

from healthtrack.symptoms import (
    MAX_INPUT_LENGTH,
    MAX_SYMPTOMS,
    SymptomInputError,
    normalize,
    parse_symptoms,
    split_input,
)

VOCAB = {"fever", "cough", "abdominal pain", "runny nose"}


def test_empty_input_is_rejected():
    for raw in (None, "", "   ", "\n"):
        with pytest.raises(SymptomInputError, match="at least one"):
            split_input(raw)


def test_only_separators_is_rejected():
    with pytest.raises(SymptomInputError):
        split_input(" , ;; ,")


def test_splits_on_commas_semicolons_and_newlines():
    assert split_input("fever, cough; runny nose\nheadache") == ["fever", "cough", "runny nose", "headache"]


def test_normalisation_trims_lowercases_and_collapses_whitespace():
    assert normalize("  RUNNY    Nose ") == "runny nose"


def test_synonyms_are_resolved():
    assert split_input("Tummy ache, temperature") == ["abdominal pain", "fever"]


def test_duplicates_are_removed_preserving_order():
    assert split_input("cough, Cough, fever, tummy ache, abdominal pain") == ["cough", "fever", "abdominal pain"]


@pytest.mark.parametrize("bad", ["fever<script>", "cough123", "DROP TABLE;--x1", "fever, 42"])
def test_invalid_characters_are_rejected(bad):
    with pytest.raises(SymptomInputError, match="not a valid symptom"):
        split_input(bad)


def test_too_long_input_is_rejected():
    with pytest.raises(SymptomInputError, match="too long"):
        split_input("a" * (MAX_INPUT_LENGTH + 1))


def test_too_many_symptoms_is_rejected():
    raw = ", ".join(f"symptom {chr(97 + i)}" for i in range(MAX_SYMPTOMS + 1))
    with pytest.raises(SymptomInputError, match="at most"):
        split_input(raw)


def test_parse_separates_known_and_unknown():
    parsed = parse_symptoms("fever, toothache, cough", VOCAB)
    assert parsed.known == ["fever", "cough"]
    assert parsed.unknown == ["toothache"]
