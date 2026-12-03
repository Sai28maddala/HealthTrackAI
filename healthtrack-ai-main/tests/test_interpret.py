import pytest

from healthtrack.interpret import interpret, suggest
from healthtrack.symptoms import SymptomInputError


@pytest.fixture(scope="module")
def vocab(model):
    return model.vocabulary


def read(raw, vocab):
    return [(i.term, i.negated, i.status) for i in interpret(raw, vocab).items]


# ---------- negation ----------
@pytest.mark.parametrize(
    "raw, expected",
    [
        ("no fever", [("fever", True, "recognised")]),
        ("without cough", [("cough", True, "recognised")]),
        ("not nausea", [("nausea", True, "recognised")]),
        ("don't have chills", [("chills", True, "recognised")]),
        ("never had rash", [("rash", True, "recognised")]),
        ("No Fever", [("fever", True, "recognised")]),
        ("no tummy ache", [("abdominal pain", True, "recognised")]),  # synonym inside a negation
    ],
)
def test_negation_patterns(raw, expected, vocab):
    assert read(raw, vocab) == expected


def test_no_fever_but_chills_is_two_clauses(vocab):
    assert read("no fever but chills", vocab) == [("fever", True, "recognised"), ("chills", False, "recognised")]


def test_negation_covers_a_list_but_not_a_comma_separated_next_symptom(vocab):
    assert read("no fever or cough, headache", vocab) == [
        ("fever", True, "recognised"), ("cough", True, "recognised"), ("headache", False, "recognised")
    ]
    assert read("without cough and fever", vocab) == [("cough", True, "recognised"), ("fever", True, "recognised")]


def test_symptom_names_containing_and_are_not_split(vocab):
    assert read("cold hands and feet", vocab) == [("cold hands and feet", False, "recognised")]
    assert read("no cold hands and feet", vocab) == [("cold hands and feet", True, "recognised")]


def test_words_that_merely_start_with_no_are_not_negations(vocab):
    assert read("nosebleed", vocab) == [("nosebleed", False, "recognised")]


def test_plain_input_needs_no_confirmation(vocab):
    assert not interpret("fever, cough, tummy ache", vocab).needs_confirmation
    assert not interpret("toothache", vocab).needs_confirmation  # unknown, no suggestion: reported on the results page
    assert interpret("no fever", vocab).needs_confirmation


# ---------- typos ----------
@pytest.mark.parametrize("typo, expected", [("hedache", "headache"), ("feaver", "fever"), ("nausia", "nausea"), ("diarhea", "diarrhea")])
def test_typos_get_a_suggestion_never_an_automatic_fix(typo, expected, vocab):
    [item] = interpret(typo, vocab).items
    assert item.status == "suggested" and expected in item.suggestions
    assert interpret(typo, vocab).needs_confirmation


def test_suggestions_resolve_synonyms_to_canonical_names(vocab):
    # "tummy aache" is close to the everyday phrase "tummy ache", which means abdominal pain
    assert suggest("tummy aache", vocab)[0] == "abdominal pain"
    assert suggest("throwng up", vocab)[0] == "vomiting"


def test_short_words_and_unrelated_words_get_no_suggestion(vocab):
    assert suggest("hed", vocab) == ()
    assert suggest("qwertyuiop", vocab) == ()
    assert read("zzzz", vocab) == [("zzzz", False, "unknown")]


def test_suggestions_are_capped_and_in_the_vocabulary(vocab):
    options = suggest("fevr", vocab)
    assert 1 <= len(options) <= 3 and all(o in vocab for o in options)


# ---------- resolving: nothing is applied unless confirmed ----------
def test_unconfirmed_corrections_are_not_used(vocab):
    resolved = interpret("hedache, fever", vocab).resolve()
    assert resolved.positives == ["fever"] and resolved.skipped == ["hedache"]
    assert resolved.text == "fever"


def test_a_confirmed_correction_is_used(vocab):
    resolved = interpret("hedache, fever", vocab).resolve({("hedache", "headache")})
    assert resolved.positives == ["headache", "fever"] and resolved.skipped == []


def test_a_correction_this_reading_never_offered_is_ignored(vocab):
    resolved = interpret("hedache", vocab).resolve({("hedache", "chest pain"), ("fever", "rash")})
    assert resolved.positives == [] and resolved.skipped == ["hedache"]  # the browser cannot invent a fix


def test_a_negated_typo_can_be_confirmed_as_absent(vocab):
    resolved = interpret("no feaver, cough", vocab).resolve({("feaver", "fever")})
    assert resolved.negated == ["fever"] and resolved.positives == ["cough"]


def test_ambiguous_no_fever_but_chills(vocab):
    resolved = interpret("no fever but chills", vocab).resolve()
    assert resolved.positives == ["chills"] and resolved.negated == ["fever"]


def test_a_symptom_entered_both_ways_is_treated_as_present(vocab):
    resolved = interpret("fever, no fever", vocab).resolve()
    assert resolved.positives == ["fever"] and resolved.negated == [] and resolved.conflicts == ["fever"]


def test_unknown_words_stay_in_the_text_so_the_normal_notice_appears(vocab):
    resolved = interpret("fever, toothache, no sneezing, no toothache", vocab).resolve()
    assert resolved.text == "fever, toothache" and resolved.negated == ["sneezing"]


# ---------- bad input ----------
@pytest.mark.parametrize("raw", ["", "   ", ",,,", None])
def test_empty_input_is_rejected(raw, vocab):
    with pytest.raises(SymptomInputError, match="at least one"):
        interpret(raw, vocab)


@pytest.mark.parametrize("raw", ["no fever<script>", "fever, cough123", "DROP TABLE;--x1", "a" * 501])
def test_invalid_characters_and_length_are_rejected(raw, vocab):
    with pytest.raises(SymptomInputError):
        interpret(raw, vocab)
