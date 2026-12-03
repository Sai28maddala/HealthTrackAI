import re
from pathlib import Path

import pytest

from healthtrack.app import create_app
from tests.a11y import audit, contrast, css_tokens, parse

TOKEN = "test-token"
CSS = (Path(__file__).resolve().parents[1] / "healthtrack" / "static" / "style.css").read_text()


@pytest.fixture(scope="module")
def pages(trained, tmp_path_factory):
    """Render every kind of page once, with data present so lists, tables and forms exist."""
    app = create_app({
        "TESTING": True, "MODEL_PATH": str(trained["model_path"]), "METRICS_PATH": str(trained["metrics_path"]),
        "DB_PATH": str(tmp_path_factory.mktemp("a11y") / "a.db"), "LLM_EXPLAINER": object(),
    })
    c = app.test_client()
    with c.session_transaction() as s:
        s["csrf"] = TOKEN
    post = lambda url, **d: c.post(url, data={"csrf_token": TOKEN, **d}).get_data(as_text=True)  # noqa: E731
    c.post("/save", data={"csrf_token": TOKEN, "symptoms": "fever, body aches, chills", "episode": "Flu"})
    c.post("/save", data={"csrf_token": TOKEN, "symptoms": "fever, cough", "episode": "Flu"})
    saved = c.get("/saved").get_data(as_text=True)
    detail = re.search(r'href="(/saved/\d+)"', saved).group(1)
    return {
        "home": c.get("/").get_data(as_text=True),
        "home with error": post("/check", symptoms=""),
        "results": post("/check", symptoms="fever, cough", severity="mild"),
        "results with urgent banner": post("/check", symptoms="chest pain, shortness of breath"),
        "results after an answer": post("/check", symptoms="fever, cough", answer_no="chills"),
        "results with raised level": post("/check", symptoms="fever, cough", severity="mild", duration_value="4"),
        "no prediction": post("/check", symptoms="toothache"),
        "confirm step": post("/check", symptoms="no chills, hedache, fever"),
        "saved list": saved,
        "saved detail": c.get(detail).get_data(as_text=True),
        "diary": c.get("/diary").get_data(as_text=True),
        "timeline": c.get("/diary/timeline?name=Flu").get_data(as_text=True),
        "model page": c.get("/model").get_data(as_text=True),
        "privacy": c.get("/privacy").get_data(as_text=True),
        "404": c.get("/missing").get_data(as_text=True),
    }


PAGE_NAMES = [
    "home", "home with error", "results", "results with urgent banner", "results after an answer",
    "results with raised level", "no prediction", "confirm step", "saved list", "saved detail",
    "diary", "timeline", "model page", "privacy", "404",
]


@pytest.mark.parametrize("name", PAGE_NAMES)
def test_page_has_no_structural_accessibility_problems(pages, name):
    assert audit(pages[name], name) == []


def test_the_auditor_really_finds_problems():
    bad = (
        "<html><head></head><body><h1>a</h1><h1>b</h1><h3>c</h3><input name='x'><button></button>"
        "<img src='a.png'><label for='nope'>x</label><div id='d'></div><div id='d'></div>"
        "<table><tr><td>1</td></tr></table><a href=''>x</a><div tabindex='3' style='color:red'></div>"
        "<fieldset><input type='radio' name='r' value='1'></fieldset><script>var a=1</script></body></html>"
    )
    problems = " | ".join(audit(bad, "bad"))
    for expected in ("lang", "<title>", "exactly one <h1>", "jumps from h1 to h3", "<main>", "skip link", "no accessible name",
                     "no text or aria-label", "without alt", "points at no element", "duplicate id", "without header cells",
                     "empty href", "positive tabindex", "inline style", "without a <legend>", "inline <script>"):
        assert expected in problems, expected


def test_every_form_control_on_the_home_page_is_labelled(pages):
    root = parse(pages["home"])
    controls = [n for n in root.walk() if n.tag in ("input", "select", "textarea") and n.get("type") != "hidden"]
    assert len(controls) >= 12  # symptom box, severity, duration, score, age, onset, filters, ...
    assert audit(pages["home"], "home") == []


def test_every_page_uses_native_controls_so_the_keyboard_works(pages):
    for name in PAGE_NAMES:
        root = parse(pages[name])
        for node in root.walk():
            assert node.get("role") not in ("button", "link"), (name, node.tag)  # no div-buttons
            assert not node.has("onclick"), (name, node.tag)


def test_urgent_banner_and_notices_are_announced(pages):
    assert 'role="alert"' in pages["results with urgent banner"]
    assert 'role="status"' in pages["results with raised level"]


def test_validation_errors_are_linked_to_their_field(pages):
    html = pages["home with error"]
    assert 'aria-invalid="true"' in html and 'role="alert"' in html
    described = re.search(r'aria-describedby="([^"]+)"', html).group(1).split()
    assert "symptoms-error" in described


# ---------- colour contrast of the real palette (WCAG AA, 4.5:1 for normal text) ----------
@pytest.fixture(scope="module")
def tokens():
    return css_tokens(CSS)


@pytest.mark.parametrize(
    "foreground, background",
    [
        ("ink", "paper"), ("ink", "surface"), ("muted", "paper"), ("muted", "surface"), ("muted", "pine-light"),
        ("pine", "surface"), ("pine", "paper"), ("pine-dark", "pine-light"), ("pine-dark", "surface"),
        ("danger", "danger-bg"), ("danger", "surface"), ("amber", "amber-bg"), ("amber", "surface"),
    ],
)
def test_text_colour_pairs_meet_wcag_aa(tokens, foreground, background):
    assert contrast(tokens[foreground], tokens[background]) >= 4.5, (foreground, background)


@pytest.mark.parametrize("background", ["pine", "pine-dark", "danger"])
def test_white_text_on_buttons_and_badges_meets_wcag_aa(tokens, background):
    assert contrast("#ffffff", tokens[background]) >= 4.5


def test_contrast_helper_matches_known_values():
    assert contrast("#000000", "#ffffff") == pytest.approx(21.0, rel=1e-3)
    assert contrast("#777777", "#ffffff") == pytest.approx(4.48, abs=0.02)
