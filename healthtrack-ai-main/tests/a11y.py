"""A small, dependency-free HTML accessibility auditor for the app's own pages.

It checks structural rules that can be decided from the markup (it is NOT axe-core and
cannot judge rendered colour, focus order or screen-reader behaviour).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from html.parser import HTMLParser

VOID = {"input", "meta", "link", "br", "hr", "img", "option"}
FOCUSABLE = {"a", "button", "input", "select", "textarea", "summary"}
FORM_CONTROLS = {"input", "select", "textarea"}
SKIP_TYPES = {"hidden", "submit", "button", "image", "reset"}


@dataclass
class Node:
    tag: str
    attrs: dict[str, str | None]
    parent: "Node | None" = None
    text: str = ""
    children: list["Node"] = field(default_factory=list)

    def get(self, name: str, default: str = "") -> str:
        value = self.attrs.get(name)
        return default if value is None else value

    def has(self, name: str) -> bool:
        return name in self.attrs

    def all_text(self) -> str:
        return (self.text + " " + " ".join(c.all_text() for c in self.children)).strip()

    def ancestors(self):
        node = self.parent
        while node:
            yield node
            node = node.parent

    def walk(self):
        yield self
        for child in self.children:
            yield from child.walk()


class _Builder(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = Node("#root", {})
        self.current = self.root

    def handle_starttag(self, tag, attrs):
        node = Node(tag, dict(attrs), self.current)
        self.current.children.append(node)
        if tag not in VOID:
            self.current = node

    def handle_endtag(self, tag):
        node = self.current
        while node is not self.root and node.tag != tag:
            node = node.parent
        if node is not self.root:
            self.current = node.parent

    def handle_data(self, data):
        self.current.text += data


def parse(html: str) -> Node:
    builder = _Builder()
    builder.feed(html)
    return builder.root


def visually_hidden(node: Node) -> bool:
    return "visually-hidden" in node.get("class") or "sr-note" in node.get("class")


def accessible_name(node: Node, by_id: dict[str, Node], labels_for: dict[str, list[Node]]) -> str:
    if node.get("aria-label").strip():
        return node.get("aria-label").strip()
    ref = node.get("aria-labelledby")
    if ref:
        return " ".join(by_id[i].all_text() for i in ref.split() if i in by_id).strip()
    if node.get("id") in labels_for:
        return " ".join(label.all_text() for label in labels_for[node.get("id")]).strip()
    for ancestor in node.ancestors():
        if ancestor.tag == "label":
            return ancestor.all_text()
    if node.tag in ("button", "a", "summary"):
        return node.all_text()
    return node.get("title").strip()


def audit(html: str, page: str = "page") -> list[str]:
    """Return a list of problems (empty = no structural problems found)."""
    root = parse(html)
    nodes = [n for n in root.walk() if n.tag != "#root"]
    problems: list[str] = []
    add = lambda msg: problems.append(f"{page}: {msg}")  # noqa: E731

    html_node = next((n for n in nodes if n.tag == "html"), None)
    if not html_node or not html_node.get("lang"):
        add("<html> needs a lang attribute")
    title = next((n for n in nodes if n.tag == "title"), None)
    if not title or not title.all_text():
        add("page needs a non-empty <title>")

    headings = [(int(n.tag[1]), n.all_text()) for n in nodes if re.fullmatch(r"h[1-6]", n.tag)]
    if [lvl for lvl, _ in headings].count(1) != 1:
        add(f"needs exactly one <h1>, found {[lvl for lvl, _ in headings].count(1)}")
    previous = 0
    for level, text in headings:
        if previous and level > previous + 1:
            add(f"heading level jumps from h{previous} to h{level} ({text[:30]!r})")
        if not text:
            add(f"empty h{level}")
        previous = level

    if not any(n.tag == "main" for n in nodes):
        add("needs a <main> landmark")
    for nav in (n for n in nodes if n.tag == "nav"):
        if not nav.get("aria-label"):
            add("<nav> needs an aria-label")

    ids = [n.get("id") for n in nodes if n.has("id")]
    for dup in {i for i in ids if ids.count(i) > 1}:
        add(f"duplicate id {dup!r}")
    by_id = {n.get("id"): n for n in nodes if n.has("id")}

    skip = next((n for n in nodes if n.tag == "a" and "skip" in n.get("class")), None)
    if skip is None or skip.get("href", "#")[1:] not in by_id:
        add("needs a skip link whose target exists")

    labels_for: dict[str, list[Node]] = {}
    for label in (n for n in nodes if n.tag == "label" and n.has("for")):
        labels_for.setdefault(label.get("for"), []).append(label)
        if label.get("for") not in by_id:
            add(f"<label for={label.get('for')!r}> points at no element")

    for node in nodes:
        if node.get("tabindex").lstrip("-").isdigit() and int(node.get("tabindex")) > 0:
            add(f"positive tabindex on <{node.tag}>")
        if node.has("aria-describedby"):
            for ref in node.get("aria-describedby").split():
                if ref not in by_id:
                    add(f"aria-describedby={ref!r} points at no element")
        if node.has("aria-controls") and node.get("aria-controls") not in by_id:
            add(f"aria-controls={node.get('aria-controls')!r} points at no element")
        if node.tag in FORM_CONTROLS and node.get("type") not in SKIP_TYPES:
            if not accessible_name(node, by_id, labels_for):
                add(f"<{node.tag} name={node.get('name')!r}> has no accessible name")
        if node.tag in ("button", "a", "summary") and not accessible_name(node, by_id, labels_for):
            add(f"<{node.tag}> has no text or aria-label")
        if node.tag == "a" and node.has("href") and not node.get("href"):
            add("link with an empty href")
        if node.tag == "img" and not node.has("alt"):
            add("<img> without alt")
        if node.tag == "meter" and not node.get("aria-label"):
            add("<meter> needs an aria-label")
        if node.tag == "table":
            if not any(c.tag == "th" for c in node.walk()):
                add("table without header cells")
            if any(c.tag == "th" and not c.has("scope") for c in node.walk()):
                add("table <th> without a scope")
        if node.tag == "input" and node.get("type") == "radio":
            if not any(a.tag == "fieldset" for a in node.ancestors()) and not node.get("aria-label"):
                add(f"radio {node.get('name')!r} is not inside a <fieldset>")
        if node.tag == "fieldset":
            kids = [c for c in node.children if c.tag != "#text"]
            if not any(c.tag == "legend" for c in kids) and not any(c.tag == "legend" for c in node.walk()):
                add("<fieldset> without a <legend>")
        if node.tag in ("script", "style") and node.text.strip():
            add(f"inline <{node.tag}> (the CSP forbids it)")
        if node.has("style"):
            add(f"inline style attribute on <{node.tag}> (the CSP forbids it)")
    return problems


# ---------- colour contrast ----------
def _linear(channel: int) -> float:
    c = channel / 255
    return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4


def luminance(hex_colour: str) -> float:
    h = hex_colour.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return 0.2126 * _linear(r) + 0.7152 * _linear(g) + 0.0722 * _linear(b)


def contrast(foreground: str, background: str) -> float:
    a, b = sorted((luminance(foreground), luminance(background)), reverse=True)
    return (a + 0.05) / (b + 0.05)


def css_tokens(css: str) -> dict[str, str]:
    root = re.search(r":root\s*{(.*?)}", css, re.S).group(1)
    return dict(re.findall(r"--([\w-]+):\s*(#[0-9a-fA-F]{6})", root))
