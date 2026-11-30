"""Turn an HTML page into UI text segments and score each one.

Segmentation is deliberately simple: every block-level element that has its
own visible text becomes one segment. This roughly matches how the training
data was collected (Yada et al. segmented pages into text blocks).
"""

from __future__ import annotations

import html
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString, Tag

from .model import DarkScanModel, Prediction

SKIP_TAGS = {"script", "style", "noscript", "template", "svg", "head", "title", "meta"}
# Structural blocks plus standalone controls (buttons, links, labels).
# Inline tags like <span>/<strong> stay part of their parent's text, so
# "Only <b>3</b> left" is kept as one segment.
BLOCK_TAGS = {
    "p",
    "div",
    "section",
    "article",
    "aside",
    "header",
    "footer",
    "nav",
    "main",
    "li",
    "ul",
    "ol",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "button",
    "a",
    "label",
    "td",
    "th",
    "summary",
    "figcaption",
    "option",
    "form",
    "dialog",
    "blockquote",
}
MIN_CHARS, MAX_CHARS = 2, 400


def _has_block_child_with_text(tag: Tag) -> bool:
    return any(isinstance(c, Tag) and c.name in BLOCK_TAGS and c.get_text(strip=True) for c in tag.children)


def extract_segments(page_html: str) -> list[str]:
    """Return de-duplicated visible text segments in document order."""
    soup = BeautifulSoup(page_html, "html.parser")
    for tag in soup.find_all(SKIP_TAGS):
        tag.decompose()

    segments: list[str] = []
    seen: set[str] = set()
    for tag in soup.find_all(BLOCK_TAGS):
        if _has_block_child_with_text(tag):
            # Use only the text directly inside this element.
            text = " ".join(c.strip() for c in tag.children if isinstance(c, NavigableString) and c.strip())
        else:
            text = tag.get_text(" ", strip=True)
        text = " ".join(text.split())
        if MIN_CHARS <= len(text) <= MAX_CHARS and text.lower() not in seen:
            seen.add(text.lower())
            segments.append(text)
    return segments


def scan_html(page_html: str, model: DarkScanModel) -> list[Prediction]:
    return model.predict(extract_segments(page_html))


def scan_file(path: Path | str, model: DarkScanModel) -> list[Prediction]:
    return scan_html(Path(path).read_text(encoding="utf-8", errors="ignore"), model)


_REPORT_CSS = """
body{font-family:system-ui,sans-serif;max-width:880px;margin:40px auto;padding:0 20px;color:#1d1d1f}
h1{font-size:22px} .meta{color:#666;margin-bottom:24px}
table{border-collapse:collapse;width:100%} td,th{padding:8px 10px;border-bottom:1px solid #eee;text-align:left;vertical-align:top}
th{font-size:12px;text-transform:uppercase;color:#666}
.pill{display:inline-block;padding:2px 8px;border-radius:999px;font-size:12px;background:#ffe3e0;color:#a1170c}
.bar{height:6px;background:#eee;border-radius:3px;width:90px}.bar>i{display:block;height:6px;border-radius:3px;background:#e5484d}
.ev{color:#666;font-size:12px}
"""


def render_report(predictions: list[Prediction], source: str) -> str:
    """Standalone HTML report of flagged segments."""
    flagged = sorted((p for p in predictions if p.is_dark), key=lambda p: -p.score)
    rows = "".join(
        f"<tr><td>{html.escape(p.text)}<div class='ev'>{html.escape(', '.join(p.evidence))}</div></td>"
        f"<td><span class='pill'>{html.escape(p.category)}</span></td>"
        f"<td><div class='bar'><i style='width:{p.score * 100:.0f}%'></i></div>{p.score:.2f}</td></tr>"
        for p in flagged
    )
    body = rows or "<tr><td colspan=3>No dark patterns flagged.</td></tr>"
    return (
        f"<!doctype html><html><head><meta charset='utf-8'><title>darkscan report</title>"
        f"<style>{_REPORT_CSS}</style></head><body><h1>darkscan report</h1>"
        f"<div class='meta'>{html.escape(source)} &middot; {len(predictions)} segments &middot; "
        f"{len(flagged)} flagged</div><table><tr><th>Text</th><th>Type</th><th>Score</th></tr>"
        f"{body}</table></body></html>"
    )
