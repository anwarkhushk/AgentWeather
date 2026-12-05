"""
Commercial SaaS dark-theme design system and HTML component primitives
for the AgentWeather Phase 6 Dashboard.

Design principles:
- Deep charcoal-navy canvas (#070D19) with restrained elevated surfaces (#0D1628, #121F38)
- Subtle cyan (#22D3EE / #38BDF8) and teal (#14B8A6) accents; semantic status colors used sparingly
- Clean typography, generous whitespace, hairline borders, zero garish glows or excessive boxes
- Works seamlessly alongside `phase6/dashboard/.streamlit/config.toml` and also holds up standalone
  on Streamlit Community Cloud even if only `app.py` is loaded.
"""

from __future__ import annotations

import html
from typing import Any

PREMIUM_THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --aw-canvas: #070D19;
    --aw-sidebar: #091120;
    --aw-surface: #0D1628;
    --aw-surface-2: #121F38;
    --aw-surface-hover: #162644;
    --aw-border: rgba(148, 163, 184, 0.14);
    --aw-border-strong: rgba(148, 163, 184, 0.24);
    --aw-text: #EDF2F9;
    --aw-text-secondary: #B8C5D9;
    --aw-muted: #7F91AC;
    --aw-cyan: #38BDF8;
    --aw-teal: #14B8A6;
    --aw-amber: #F59E0B;
    --aw-red: #F87171;
    --aw-green: #34D399;
    --aw-shadow: 0 4px 20px rgba(2, 6, 18, 0.32);
}

html, body, .stApp {
    background-color: var(--aw-canvas) !important;
    color: var(--aw-text) !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    -webkit-font-smoothing: antialiased;
}

/* Subtle top chrome */
[data-testid="stHeader"] {
    background-color: rgba(7, 13, 25, 0.82) !important;
    backdrop-filter: blur(10px);
    border-bottom: 1px solid var(--aw-border);
}

/* Main container spacing */
.block-container {
    padding-top: 1.75rem !important;
    padding-bottom: 3rem !important;
    padding-left: 2.25rem !important;
    padding-right: 2.25rem !important;
    max-width: 1420px !important;
}

/* Sidebar Shell */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #091120 0%, #070E1C 100%) !important;
    border-right: 1px solid var(--aw-border) !important;
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.15rem !important;
}

/* Transform sidebar radio into sleek SaaS navigation items */
[data-testid="stSidebar"] [role="radiogroup"] {
    gap: 0.28rem !important;
}

[data-testid="stSidebar"] [role="radiogroup"] label {
    background: transparent !important;
    border: 1px solid transparent !important;
    border-radius: 9px !important;
    padding: 0.56rem 0.8rem !important;
    margin: 0 !important;
    transition: background 140ms ease, border-color 140ms ease, color 140ms ease !important;
    cursor: pointer !important;
    width: 100% !important;
}

[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: rgba(56, 189, 248, 0.06) !important;
    border-color: rgba(56, 189, 248, 0.14) !important;
}

/* Hide default radio bullet circle inside sidebar navigation */
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {
    display: none !important;
}

[data-testid="stSidebar"] [role="radiogroup"] label p {
    font-size: 0.89rem !important;
    font-weight: 500 !important;
    color: var(--aw-text-secondary) !important;
    margin: 0 !important;
}

/* Active navigation item indicator */
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(90deg, rgba(56, 189, 248, 0.14) 0%, rgba(20, 184, 166, 0.06) 100%) !important;
    border-color: rgba(56, 189, 248, 0.30) !important;
    box-shadow: inset 3px 0 0 var(--aw-cyan) !important;
}

[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {
    color: var(--aw-text) !important;
    font-weight: 600 !important;
}

/* Brand Block in Sidebar */
.aw-brand {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    padding: 0.35rem 0.2rem 1.05rem 0.2rem;
    margin-bottom: 0.85rem;
    border-bottom: 1px solid var(--aw-border);
}
.aw-brand-mark {
    width: 36px;
    height: 36px;
    border-radius: 10px;
    background: linear-gradient(135deg, rgba(56, 189, 248, 0.22) 0%, rgba(20, 184, 166, 0.24) 100%);
    border: 1px solid rgba(56, 189, 248, 0.35);
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
.aw-brand-name {
    font-size: 1.05rem;
    font-weight: 700;
    color: var(--aw-text);
    letter-spacing: -0.02em;
    line-height: 1.15;
}
.aw-brand-sub {
    font-size: 0.72rem;
    color: var(--aw-muted);
    letter-spacing: 0.01em;
    margin-top: 0.1rem;
}
.aw-nav-kicker {
    font-size: 0.68rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: var(--aw-muted);
    padding: 0 0.35rem;
    margin: 0.2rem 0 0.45rem 0;
}
.aw-sidebar-meta {
    background: rgba(13, 22, 40, 0.72);
    border: 1px solid var(--aw-border);
    border-radius: 10px;
    padding: 0.75rem 0.85rem;
    margin-top: 0.85rem;
    font-size: 0.76rem;
    color: var(--aw-muted);
    line-height: 1.55;
}
.aw-sidebar-meta strong {
    color: var(--aw-text-secondary);
    font-weight: 600;
}
.aw-live-dot {
    display: inline-block;
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--aw-green);
    margin-right: 0.4rem;
    vertical-align: middle;
}

/* Typography & Restraint */
h1, h2, h3, h4 {
    color: var(--aw-text) !important;
    letter-spacing: -0.02em !important;
    font-weight: 600 !important;
}

/* Page Header (Clean, editorial SaaS — NOT an oversized loud box) */
.aw-page-header {
    padding-bottom: 1.1rem;
    margin-bottom: 1.35rem;
    border-bottom: 1px solid var(--aw-border);
}
.aw-page-eyebrow {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: var(--aw-cyan);
    margin-bottom: 0.32rem;
}
.aw-page-title {
    font-size: 1.52rem;
    font-weight: 700;
    color: var(--aw-text);
    letter-spacing: -0.025em;
    margin: 0 0 0.35rem 0;
    line-height: 1.2;
}
.aw-page-desc {
    font-size: 0.9rem;
    color: var(--aw-muted);
    margin: 0;
    max-width: 880px;
    line-height: 1.5;
}
.aw-pill-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-top: 0.85rem;
    align-items: center;
}

/* Clean Section Heading */
.aw-section-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 1rem;
    margin: 1.55rem 0 0.75rem 0;
}
.aw-section-title {
    font-size: 1.02rem;
    font-weight: 600;
    color: var(--aw-text);
    letter-spacing: -0.015em;
}
.aw-section-sub {
    font-size: 0.8rem;
    color: var(--aw-muted);
}

/* Pills / Status Badges */
.aw-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.22rem 0.62rem;
    border-radius: 999px;
    font-size: 0.73rem;
    font-weight: 500;
    letter-spacing: 0.01em;
    border: 1px solid var(--aw-border);
    background: rgba(15, 26, 46, 0.72);
    color: var(--aw-text-secondary);
}
.aw-pill.ok {
    background: rgba(52, 211, 153, 0.10);
    color: #6EE7B7;
    border-color: rgba(52, 211, 153, 0.26);
}
.aw-pill.info {
    background: rgba(56, 189, 248, 0.10);
    color: #7DD3FC;
    border-color: rgba(56, 189, 248, 0.26);
}
.aw-pill.warn {
    background: rgba(245, 158, 11, 0.10);
    color: #FCD34D;
    border-color: rgba(245, 158, 11, 0.28);
}
.aw-pill.error {
    background: rgba(248, 113, 113, 0.12);
    color: #FCA5A5;
    border-color: rgba(248, 113, 113, 0.30);
}

/* Featured Primary Weather Strip (Top 3 Headline Metrics) */
.aw-headline-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.85rem;
    margin-bottom: 1rem;
}
.aw-headline-tile {
    background: linear-gradient(180deg, rgba(18, 31, 56, 0.85) 0%, rgba(13, 22, 40, 0.92) 100%);
    border: 1px solid var(--aw-border);
    border-radius: 12px;
    padding: 1.05rem 1.15rem;
    box-shadow: var(--aw-shadow);
}
.aw-headline-kicker {
    font-size: 0.71rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--aw-muted);
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0.45rem;
}
.aw-headline-num {
    font-size: 1.95rem;
    font-weight: 700;
    color: var(--aw-text);
    letter-spacing: -0.03em;
    line-height: 1.1;
}
.aw-headline-unit {
    font-size: 0.9rem;
    font-weight: 500;
    color: var(--aw-cyan);
    margin-left: 0.22rem;
}
.aw-headline-foot {
    font-size: 0.79rem;
    color: var(--aw-muted);
    margin-top: 0.5rem;
    line-height: 1.4;
}

/* Unified Hairline Secondary Metric Bar (avoids excessive boxed cards) */
.aw-strip {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    background: var(--aw-surface);
    border: 1px solid var(--aw-border);
    border-radius: 12px;
    overflow: hidden;
    margin-top: 0.25rem;
    margin-bottom: 1.15rem;
}
.aw-strip-cell {
    padding: 0.95rem 1.05rem;
    border-right: 1px solid var(--aw-border);
}
.aw-strip-cell:last-child {
    border-right: none;
}
.aw-strip-label {
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--aw-muted);
    margin-bottom: 0.35rem;
}
.aw-strip-value {
    font-size: 1.28rem;
    font-weight: 700;
    color: var(--aw-text);
    letter-spacing: -0.02em;
    line-height: 1.2;
}
.aw-strip-unit {
    font-size: 0.8rem;
    font-weight: 500;
    color: var(--aw-teal);
    margin-left: 0.2rem;
}
.aw-strip-sub {
    font-size: 0.76rem;
    color: var(--aw-muted);
    margin-top: 0.35rem;
    line-height: 1.35;
}
.aw-mono-tag {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.69rem;
    color: #93A8C6;
    margin-top: 0.35rem;
    display: block;
}

/* News-Style Weather Briefing */
.aw-briefing {
    background: linear-gradient(160deg, rgba(16, 29, 53, 0.92) 0%, rgba(11, 20, 38, 0.96) 100%);
    border: 1px solid var(--aw-border-strong);
    border-left: 3px solid var(--aw-cyan);
    border-radius: 12px;
    padding: 1.25rem 1.45rem;
    box-shadow: var(--aw-shadow);
    margin-bottom: 0.85rem;
}
.aw-briefing-kicker {
    font-size: 0.7rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: var(--aw-cyan);
    margin-bottom: 0.35rem;
}
.aw-briefing-headline {
    font-size: 1.06rem;
    font-weight: 600;
    color: var(--aw-text);
    margin: 0 0 0.7rem 0;
    line-height: 1.35;
}
.aw-briefing-body {
    font-size: 0.91rem;
    color: #D5E0EE;
    line-height: 1.68;
    margin: 0 0 0.65rem 0;
}
.aw-briefing-foot {
    font-size: 0.75rem;
    color: var(--aw-muted);
    padding-top: 0.6rem;
    margin-top: 0.55rem;
    border-top: 1px solid var(--aw-border);
    font-family: 'JetBrains Mono', monospace;
}

/* Subtle Alert & Governance Callout */
.aw-notice {
    background: var(--aw-surface);
    border: 1px solid var(--aw-border);
    border-left: 3px solid var(--aw-cyan);
    border-radius: 10px;
    padding: 0.85rem 1.05rem;
    margin: 0.6rem 0;
    font-size: 0.85rem;
    color: var(--aw-text-secondary);
    line-height: 1.52;
}
.aw-notice strong {
    color: var(--aw-text);
    font-weight: 600;
}
.aw-notice.ok { border-left-color: var(--aw-green); }
.aw-notice.warn { border-left-color: var(--aw-amber); }
.aw-notice.error {
    border-left-color: var(--aw-red);
    background: rgba(248, 113, 113, 0.06);
}

/* LangGraph Pipeline Node Strip */
.aw-pipeline {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.75rem;
    margin: 0.5rem 0 1.15rem 0;
}
.aw-node {
    background: var(--aw-surface);
    border: 1px solid var(--aw-border);
    border-radius: 10px;
    padding: 0.8rem 0.95rem;
}
.aw-node-step {
    font-size: 0.67rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--aw-muted);
    margin-bottom: 0.25rem;
}
.aw-node-name {
    font-size: 0.9rem;
    font-weight: 600;
    color: var(--aw-text);
    margin-bottom: 0.45rem;
}

/* Tabs refinement */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.35rem;
    border-bottom: 1px solid var(--aw-border);
    padding-bottom: 0;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: var(--aw-muted) !important;
    border: none !important;
    border-bottom: 2px solid transparent !important;
    border-radius: 0 !important;
    padding: 0.55rem 0.95rem !important;
    font-size: 0.86rem !important;
    font-weight: 500 !important;
}
.stTabs [data-baseweb="tab"]:hover {
    color: var(--aw-text) !important;
}
.stTabs [aria-selected="true"] {
    color: var(--aw-cyan) !important;
    border-bottom: 2px solid var(--aw-cyan) !important;
    font-weight: 600 !important;
}

/* Native Streamlit metrics & containers polish */
[data-testid="stMetric"] {
    background: var(--aw-surface);
    border: 1px solid var(--aw-border);
    border-radius: 10px;
    padding: 0.85rem 1rem;
}
[data-testid="stMetricLabel"] {
    color: var(--aw-muted) !important;
    font-size: 0.78rem !important;
}
[data-testid="stMetricValue"] {
    color: var(--aw-text) !important;
    font-size: 1.38rem !important;
    font-weight: 700 !important;
}

div[data-testid="stExpander"] {
    background: var(--aw-surface) !important;
    border: 1px solid var(--aw-border) !important;
    border-radius: 10px !important;
}

/* Responsive Breakpoints */
@media (max-width: 1080px) {
    .aw-strip {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
    .aw-strip-cell {
        border-bottom: 1px solid var(--aw-border);
    }
    .aw-pipeline {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}
@media (max-width: 768px) {
    .block-container {
        padding-left: 1rem !important;
        padding-right: 1rem !important;
    }
    .aw-headline-grid,
    .aw-strip,
    .aw-pipeline {
        grid-template-columns: 1fr;
    }
}
</style>
"""


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val))


def brand_logo_html() -> str:
    """Crisp SVG/CSS AgentWeather identity mark for the sidebar shell."""
    svg_mark = (
        '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" '
        'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
        '<circle cx="12" cy="12" r="9" stroke="#38BDF8" stroke-width="1.6" stroke-opacity="0.45"/>'
        '<path d="M5.5 14.5C7.2 11.2 10.1 9.5 13.4 9.5C15.8 9.5 17.7 10.6 18.8 12.2" '
        'stroke="#22D3EE" stroke-width="1.9" stroke-linecap="round"/>'
        '<path d="M7.5 17.2C9.5 15.1 12.5 14.2 16.5 15.1" '
        'stroke="#14B8A6" stroke-width="1.8" stroke-linecap="round"/>'
        '<circle cx="16.5" cy="7.5" r="2.1" fill="#38BDF8"/>'
        "</svg>"
    )
    return (
        '<div class="aw-brand">'
        f'<div class="aw-brand-mark">{svg_mark}</div>'
        '<div>'
        '<div class="aw-brand-name">AgentWeather</div>'
        '<div class="aw-brand-sub">Karachi Intelligence · Phase 6</div>'
        "</div>"
        "</div>"
    )


def pill_html(text: str, tone: str = "neutral") -> str:
    safe_tone = tone if tone in {"ok", "info", "warn", "error", "neutral"} else "neutral"
    return f'<span class="aw-pill {safe_tone}">{_esc(text)}</span>'


def page_header_html(
    eyebrow: str,
    title: str,
    description: str,
    pills: list[tuple[str, str]] | None = None,
) -> str:
    pills_markup = ""
    if pills:
        pills_markup = '<div class="aw-pill-row">' + "".join(
            pill_html(lbl, tone) for lbl, tone in pills
        ) + "</div>"
    return (
        '<div class="aw-page-header">'
        f'<div class="aw-page-eyebrow">{_esc(eyebrow)}</div>'
        f'<div class="aw-page-title">{_esc(title)}</div>'
        f'<div class="aw-page-desc">{_esc(description)}</div>'
        f"{pills_markup}"
        "</div>"
    )


def section_head_html(title: str, subtitle: str = "") -> str:
    sub_span = f'<span class="aw-section-sub">{_esc(subtitle)}</span>' if subtitle else ""
    return (
        '<div class="aw-section-head">'
        f'<span class="aw-section-title">{_esc(title)}</span>'
        f"{sub_span}"
        "</div>"
    )


def headline_tiles_html(tiles: list[dict[str, Any]]) -> str:
    """Render the 3 primary weather intelligence headline KPIs."""
    cards = []
    for t in tiles:
        badge = pill_html(t["badge_text"], t.get("badge_tone", "neutral")) if t.get("badge_text") else ""
        unit = (
            f'<span class="aw-headline-unit">{_esc(t["unit"])}</span>'
            if t.get("unit") and t.get("value") != "Unavailable"
            else ""
        )
        cards.append(
            '<div class="aw-headline-tile">'
            f'<div class="aw-headline-kicker"><span>{_esc(t["label"])}</span>{badge}</div>'
            f'<div class="aw-headline-num">{_esc(t["value"])}{unit}</div>'
            f'<div class="aw-headline-foot">{_esc(t.get("subtitle", ""))}</div>'
            f'<span class="aw-mono-tag">{_esc(t.get("model", ""))}</span>'
            "</div>"
        )
    return '<div class="aw-headline-grid">' + "".join(cards) + "</div>"


def metric_strip_html(items: list[dict[str, Any]]) -> str:
    """Render a unified hairline strip for secondary metrics (avoids boxed card clutter)."""
    cells = []
    for item in items:
        unit = (
            f'<span class="aw-strip-unit">{_esc(item["unit"])}</span>'
            if item.get("unit") and item.get("value") != "Unavailable"
            else ""
        )
        cells.append(
            '<div class="aw-strip-cell">'
            f'<div class="aw-strip-label">{_esc(item["label"])}</div>'
            f'<div class="aw-strip-value">{_esc(item["value"])}{unit}</div>'
            f'<div class="aw-strip-sub">{_esc(item.get("subtitle", ""))}</div>'
            f'<span class="aw-mono-tag">{_esc(item.get("model", ""))}</span>'
            "</div>"
        )
    return '<div class="aw-strip">' + "".join(cells) + "</div>"


def briefing_card_html(
    kicker: str,
    headline: str,
    paragraphs: list[str],
    footer: str,
) -> str:
    body_html = "".join(f'<p class="aw-briefing-body">{_esc(p)}</p>' for p in paragraphs if p.strip())
    return (
        '<div class="aw-briefing">'
        f'<div class="aw-briefing-kicker">{_esc(kicker)}</div>'
        f'<div class="aw-briefing-headline">{_esc(headline)}</div>'
        f"{body_html}"
        f'<div class="aw-briefing-foot">{_esc(footer)}</div>'
        "</div>"
    )


def notice_html(title: str, body: str, tone: str = "info") -> str:
    cls = f"aw-notice {tone}".strip()
    return f'<div class="{cls}"><strong>{_esc(title)}</strong><br/>{_esc(body)}</div>'


def pipeline_nodes_html(nodes: list[tuple[str, str, str, str]]) -> str:
    """Render a horizontal 4-stage LangGraph pipeline status strip."""
    items = []
    for step_lbl, name, status, tone in nodes:
        items.append(
            '<div class="aw-node">'
            f'<div class="aw-node-step">{_esc(step_lbl)}</div>'
            f'<div class="aw-node-name">{_esc(name)}</div>'
            f"{pill_html(status, tone)}"
            "</div>"
        )
    return '<div class="aw-pipeline">' + "".join(items) + "</div>"
