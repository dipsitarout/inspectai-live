"""Visual design system for the InspectAI dashboard.

Light, information-dense industrial theme: neutral grey background, white
surfaces, charcoal / navy text, one restrained blue accent and semantic status
colours (green / amber / red). Every helper returns an HTML string that is
rendered with ``st.markdown(..., unsafe_allow_html=True)``; all values shown
come from inspection results - nothing here computes or invents data.
"""

from __future__ import annotations

import html
from typing import Iterable, Sequence

PALETTE = {
    "bg": "#f3f4f6",
    "surface": "#ffffff",
    "surface_alt": "#f7f8fa",
    "border": "#d5dae1",
    "border_soft": "#e5e8ec",
    "text": "#1f2933",
    "navy": "#14273e",
    "muted": "#5f6b7a",
    "faint": "#8a94a3",
    "accent": "#1f5fa8",
    "accent_soft": "#e8f0fa",
    "present": "#1e7d46",
    "absent": "#c0392b",
    "uncertain": "#b26a00",
    "warning": "#b26a00",
    "cad": "#1f5fa8",
    "na": "#8a94a3",
}

# Tinted backgrounds for chips / row accents (same hue, low saturation).
TINT = {
    "present": "#e6f4ec",
    "absent": "#fbe9e7",
    "uncertain": "#fdf2e0",
    "na": "#eef0f3",
    "accent": "#e8f0fa",
}

STATUS_COLORS = {
    "PRESENT": PALETTE["present"],
    "ABSENT": PALETTE["absent"],
    "UNCERTAIN": PALETTE["uncertain"],
    "NOT_INSPECTABLE": PALETTE["na"],
}

FONT = "Inter, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif"
MONO = "Consolas, 'Cascadia Mono', 'Courier New', monospace"

CSS = f"""
<style>
:root {{ --ia-accent: {PALETTE['accent']}; --ia-border: {PALETTE['border']}; }}
html, body, .stApp {{ font-family: {FONT}; }}
.stApp {{ background: {PALETTE['bg']}; }}
/* Streamlit's own top bar: keep it (it hosts the sidebar toggle) but make it unobtrusive */
header[data-testid="stHeader"] {{ background: {PALETTE['bg']}; height: 2.6rem; }}
.block-container {{ padding: 2.9rem 1.6rem 1.2rem 1.6rem; max-width: 1640px; }}
section[data-testid="stSidebar"] {{ border-right: 1px solid {PALETTE['border']}; }}
section[data-testid="stSidebar"] .block-container, [data-testid="stSidebarUserContent"] {{ padding-top: .4rem; }}
[data-testid="stSidebarNav"] {{ padding-top: .2rem; }}
[data-testid="stSidebarNavLink"] {{ border-radius: 3px; margin: 0 .25rem; }}
[data-testid="stSidebarNavLink"][aria-current="page"] {{ background: {PALETTE['accent_soft']};
  box-shadow: inset 3px 0 0 {PALETTE['accent']}; }}
[data-testid="stSidebarNavLink"][aria-current="page"] span {{ color: {PALETTE['accent']}; font-weight: 600; }}
[data-testid="stSidebarNavSeparator"] {{ margin: .3rem 0; }}
h1, h2, h3, h4 {{ color: {PALETTE['navy']}; letter-spacing: 0; }}
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li {{ font-size: .84rem; line-height: 1.55; }}
code {{ font-family: {MONO}; }}
div[data-testid="stCaptionContainer"] p {{ color: {PALETTE['muted']}; font-size: .76rem; }}
/* bordered containers = white panels */
div[data-testid="stVerticalBlockBorderWrapper"], [class*="st-key-panel"] {{
  background: {PALETTE['surface']}; border-color: {PALETTE['border']} !important; border-radius: 4px;
  box-shadow: 0 1px 2px rgba(20,39,62,.04); }}
[class*="st-key-panel"] {{ padding: .75rem .9rem .8rem .9rem; border: 1px solid {PALETTE['border']}; }}
div[data-testid="stExpander"] details {{ background: {PALETTE['surface']}; border-radius: 4px; }}
div[data-testid="stExpander"] summary p {{ font-size: .82rem; font-weight: 600; color: {PALETTE['navy']}; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 0; border-bottom: 1px solid {PALETTE['border']}; }}
.stTabs [data-baseweb="tab"] {{ padding: 6px 14px; font-size: .82rem; }}
.stTabs [data-baseweb="tab"] p {{ font-size: .82rem; }}
div[data-testid="stMetric"] {{ background: {PALETTE['surface']}; border: 1px solid {PALETTE['border']};
  border-radius: 4px; padding: 8px 12px; }}
.stDownloadButton button, .stButton button {{ font-size: .8rem; padding: .3rem .7rem; min-height: 2rem; }}
div[data-testid="stImageCaption"] {{ font-size: .72rem; color: {PALETTE['muted']}; }}

/* ---------- application top bar ---------- */
.ia-topbar {{ display: flex; align-items: stretch; background: {PALETTE['surface']};
  border: 1px solid {PALETTE['border']}; border-radius: 4px; margin-bottom: .7rem;
  box-shadow: 0 1px 2px rgba(20,39,62,.05); }}
.ia-brand {{ display: flex; align-items: center; gap: 10px; padding: 8px 16px; border-right: 1px solid {PALETTE['border_soft']};
  min-width: 270px; }}
.ia-mark {{ width: 30px; height: 30px; border-radius: 3px; background: {PALETTE['navy']}; color: #fff;
  display: flex; align-items: center; justify-content: center; font-weight: 700; font-size: 12px; letter-spacing: .5px; }}
.ia-brand-name {{ font-weight: 700; color: {PALETTE['navy']}; font-size: .98rem; line-height: 1.1; }}
.ia-brand-desc {{ color: {PALETTE['muted']}; font-size: .68rem; line-height: 1.25; max-width: 230px; }}
.ia-meta {{ display: flex; flex-wrap: wrap; flex: 1; }}
.ia-meta-item {{ padding: 7px 14px; border-right: 1px solid {PALETTE['border_soft']}; display: flex;
  flex-direction: column; justify-content: center; min-width: 0; }}
.ia-meta-item:last-child {{ border-right: none; }}
.ia-meta-label {{ font-size: .62rem; text-transform: uppercase; letter-spacing: .06em; color: {PALETTE['faint']};
  font-weight: 600; white-space: nowrap; }}
.ia-meta-value {{ font-size: .8rem; color: {PALETTE['text']}; font-weight: 500; white-space: nowrap;
  overflow: hidden; text-overflow: ellipsis; max-width: 260px; }}
.ia-mono {{ font-family: {MONO}; font-size: .76rem; }}
.ia-meta-status {{ margin-left: auto; }}

/* ---------- page header ---------- */
.ia-page {{ display: flex; align-items: flex-end; justify-content: space-between; gap: 12px;
  border-bottom: 1px solid {PALETTE['border']}; padding-bottom: 6px; margin: .1rem 0 .7rem 0; }}
.ia-crumbs {{ font-size: .7rem; color: {PALETTE['faint']}; margin-bottom: 2px; }}
.ia-crumbs b {{ color: {PALETTE['muted']}; font-weight: 600; }}
.ia-page-title {{ font-size: 1.15rem; font-weight: 650; color: {PALETTE['navy']}; line-height: 1.2; }}
.ia-page-sub {{ font-size: .78rem; color: {PALETTE['muted']}; margin-top: 2px; }}
.ia-page-aside {{ font-size: .74rem; color: {PALETTE['muted']}; text-align: right; white-space: nowrap; }}

/* ---------- KPI strip ---------- */
.ia-strip {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(118px, 1fr));
  background: {PALETTE['surface']}; border: 1px solid {PALETTE['border']}; border-radius: 4px;
  margin-bottom: .7rem; box-shadow: 0 1px 2px rgba(20,39,62,.04); }}
.ia-kpi {{ padding: 8px 12px 7px 12px; border-right: 1px solid {PALETTE['border_soft']}; position: relative; min-width: 0; }}
.ia-kpi:last-child {{ border-right: none; }}
.ia-kpi-l {{ font-size: .64rem; text-transform: uppercase; letter-spacing: .06em; color: {PALETTE['faint']};
  font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.ia-kpi-v {{ font-size: 1.28rem; font-weight: 650; color: {PALETTE['text']}; line-height: 1.25;
  font-variant-numeric: tabular-nums; white-space: nowrap; }}
.ia-kpi-v small {{ font-size: .72rem; font-weight: 500; color: {PALETTE['muted']}; margin-left: 3px; }}
.ia-kpi-s {{ font-size: .68rem; color: {PALETTE['muted']}; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.ia-kpi-bar {{ position: absolute; left: 0; top: 8px; bottom: 8px; width: 3px; border-radius: 0 2px 2px 0; }}

/* ---------- assembly quality index ---------- */
.ia-aqi {{ padding: 4px 2px; }}
.ia-aqi-val {{ font-size: 2.1rem; font-weight: 700; color: {PALETTE['navy']}; line-height: 1.1;
  font-variant-numeric: tabular-nums; }}
.ia-aqi-val span {{ font-size: .8rem; font-weight: 500; color: {PALETTE['muted']}; margin-left: 3px; }}
.ia-aqi-gate {{ font-size: .74rem; color: {PALETTE['muted']}; margin-top: 4px; }}

/* ---------- section titles ---------- */
.ia-sec {{ display: flex; align-items: baseline; justify-content: space-between; margin: .15rem 0 .45rem 0; }}
.ia-sec-t {{ font-size: .74rem; font-weight: 700; text-transform: uppercase; letter-spacing: .07em; color: {PALETTE['navy']}; }}
.ia-sec-m {{ font-size: .72rem; color: {PALETTE['muted']}; }}

/* ---------- chips ---------- */
.ia-chip {{ display: inline-block; padding: 1px 7px; border-radius: 2px; font-size: .68rem; font-weight: 650;
  letter-spacing: .03em; border: 1px solid; line-height: 1.5; white-space: nowrap; }}

/* ---------- compact tables ---------- */
.ia-table {{ width: 100%; border-collapse: collapse; font-size: .78rem; background: {PALETTE['surface']}; }}
.ia-table th {{ text-align: left; font-weight: 600; color: {PALETTE['muted']}; background: {PALETTE['surface_alt']};
  border-bottom: 1px solid {PALETTE['border']}; padding: 5px 8px; font-size: .68rem; text-transform: uppercase;
  letter-spacing: .04em; white-space: nowrap; }}
.ia-table td {{ border-bottom: 1px solid {PALETTE['border_soft']}; padding: 5px 8px; color: {PALETTE['text']};
  vertical-align: top; }}
.ia-table tr:last-child td {{ border-bottom: none; }}
.ia-table td.num, .ia-table th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
.ia-table-wrap {{ border: 1px solid {PALETTE['border']}; border-radius: 4px; overflow: auto; }}
.ia-kv {{ width: 100%; border-collapse: collapse; font-size: .78rem; }}
.ia-kv td {{ padding: 4px 0; border-bottom: 1px solid {PALETTE['border_soft']}; vertical-align: top; }}
.ia-kv td:first-child {{ color: {PALETTE['muted']}; width: 44%; padding-right: 8px; }}
.ia-kv td:last-child {{ color: {PALETTE['text']}; font-weight: 500; font-variant-numeric: tabular-nums; }}
.ia-kv tr:last-child td {{ border-bottom: none; }}

/* ---------- notices ---------- */
.ia-note {{ background: {PALETTE['surface']}; border: 1px solid {PALETTE['border']}; border-left: 3px solid {PALETTE['accent']};
  border-radius: 3px; padding: 7px 11px; font-size: .78rem; color: {PALETTE['text']}; margin-bottom: .6rem; }}
.ia-note.warn {{ border-left-color: {PALETTE['uncertain']}; background: #fffaf2; }}
.ia-note.bad {{ border-left-color: {PALETTE['absent']}; background: #fff6f5; }}
.ia-note.ok {{ border-left-color: {PALETTE['present']}; }}
.ia-empty {{ font-size: .78rem; color: {PALETTE['muted']}; padding: 10px; border: 1px dashed {PALETTE['border']};
  border-radius: 4px; background: {PALETTE['surface_alt']}; }}
.ia-legend {{ display: flex; flex-wrap: wrap; gap: 14px; font-size: .72rem; color: {PALETTE['muted']}; align-items: center; }}
.ia-legend i {{ display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 5px; vertical-align: -1px; }}

/* ---------- sidebar footer / page footer ---------- */
.ia-side-sec {{ font-size: .64rem; font-weight: 700; text-transform: uppercase; letter-spacing: .08em;
  color: {PALETTE['faint']}; margin: .5rem 0 .1rem 0; }}
.ia-side-foot {{ border-top: 1px solid {PALETTE['border_soft']}; margin-top: .8rem; padding-top: .5rem;
  font-size: .7rem; color: {PALETTE['muted']}; line-height: 1.6; }}
.ia-dot {{ display: inline-block; width: 7px; height: 7px; border-radius: 50%; margin-right: 6px; vertical-align: 1px; }}
.ia-footer {{ margin-top: 1rem; border-top: 1px solid {PALETTE['border']}; padding-top: 6px; display: flex;
  flex-wrap: wrap; gap: 4px 18px; font-size: .7rem; color: {PALETTE['faint']}; }}
.ia-footer b {{ color: {PALETTE['muted']}; font-weight: 600; }}

@media (max-width: 1100px) {{
  .ia-brand {{ min-width: 0; border-right: none; border-bottom: 1px solid {PALETTE['border_soft']}; width: 100%; }}
  .ia-topbar {{ flex-direction: column; }}
  .ia-meta-item {{ padding: 5px 10px; }}
  .block-container {{ padding-left: .8rem; padding-right: .8rem; }}
}}
</style>
"""


def esc(x) -> str:
    return html.escape("" if x is None else str(x))


def status_key(status: str) -> str:
    s = (status or "").upper()
    if s.startswith("PASS WITH") or s.startswith("ACCEPT WITH") or s.startswith("REVIEW") \
            or s.startswith("INCONCLUSIVE") or "WARNING" in s \
            or s in ("UNCERTAIN", "DEGRADED", "MAJOR", "MINOR", "PENDING"):
        return "uncertain"
    if s.startswith("PASS") or s.startswith("ACCEPT") or s in ("PRESENT", "RELIABLE", "WITHIN_TOLERANCE", "PASSED",
                                                               "IMPLEMENTED", "APPROVED", "CONFORMS"):
        return "present"
    if s.startswith("FAIL") or s.startswith("REJECT") or s in ("ABSENT", "FAILED", "ERROR", "CRITICAL", "REJECTED",
                                                                "DOES_NOT_CONFORM"):
        return "absent"
    return "na"


def overall_color(status: str) -> str:
    return PALETTE[status_key(status)]


def chip(text: str, key: str | None = None) -> str:
    k = key or status_key(text)
    c = PALETTE[k]
    return (f'<span class="ia-chip" style="color:{c};background:{TINT[k]};border-color:{c}55">'
            f'{esc(text)}</span>')


# Kept for backwards compatibility with earlier callers.
def badge(text: str, color: str | None = None) -> str:
    return chip(text)


def topbar(items: Sequence[tuple[str, str, bool]], status: str) -> str:
    """items: (label, value, monospace)."""
    cells = "".join(
        f'<div class="ia-meta-item"><div class="ia-meta-label">{esc(l)}</div>'
        f'<div class="ia-meta-value{" ia-mono" if mono else ""}" title="{esc(v)}">{esc(v)}</div></div>'
        for l, v, mono in items)
    return (
        '<div class="ia-topbar">'
        '<div class="ia-brand"><div class="ia-mark">IA</div><div>'
        '<div class="ia-brand-name">InspectAI</div>'
        '<div class="ia-brand-desc">Industrial CAD-to-Real Assembly Inspection and Quality Verification</div>'
        '</div></div>'
        f'<div class="ia-meta">{cells}'
        f'<div class="ia-meta-item ia-meta-status"><div class="ia-meta-label">Inspection result</div>'
        f'<div>{chip(status)}</div></div></div></div>')


def page_header(title: str, subtitle: str = "", crumbs: Iterable[str] = (), aside: str = "") -> str:
    cr = " &rsaquo; ".join(f"<b>{esc(c)}</b>" if i == 0 else esc(c) for i, c in enumerate(crumbs))
    return (f'<div class="ia-page"><div>'
            f'{f"<div class=ia-crumbs>{cr}</div>" if cr else ""}'
            f'<div class="ia-page-title">{esc(title)}</div>'
            f'{f"<div class=ia-page-sub>{subtitle}</div>" if subtitle else ""}</div>'
            f'{f"<div class=ia-page-aside>{aside}</div>" if aside else ""}</div>')


def kpi_strip(items: Sequence[dict]) -> str:
    """items: {label, value, sub?, unit?, key? (status colour key for the left bar / value)}."""
    out = []
    for it in items:
        k = it.get("key")
        bar = f'<div class="ia-kpi-bar" style="background:{PALETTE[k]}"></div>' if k else ""
        vc = f' style="color:{PALETTE[k]}"' if k and it.get("color_value", True) else ""
        unit = f"<small>{esc(it['unit'])}</small>" if it.get("unit") else ""
        out.append(f'<div class="ia-kpi" title="{esc(it.get("help", ""))}">{bar}'
                   f'<div class="ia-kpi-l">{esc(it["label"])}</div>'
                   f'<div class="ia-kpi-v"{vc}>{esc(it["value"])}{unit}</div>'
                   f'<div class="ia-kpi-s">{esc(it.get("sub", "")) or "&nbsp;"}</div></div>')
    return f'<div class="ia-strip">{"".join(out)}</div>'


def section(title: str, meta: str = "") -> str:
    return f'<div class="ia-sec"><div class="ia-sec-t">{esc(title)}</div><div class="ia-sec-m">{meta}</div></div>'


def note(text_html: str, kind: str = "") -> str:
    return f'<div class="ia-note {kind}">{text_html}</div>'


def empty(text: str) -> str:
    return f'<div class="ia-empty">{esc(text)}</div>'


def legend(entries: Sequence[tuple[str, str]]) -> str:
    return '<div class="ia-legend">' + "".join(
        f'<span><i style="background:{c}"></i>{esc(t)}</span>' for t, c in entries) + "</div>"


def kv_table(pairs: Sequence[tuple[str, str]], raw: bool = False) -> str:
    """Key/value property table. Values are escaped unless raw=True (for chips)."""
    rows = "".join(f"<tr><td>{esc(k)}</td><td>{v if raw else esc(v)}</td></tr>" for k, v in pairs)
    return f'<table class="ia-kv">{rows}</table>'


def html_table(rows: Sequence[dict], columns: Sequence[tuple[str, str]], status_cols: Iterable[str] = (),
               num_cols: Iterable[str] = (), max_height: int | None = None) -> str:
    """Compact table. columns: (key, header). Status columns render as chips."""
    status_cols, num_cols = set(status_cols), set(num_cols)
    head = "".join(f'<th class="{"num" if k in num_cols else ""}">{esc(h)}</th>' for k, h in columns)
    body = []
    for r in rows:
        tds = []
        for k, _ in columns:
            v = r.get(k)
            if k in status_cols and v not in (None, ""):
                tds.append(f"<td>{chip(str(v))}</td>")
            elif k in num_cols:
                tds.append(f'<td class="num">{"" if v is None else esc(v)}</td>')
            else:
                tds.append(f"<td>{esc(v)}</td>")
        body.append("<tr>" + "".join(tds) + "</tr>")
    style = f' style="max-height:{max_height}px"' if max_height else ""
    return (f'<div class="ia-table-wrap"{style}><table class="ia-table"><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def footer(items: Sequence[tuple[str, str]]) -> str:
    return '<div class="ia-footer">' + "".join(f"<span><b>{esc(k)}</b> {esc(v)}</span>" for k, v in items) + "</div>"


def side_footer(lines: Sequence[tuple[str, str, str | None]]) -> str:
    """lines: (label, value, status-key-or-None for a coloured dot)."""
    out = []
    for label, value, k in lines:
        dot = f'<span class="ia-dot" style="background:{PALETTE[k]}"></span>' if k else ""
        out.append(f"<div>{dot}<b>{esc(label)}</b> {esc(value)}</div>")
    return '<div class="ia-side-foot">' + "".join(out) + "</div>"
