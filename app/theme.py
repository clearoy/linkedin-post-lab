"""Look of the dashboard: dark cards, Inter, big numbers with muted captions, pill tabs, bar lists.

`inject()` adds the page CSS once per run. The other functions return small HTML pieces for st.markdown
(every text that comes from data goes through `esc`).
"""

import html

import streamlit as st

BG, CARD, BORDER, RAISED = "#1c1d1f", "#232427", "#2e3033", "#313236"
TEXT, SECONDARY, MUTED = "#f2f3f4", "#a5a8ad", "#6c6f75"
BLUE, GREEN, RED = "#3d9aff", "#3cbb72", "#b4524f"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, .stApp, .stMarkdown, button, input, textarea, h1, h2, h3, h4, h5, h6, [data-testid="stWidgetLabel"],
[data-testid="stMarkdownContainer"] * {{
  font-family: Inter, ui-sans-serif, system-ui, -apple-system, sans-serif !important;
}}
.stApp {{ background: {BG}; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ max-width: 980px; padding-top: 2.2rem; padding-bottom: 4rem; }}
h1, h2, h3, h4 {{ letter-spacing: -0.01em; }}

/* tabs as a segmented pill control */
[data-testid="stTabs"] [role="tablist"] {{
  background: {CARD}; border: 1px solid {BORDER} !important; border-radius: 999px; padding: 4px; gap: 2px;
  width: fit-content; box-shadow: none !important;
}}
[data-testid="stTabs"] [role="tablist"]::before, [data-testid="stTabs"] [role="tablist"]::after {{ display: none !important; }}
[data-testid="stTab"] {{
  border: none !important; box-shadow: none !important; border-radius: 999px; padding: 6px 18px !important;
  height: auto !important; color: {MUTED} !important; background: transparent; margin: 0 !important;
}}
[data-testid="stTab"] p {{ font-size: 13.5px; font-weight: 500; color: inherit !important; }}
[data-testid="stTab"][aria-selected="true"] {{ background: {RAISED}; color: {TEXT} !important; }}
[data-testid="stTab"] .react-aria-SelectionIndicator {{ display: none !important; }}
[data-testid="stTabPanel"] {{ padding-top: 1.2rem; }}

/* segmented controls (label pickers) as small pills */
[role="radiogroup"] button {{ border-radius: 999px !important; border: 1px solid {BORDER} !important;
  background: transparent !important; color: {SECONDARY} !important; font-weight: 500; margin: 0 6px 6px 0 !important; }}
[role="radiogroup"] button[aria-checked="true"], [role="radiogroup"] button[kind*="Active"] {{
  background: {RAISED} !important; color: {TEXT} !important; border-color: {RAISED} !important; }}

/* bordered containers with a card_ key are the cards */
[class*="st-key-card_"] {{ background: {CARD}; border: 1px solid {BORDER} !important; border-radius: 14px !important;
  padding: 1.1rem 1.25rem !important; }}

/* buttons, inputs, expanders */
.stButton button {{ border-radius: 999px; font-weight: 500; padding: 0.35rem 1.1rem; }}
.stButton button[kind="primary"] {{ background: {BLUE}; border: none; color: white; }}
.stButton button[kind="primary"]:disabled {{ background: {RAISED}; color: {MUTED}; }}
textarea {{ background: {CARD} !important; border-radius: 12px !important; font-size: 14px !important; line-height: 1.5 !important; }}
details {{ background: {CARD}; border: 1px solid {BORDER} !important; border-radius: 14px !important; }}
[data-testid="stCaptionContainer"] p {{ color: {MUTED}; font-family: Inter, ui-sans-serif, system-ui, sans-serif !important; }}

/* pieces built by this module */
.tl-head {{ display: flex; align-items: center; justify-content: space-between; margin: 0 0 1.1rem; }}
.tl-head h1 {{ font-size: 28px; font-weight: 600; margin: 0; padding: 0; }}
.tl-kicker {{ color: {SECONDARY}; font-size: 13px; font-weight: 500; margin-bottom: 4px; }}
.tl-hero {{ display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; margin: 2px 0 6px; }}
.tl-hero .n {{ font-size: 40px; font-weight: 600; line-height: 1.1; color: {TEXT}; }}
.tl-hero .c {{ font-size: 14px; font-weight: 500; color: {SECONDARY}; }}
.tl-chip {{ display: inline-block; background: #2b2c2f; color: {SECONDARY}; font-size: 12px; font-weight: 500;
  border-radius: 999px; padding: 3px 10px; margin: 0 6px 6px 0; }}
.tl-badge {{ display: inline-block; background: #1f2022; border: 1px solid {BORDER}; color: {SECONDARY}; font-size: 11.5px;
  font-weight: 500; border-radius: 6px; padding: 1px 7px; margin-left: 8px; }}
.tl-sec {{ display: flex; align-items: center; justify-content: space-between; margin: 6px 0 8px; }}
.tl-sec .t {{ font-size: 14px; font-weight: 500; color: {TEXT}; }}
.tl-sec .r {{ font-size: 12px; color: {MUTED}; }}
.tl-dots-row {{ display: flex; justify-content: space-between; font-size: 13.5px; color: {SECONDARY}; margin: 10px 0 5px; }}
.tl-dots-row b {{ color: {TEXT}; font-weight: 500; }}
.tl-dots {{ display: grid; grid-template-columns: repeat(50, 1fr); gap: 3px; }}
.tl-dots i {{ display: block; height: 7px; border-radius: 2px; background: {RAISED}; }}
.tl-dots i.on {{ background: {GREEN}; }}
.tl-rows {{ display: flex; flex-direction: column; gap: 2px; }}
.tl-row {{ display: grid; grid-template-columns: 18px minmax(0, 1fr) 110px; align-items: center; gap: 12px; padding: 7px 0; }}
.tl-row.wide {{ grid-template-columns: 18px minmax(0, 1fr) auto 110px; }}
.tl-row.nobar {{ grid-template-columns: 18px minmax(0, 1fr) auto; }}
@media (max-width: 640px) {{
  .tl-row {{ grid-template-columns: 16px minmax(0, 1fr) 64px; gap: 10px; }}
  .tl-row.wide {{ grid-template-columns: 16px minmax(0, 1fr) auto 64px; }}
  .tl-row.nobar {{ grid-template-columns: 16px minmax(0, 1fr) auto; }}
  .tl-hero .n {{ font-size: 34px; }}
}}
.tl-row .o {{ width: 16px; height: 16px; border: 1.5px solid #4a4c51; border-radius: 50%; }}
.tl-row .q {{ font-size: 14px; font-weight: 500; color: {TEXT}; line-height: 1.35; }}
.tl-row .q small {{ display: block; color: {MUTED}; font-size: 12px; font-weight: 400; margin-top: 2px; }}
.tl-row .v {{ font-size: 13px; color: {SECONDARY}; text-align: right; font-variant-numeric: tabular-nums; }}
.tl-bar {{ height: 6px; border-radius: 999px; background: {RAISED}; overflow: hidden; }}
.tl-bar span {{ display: block; height: 100%; border-radius: 999px; }}
.tl-stats {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 10px; margin-bottom: 1rem; }}
.tl-stat {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 14px; padding: 14px 16px; }}
.tl-stat .n {{ font-size: 24px; font-weight: 600; color: {TEXT}; }}
.tl-stat .c {{ font-size: 12.5px; color: {SECONDARY}; margin-top: 2px; }}
.tl-divider {{ border-top: 1px solid {BORDER}; margin: 14px -1rem; }}
.tl-chip.up {{ background: rgba(60, 187, 114, 0.14); color: {GREEN}; }}
.tl-chip.down {{ background: rgba(180, 82, 79, 0.18); color: #d98b88; }}
.tl-table {{ width: 100%; border-collapse: collapse; font-size: 13px; font-variant-numeric: tabular-nums; }}
.tl-table th {{ color: {MUTED}; font-weight: 500; text-align: right; padding: 6px 8px; border-bottom: 1px solid {BORDER}; }}
.tl-table td {{ color: {SECONDARY}; text-align: right; padding: 8px; border-bottom: 1px solid {BORDER}; }}
.tl-table th:first-child, .tl-table td:first-child {{ text-align: left; color: {TEXT}; }}
.tl-table td.best {{ color: {TEXT}; font-weight: 600; }}
.tl-scroll {{ overflow-x: auto; }}
.tl-note {{ color: {MUTED}; font-size: 12.5px; line-height: 1.5; }}
</style>
"""


def esc(s: object) -> str:
    return html.escape(str(s))


def inject() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def show(*parts: str) -> None:
    st.markdown("".join(parts), unsafe_allow_html=True)


def header(title: str, right: str = "") -> str:
    return f'<div class="tl-head"><h1>{esc(title)}</h1><div>{right}</div></div>'


def hero(number: str, caption: str, kicker: str = "") -> str:
    k = f'<div class="tl-kicker">{esc(kicker)}</div>' if kicker else ""
    return f'{k}<div class="tl-hero"><span class="n">{esc(number)}</span><span class="c">{esc(caption)}</span></div>'


def chips(*items: str) -> str:
    return "".join(f'<span class="tl-chip">{esc(i)}</span>' for i in items if i)


def section(title: str, count: int | None = None, right: str = "") -> str:
    b = f'<span class="tl-badge">{count}</span>' if count is not None else ""
    return f'<div class="tl-sec"><span class="t">{esc(title)}{b}</span><span class="r">{esc(right)}</span></div>'


def dots(label: str, share: float, value: str, n: int = 100) -> str:
    """A labelled bar of n small squares, the first round(share * n) lit."""
    on = max(0, min(n, round(share * n)))
    cells = "".join('<i class="on"></i>' if i < on else "<i></i>" for i in range(n))
    return f'<div class="tl-dots-row"><span>{esc(label)}</span><b>{esc(value)}</b></div><div class="tl-dots">{cells}</div>'


def bar(fill: float, color: str) -> str:
    return f'<div class="tl-bar"><span style="width:{max(0.0, min(1.0, fill)) * 100:.1f}%;background:{color}"></span></div>'


def rows(items: list[dict]) -> str:
    """Checklist rows: {"q": text, "sub": smaller text, "v": value text, "fill": 0..1, "color": bar colour,
    "title": tooltip}."""
    out = []
    for it in items:
        sub = f'<small>{esc(it["sub"])}</small>' if it.get("sub") else ""
        v = f'<span class="v">{esc(it["v"])}</span>' if it.get("v") is not None else ""
        nobar = it.get("fill") is None
        cls = "tl-row nobar" if nobar else "tl-row wide" if v else "tl-row"
        tip = f' title="{esc(it["title"])}"' if it.get("title") else ""
        out.append(f'<div class="{cls}"{tip}><span class="o"></span><span class="q">{esc(it["q"])}{sub}</span>{v}'
                   f'{"" if nobar else bar(it["fill"], it["color"])}</div>')
    return f'<div class="tl-rows">{"".join(out)}</div>'


def stats(items: list[tuple[str, str]]) -> str:
    return '<div class="tl-stats">' + "".join(
        f'<div class="tl-stat"><div class="n">{esc(n)}</div><div class="c">{esc(c)}</div></div>' for n, c in items) + "</div>"


def colored_chips(items: list[tuple[str, str]]) -> str:
    """Chips with a tone: [(text, "up" | "down" | "")]."""
    return "".join(f'<span class="tl-chip {tone}">{esc(t)}</span>' for t, tone in items)


def table(headers: list[str], rows: list[list[str]], best_col: int | None = None) -> str:
    """A small HTML table; the first column is the row name, best_col is shown in bold."""
    head = "".join(f"<th>{esc(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f'<td class="{"best" if j == best_col else ""}">{esc(c)}</td>' for j, c in enumerate(r))
                   + "</tr>" for r in rows)
    return f'<div class="tl-scroll"><table class="tl-table"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def note(text: str) -> str:
    return f'<div class="tl-note">{esc(text)}</div>'


def divider() -> str:
    return '<div class="tl-divider"></div>'
