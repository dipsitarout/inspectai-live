"""Capture and check every dashboard page in a real browser (developer tool).

Requires:  pip install playwright   (uses the locally installed Microsoft Edge;
no browser download needed). Start the dashboard first:
    streamlit run dashboard/app.py --server.port 8501
then:
    python tools/capture_screenshots.py --url http://localhost:8501

For each page it saves a full-page screenshot and records:
browser console errors, Streamlit exception blocks, error alerts, broken
images (naturalWidth == 0), and the number of images / charts / tables.
The check results are written to outputs/screenshots/page_checks.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

OUT = Path(__file__).resolve().parent.parent / "outputs" / "screenshots"
PAGES = ["Overview", "Visual Inspection", "Component Analysis", "Geometric Inspection", "Reports",
         "History & approvals", "About / Architecture"]
RUNS = [("TestCase1", "BG_00_TestImage.png", "tc1_testimage"), ("TestCase2", "BG_00.png", "tc2")]

PAGE_STATS_JS = """() => {
  const imgs = [...document.querySelectorAll('[data-testid="stMain"] img')];
  return {
    images: imgs.length,
    broken_images: imgs.filter(i => i.complete && i.naturalWidth === 0).length,
    charts: document.querySelectorAll('[data-testid="stPlotlyChart"], [data-testid="stGraphVizChart"]').length,
    tables: document.querySelectorAll('[data-testid="stDataFrame"], [data-testid="stTable"]').length,
    exceptions: [...document.querySelectorAll('[data-testid="stException"]')].map(e => e.innerText.slice(0, 400)),
    error_alerts: [...document.querySelectorAll('[data-testid="stAlertContentError"]')].map(e => e.innerText.slice(0, 300)),
    header_top_px: (() => { const h = document.querySelector('[data-testid="stMain"] .ia-topbar');
                           return h ? Math.round(h.getBoundingClientRect().top) : null; })(),
    toolbar_bottom_px: (() => { const t = document.querySelector('[data-testid="stHeader"]');
                               return t ? Math.round(t.getBoundingClientRect().bottom) : null; })(),
  };
}"""


HEIGHT_JS = ("() => Math.max(...[...document.querySelectorAll("
                      "'[data-testid=\"stMainBlockContainer\"], [data-testid=\"stMain\"], "
                      "[data-testid=\"stAppViewContainer\"], [data-testid=\"stSidebarContent\"]')]"
                      ".map(e => Math.max(e.scrollHeight, e.offsetHeight)), document.body.scrollHeight)")


def wait_ready(page: Page, timeout_ms: int = 300_000) -> None:
    """Wait until the Streamlit script run has finished.

    While a rerun is in progress Streamlit marks the previous elements
    data-stale="true", and the dashboard shows st.spinner while the engine runs.
    The page counts as ready when neither is present twice in a row."""
    idle = ("() => !document.querySelector('[data-stale=\"true\"]') && "
            "!document.querySelector('[data-testid=\"stSpinner\"]') && "
            "!!document.querySelector('[data-testid=\"stMain\"] .ia-topbar')")
    page.wait_for_timeout(800)  # let a rerun triggered by the last action start
    for _ in range(2):
        page.wait_for_function(idle, timeout=timeout_ms)
        page.wait_for_timeout(1500)  # charts and images finish rendering
    page.wait_for_function(idle, timeout=timeout_ms)


def dismiss_streamlit_nudge(page: Page) -> None:
    """Close Streamlit's own developer pop-up ("Help agents write better apps"),
    which is not part of the dashboard and would cover the KPI tiles."""
    nudge = page.locator("[data-testid='stSkillsNudge']")
    if nudge.count():
        btn = nudge.get_by_role("button", name="Don't show again")
        (btn if btn.count() else nudge.locator("button").last).first.click()
        page.wait_for_timeout(500)


def full_screenshot(page: Page, path: Path, width: int, height: int) -> dict:
    """Streamlit scrolls inside its own container, so Playwright's full_page
    option only captures the viewport. Grow the viewport to the content height."""
    h = page.evaluate(HEIGHT_JS)
    for _ in range(5):  # content can keep growing (lazy dataframes, charts) - repeat until stable
        page.set_viewport_size({"width": width, "height": max(height, int(h) + 40)})
        page.wait_for_timeout(2500)  # charts re-layout at the new size
        h2 = page.evaluate(HEIGHT_JS)
        if h2 <= h + 45:  # only the 40 px padding came back: stable
            break
        h = h2
    page.screenshot(path=str(path), full_page=True)
    stats = page.evaluate(PAGE_STATS_JS)  # everything rendered (dataframes render lazily)
    page.set_viewport_size({"width": width, "height": height})
    page.wait_for_timeout(1000)
    return stats


def choose(page: Page, label: str, option: str) -> None:
    box = page.locator("[data-testid='stSidebar'] input[aria-label='%s']" % label).first
    box.click()
    page.get_by_role("option", name=option, exact=True).first.click()
    wait_ready(page)


def go(page: Page, name: str) -> None:
    page.locator("[data-testid='stSidebarNavLink']").filter(has_text=name).first.click()
    wait_ready(page)


def batch_flow(page: Page, console: list[str]) -> list[dict]:
    """Batch page: inspect the TestCase1 dataset photos for real, then capture each result tab."""
    out = []
    choose(page, "Test case", "TestCase1")
    go(page, "Batch Inspection")
    page.get_by_role("button", name="Inspect").first.click()
    # the batch shows a progress bar, not a spinner: wait for the result tabs themselves
    page.get_by_role("tab", name="Summary").first.wait_for(timeout=1_200_000)
    wait_ready(page)
    for k, tab in enumerate(["Summary", "Recurring defects", "Photo drill-down", "Record & export"]):
        console.clear()
        page.get_by_role("tab", name=tab).first.click()
        page.wait_for_timeout(2500)
        f = OUT / f"batch_{k + 1}_{tab.split()[0].lower()}.png"
        stats = full_screenshot(page, f, 1680, 1050)
        stats.update({"case": "TestCase1", "image": "batch", "page": f"Batch Inspection / {tab}",
                      "screenshot": f.name, "console_errors": list(console)})
        out.append(stats)
        print(f"batch          {tab:22s} imgs={stats['images']:3d} broken={stats['broken_images']} "
              f"charts={stats['charts']:2d} exc={len(stats['exceptions'])} err={len(stats['error_alerts'])} "
              f"console={len(console)}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8501")
    ap.add_argument("--channel", default="msedge")
    ap.add_argument("--batch", action="store_true",
                    help="also run a real batch (dataset photos of TestCase1) on the Batch page and capture its tabs")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    checks = []
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=a.channel, headless=True)
        page = browser.new_page(viewport={"width": 1680, "height": 1050}, device_scale_factor=1)
        console: list[str] = []
        page.on("console", lambda m: console.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: console.append(f"pageerror: {e}"))
        page.goto(a.url)
        wait_ready(page)
        dismiss_streamlit_nudge(page)
        for case, image, tag in RUNS:
            choose(page, "Test case", case)
            choose(page, "Physical photograph", image)
            for name in PAGES:
                console.clear()
                go(page, name)
                f = OUT / f"{tag}_{PAGES.index(name) + 1}_{name.split()[0].lower()}.png"
                top = page.evaluate(PAGE_STATS_JS)  # header vs toolbar at the normal viewport
                stats = full_screenshot(page, f, 1680, 1050)
                stats["header_top_px"], stats["toolbar_bottom_px"] = top["header_top_px"], top["toolbar_bottom_px"]
                stats.update({"case": case, "image": image, "page": name, "screenshot": f.name,
                              "console_errors": list(console)})
                checks.append(stats)
                print(f"{tag:14s} {name:22s} imgs={stats['images']:3d} broken={stats['broken_images']} "
                      f"charts={stats['charts']:2d} tables={stats['tables']:2d} exc={len(stats['exceptions'])} "
                      f"err={len(stats['error_alerts'])} console={len(console)} "
                      f"header_top={stats['header_top_px']} toolbar_bottom={stats['toolbar_bottom_px']}")
        if a.batch:
            checks += batch_flow(page, console)
        browser.close()
    (OUT / "page_checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print("checks written to", OUT / "page_checks.json")


if __name__ == "__main__":
    main()
