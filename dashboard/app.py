"""InspectAI - inspection workstation (Streamlit).

Run:  streamlit run dashboard/app.py      (or run.bat)

The dashboard is a view on the inspection engine in ``src/``: it runs the
pipeline, re-applies decision thresholds to cached detections, and shows the
saved evaluation and test reports. It computes no verdicts of its own.
"""

from __future__ import annotations

import ctypes
import datetime as _dt
import gc
import json
import os
import re
import sys
import threading
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "dashboard"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from app_core import (list_cases, load_case_preview, load_json_report, load_test_results,  # noqa: E402
                      metrics_table, reverify)
from components import charts  # noqa: E402
from components.styles import (CSS, PALETTE, chip, empty, esc, footer, html_table,  # noqa: E402
                               kpi_strip, kv_table, legend, note, page_header, section, side_footer,
                               status_key, topbar)

from src import __version__ as VERSION  # noqa: E402
from src import visualization as viz  # noqa: E402
from src.config import DATASET_ROOT, OUTPUT_ROOT, InspectAIConfig, ToleranceConfig, VerificationConfig  # noqa: E402
from src.data_loader import discover_dataset, load_color  # noqa: E402
from src.quality_index import assembly_quality  # noqa: E402
from src.image_registration import homography_from_points  # noqa: E402
from src.pipeline import InspectionPipeline  # noqa: E402
from src.report_generator import encode_png, save_all, summary_text, to_csv, to_json  # noqa: E402

ASSETS = Path(__file__).resolve().parent / "assets"
st.set_page_config(page_title="InspectAI · Inspection Workstation", page_icon=str(ASSETS / "icon.svg"),
                   layout="wide", initial_sidebar_state="expanded")
st.markdown(CSS, unsafe_allow_html=True)
st.logo(str(ASSETS / "logo.svg"), size="large", icon_image=str(ASSETS / "icon.svg"))


# ----------------------------------------------------------------------------- cached engine
# Hosted mode (Streamlit Community Cloud mounts the repo at /mount/src; ~2.7 GB RAM shared by all
# visitors). One inspection needs ~0.6 GB at its peak, so the hosted app runs one inspection at a
# time, keeps fewer cached results and runs batches in a single process. Local behaviour is unchanged.
HOSTED = Path("/mount/src").exists() or os.environ.get("INSPECTAI_HOSTED") == "1"
RESULT_CACHE = 4 if HOSTED else 24


@st.cache_resource(show_spinner=False)
def engine_lock() -> threading.Lock:
    """Process-wide lock: on the hosted app only one engine run may hold memory at a time."""
    return threading.Lock()


def _release_memory():
    """Return freed heap pages to the OS after an engine run (glibc only; no-op elsewhere)."""
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except OSError:
            pass  # not glibc: nothing to trim, memory is still correct


@st.cache_resource(show_spinner=False)
def get_pipeline(work_scale: float) -> InspectionPipeline:
    cfg = InspectAIConfig()
    cfg.preprocess.work_scale = work_scale
    return InspectionPipeline(cfg)


@st.cache_resource(show_spinner=False, max_entries=RESULT_CACHE)
def run_inspection(dataset: str, case: str, image: str, work_scale: float, manual_key: str):
    pipe = get_pipeline(work_scale)
    tc = discover_dataset(Path(dataset))[case]
    rp = next(p for p in tc.real_paths if p.name == image)
    manual_H = np.array(json.loads(manual_key)) if manual_key else None
    lock = engine_lock() if HOSTED else None
    if lock:
        lock.acquire()
    try:
        return pipe.run(tc, rp, manual_H_original=manual_H)
    finally:
        if lock:
            lock.release()
            _release_memory()


@st.cache_data(show_spinner=False, max_entries=48)
def cached_image(path: str) -> np.ndarray:
    return load_color(Path(path)).copy()


def show(img_bgr: np.ndarray, caption: str | None = None, max_w: int = 1800):
    st.image(viz.to_rgb(viz.downscale(img_bgr, max_w)), caption=caption, width="stretch")


def zoomable(img_bgr: np.ndarray, height: int = 600, key: str | None = None, max_w: int = 1600):
    st.plotly_chart(charts.zoomable_image(viz.to_rgb(viz.downscale(img_bgr, max_w)), height),
                    width="stretch", key=key, config={"scrollZoom": True, "displaylogo": False})


def plot(fig, key: str | None = None):
    st.plotly_chart(fig, width="stretch", key=key, config=charts.PLOT_CONFIG)


def md(html_str: str):
    st.markdown(html_str, unsafe_allow_html=True)


def case_code(name: str) -> str:
    m = re.search(r"(\d+)$", name)
    return f"TC{m.group(1)}" if m else name[:4].upper()


def fmt(v, nd: int = 2, unit: str = "") -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return f"{v:.{nd}f}{unit}" if isinstance(v, (float, np.floating)) else f"{v}{unit}"


# ----------------------------------------------------------------------------- navigation (pages defined below)
def _pages():
    return {
        "Inspection": [
            st.Page(page_overview, title="Overview", icon=":material/space_dashboard:",
                    default=True),
            st.Page(page_visual, title="Visual Inspection", icon=":material/image_search:", url_path="visual"),
            st.Page(page_components, title="Component Analysis", icon=":material/view_list:",
                    url_path="components"),
            st.Page(page_geometry, title="Geometric Inspection", icon=":material/straighten:", url_path="geometry"),
            st.Page(page_batch, title="Batch Inspection", icon=":material/burst_mode:", url_path="batch"),
        ],
        "Records & system": [
            st.Page(page_reports, title="Reports", icon=":material/description:", url_path="reports"),
            st.Page(page_history, title="History & approvals", icon=":material/history:", url_path="history"),
            st.Page(page_about, title="About / Architecture", icon=":material/account_tree:", url_path="about"),
        ],
    }


# ============================================================================= PAGE 1 - OVERVIEW
def page_overview():
    md(page_header("Inspection overview",
                   f"Quality verification of <b>{image}</b> against CAD reference <b>{tc.cad_path.name}</b>",
                   ["Inspection", case, image, "Overview"],
                   aside=f"Run {inspection_id}"))
    reg_key = status_key(reg.status.value)
    md(kpi_strip([
        {"label": "Expected visible", "value": counts["expected_visible"], "sub": f"of {counts['total_in_json']} in JSON"},
        {"label": "Verified present", "value": counts["present"], "sub": "PRESENT", "key": "present"},
        {"label": "Missing", "value": counts["absent"], "sub": "ABSENT", "key": "absent" if counts["absent"] else None},
        {"label": "Uncertain", "value": counts["uncertain"], "sub": "manual review",
         "key": "uncertain" if counts["uncertain"] else None},
        {"label": "Completion", "value": f"{result.completion_pct:.1f}", "unit": "%", "sub": "present / expected"},
        {"label": "Geometric warnings", "value": counts["geometric_warnings"],
         "sub": f"tol. {pos_tol:g} px / {dim_tol:g} %", "key": "uncertain" if counts["geometric_warnings"] else None},
        {"label": "Registration", "value": reg.status.value, "sub": f"edge {reg.edge_score:.3f} · rel. {reg.reliability:.2f}",
         "key": reg_key},
        {"label": "Processing", "value": f"{result.timings['total']:.1f}", "unit": "s", "sub": "engine run time"},
    ]))

    q = assembly_quality(result, ToleranceConfig(position_tol_px=pos_tol, dimension_tol_pct=dim_tol))
    with st.container(key="panel_aqi"):
        md(section("Assembly Quality Index (AQI)", "grade set by hard gates · score capped by the grade"))
        qa, qb, qc = st.columns([0.9, 1.6, 2.2], gap="small")
        with qa:
            val = "—" if q.aqi is None else f"{q.aqi:.1f}"
            md(f'<div class="ia-aqi"><div class="ia-aqi-val">{val}<span>/100</span></div>'
               f'<div>{chip(q.grade)}</div><div class="ia-aqi-gate">{esc(q.gate)}</div></div>')
        with qb:
            si = q.sub_indices
            md(kv_table([(lbl, "—" if si[k] is None else f"{si[k]:.3f}") for k, lbl in (
                ("presence", "Presence (1 − absent share)"), ("certainty", "Certainty (1 − review share)"),
                ("position", "Position (within tolerance)"), ("dimension", "Dimension (within tolerance)"),
                ("registration", "Registration reliability"))] + [
                ("Raw product × 100", "—" if q.aqi_raw is None else f"{q.aqi_raw:.1f}")]))
        with qc:
            if q.findings:
                md(html_table([asdict(f) for f in q.findings],
                              [("severity", "Severity"), ("stencil", "ID"), ("name", "Component"), ("finding", "Finding")],
                              status_cols=["severity"], num_cols=["stencil"], max_height=190))
            else:
                md(empty("No findings: every inspectable component verified within tolerance."))
        st.caption("A missing component always gives REJECT (AQI ≤ 40), whatever the other parts score; any part in "
                   "review or a non-RELIABLE registration gives REVIEW (≤ 75); geometric warnings give ACCEPT WITH "
                   "DEVIATIONS (≤ 90). Caps are a policy choice, not fitted. Component findings are listed in full.")
        _record_form()
        _certificate_panel()

    a, b = st.columns([1.5, 1], gap="small")
    with a, st.container(key="panel_exceptions"):
        exc = rows[rows["cad_visibility"].eq("VISIBLE") & rows["detection_status"].ne("PRESENT")]
        exc = exc.assign(_o=exc["detection_status"].map({"ABSENT": 0, "UNCERTAIN": 1}).fillna(2)).sort_values("_o")
        md(section("Exceptions requiring action", f"{len(exc)} item(s)"))
        if len(exc):
            md(html_table(
                [{**r, "evidence_score": fmt(r["evidence_score"], 3), "confidence": fmt(r["confidence"], 2)}
                 for r in exc.to_dict("records")],
                [("component_id", "ID"), ("component_name", "Component"), ("family", "Family"),
                 ("detection_status", "Status"), ("reason", "Finding"), ("evidence_score", "Score"),
                 ("confidence", "Conf.")],
                status_cols=["detection_status"], num_cols=["component_id", "evidence_score", "confidence"]))
        else:
            md(empty("No exceptions: every inspectable component was verified present."))
        geo_warn = rows[rows["geometric_status"].str.contains("WARNING")]
        if len(geo_warn):
            st.write("")
            md(section("Geometric deviations", f"{len(geo_warn)} outside tolerance"))
            md(html_table(
                [{**r, "position_dev_px": fmt(r["position_dev_px"], 1), "dimension_dev_pct": fmt(r["dimension_dev_pct"], 1)}
                 for r in geo_warn.to_dict("records")],
                [("component_id", "ID"), ("component_name", "Component"), ("position_dev_px", "E_p (px)"),
                 ("dimension_dev_pct", "E_d (%)"), ("geometric_status", "Geometry")],
                status_cols=["geometric_status"], num_cols=["component_id", "position_dev_px", "dimension_dev_pct"]))
    with b, st.container(key="panel_status"):
        md(section("Status distribution", f"{counts['total_in_json']} JSON entries"))
        plot(charts.status_distribution(counts), key="ov_dist")
        md(legend([(f"Present ({counts['present']})", PALETTE["present"]),
                   (f"Absent ({counts['absent']})", PALETTE["absent"]),
                   (f"Uncertain ({counts['uncertain']})", PALETTE["uncertain"]),
                   (f"Not inspectable in this view ({counts['not_inspectable']})", "#c3c9d2")]))
        st.write("")
        md(kv_table([
            ("Overall result", chip(result.overall_status)),
            ("Inspectable in this view", f"{counts['expected_visible']} of {counts['total_in_json']}"),
            ("Not inspectable (occluded)", str(counts["not_inspectable"] - counts["cad_data_issues"])),
            ("CAD-data issues (no mask pixels)", str(counts["cad_data_issues"])),
            ("Registration method", reg.method),
            ("Decision thresholds", f"PRESENT ≥ {present_thr:.2f} · ABSENT ≤ {absent_thr:.2f}"),
        ], raw=True))
        st.caption("Parts that cannot be seen in this view are reported, never counted as missing.")

    a, b = st.columns([1.15, 1], gap="small")
    with a, st.container(key="panel_photo"):
        md(section("Annotated photograph", "missing and review items at their expected location"))
        show(viz.missing_visualization(real_img, result, scale))
        md(legend([("Absent (expected location)", PALETTE["absent"]), ("Uncertain", PALETTE["uncertain"])]))
    with b, st.container(key="panel_family"):
        fam = pd.DataFrame([asdict(f) for f in result.family_summary()])
        md(section("Count by component family", f"{len(fam)} families"))
        md(html_table(fam.to_dict("records"),
                      [("family", "Family"), ("total_in_json", "JSON"), ("expected_visible", "Visible"),
                       ("detected", "Present"), ("missing", "Missing"), ("uncertain", "Uncert.")],
                      num_cols=["total_in_json", "expected_visible", "detected", "missing", "uncertain"]))
        st.write("")
        plot(charts.family_bars(fam), key="ov_fam")
    with st.expander("Processing stages"):
        plot(charts.timing_bars(result.timings), key="ov_time")


# ============================================================================= PAGE 2 - VISUAL INSPECTION
VIEWS = ["Side-by-side", "CAD ↔ photo blend", "Defect heatmap", "Detections (photo)", "CAD segmentation",
         "CAD inspection", "Missing items", "Registration check"]


def page_visual():
    md(page_header("Visual inspection", "CAD reference and photograph with inspection overlays",
                   ["Inspection", case, image, "Visual inspection"]))
    insp = rows[rows["cad_visibility"].eq("VISIBLE")]
    labels = {int(r.component_id): f"{r.component_id} · {r.component_name}" for r in insp.itertuples()}
    t1, t2 = st.columns([5, 1.3], vertical_alignment="center")
    with t1:
        view = st.segmented_control("View", VIEWS, default=VIEWS[0], key="vis_view",
                                    label_visibility="collapsed") or VIEWS[0]
    with t2:
        with st.popover(f"Overlay components ({len(st.session_state.get(f'vis_sel_{case}_{image}', labels))}"
                        f"/{len(labels)})", width="stretch"):
            visible = st.multiselect("Components shown in overlays", list(labels), default=list(labels),
                                     format_func=lambda k: labels[k], key=f"vis_sel_{case}_{image}")
    with st.container(key="panel_view"):
        md(legend([("Present", PALETTE["present"]), ("Absent (expected location)", PALETTE["absent"]),
                   ("Uncertain", PALETTE["uncertain"]), ("CAD boundary", PALETTE["cad"]),
                   ("Position warning (arrow)", "#d4b100")]))
        if view == "Side-by-side":
            show(viz.side_by_side(viz.annotate_cad(cad_img, result, visible),
                                  viz.annotate_real(real_img, result, scale, visible),
                                  ("CAD reference", "Real photograph")))
        elif view == "CAD ↔ photo blend":
            alpha = st.slider("CAD opacity", 0.0, 1.0, 0.5, 0.05, key="vis_blend",
                              help="0 = photograph only, 1 = registered CAD render only")
            zoomable(viz.blend_cad_on_photo(cad_img, real_img, reg.H_original, alpha), key="z_blend")
            st.caption("The CAD render warped into the photograph with the registration homography. Slide the opacity "
                       "to compare the physical assembly with its design at every location.")
        elif view == "Defect heatmap":
            zoomable(viz.defect_heatmap(real_img, result, scale, pos_tol, dim_tol), key="z_heat")
            st.caption("Soft heat at each problem location: red = missing, amber = review, lighter amber = geometric "
                       "deviation (scaled by how far outside tolerance). Display weights only; decisions are unchanged.")
        elif view == "Detections (photo)":
            zoomable(viz.annotate_real(real_img, result, scale, visible), key="z_real")
            st.caption("Scroll to zoom, drag to pan. Yellow arrows mark position warnings.")
        elif view == "CAD segmentation":
            zoomable(viz.cad_segmentation_overlay(cad_img, model.labels, model.components), key="z_seg")
        elif view == "CAD inspection":
            zoomable(viz.annotate_cad(cad_img, result, visible), key="z_cad")
        elif view == "Missing items":
            zoomable(viz.missing_visualization(real_img, result, scale), key="z_miss")
        else:
            zoomable(viz.registration_overlay(real_img, model.label_work, reg.H_work, scale), key="z_reg")
            st.caption(f"CAD component boundaries (blue) mapped onto the photo with transform '{reg.method}'. "
                       "Misalignment here would invalidate every downstream verdict.")

    st.write("")
    md(section("Component inspector", "CAD reference vs photograph at the detected placement"))
    all_ids = {cr.component.stencil: cr for cr in result.components}
    ids = list(all_ids)
    # Open on the first part that was inspected in the photo, so the default view
    # shows a CAD/photo pair rather than a CAD-data-issue notice.
    first = next((i for i, k in enumerate(ids) if all_ids[k].detection is not None), 0)
    sel = st.selectbox("Component", ids, index=first,
                       format_func=lambda k: f"{k} · {all_ids[k].component.name}  [{all_ids[k].verdict.status.value}]",
                       key=f"hl_{case}_{image}")
    cr = all_ids[sel]
    if cr.component.contour is None:
        md(note("This component has no pixels in the CAD mask (CAD-data issue); there is nothing to highlight.",
                "warn"))
        return
    col = viz.STATUS_COLOR[cr.verdict.status]
    cad_hl = viz.highlight_component(cad_img, cr.component.contour.reshape(-1, 2), viz.BLUE, f"CAD: {cr.component.name}")
    real_c = viz.placed_contour(cr, scale) if cr.detection else None
    real_hl = viz.highlight_component(real_img, real_c, col, f"{cr.verdict.status.value}") if real_c is not None \
        else (real_img * 0.55).astype(np.uint8)
    a, b, c = st.columns([1, 1, 1.05], gap="small")
    with a, st.container(key="panel_cadcrop"):
        md(section("CAD reference"))
        show(viz.crop_to(cad_hl, cr.component.bbox, 160))
    with b, st.container(key="panel_realcrop"):
        md(section("Photograph"))
        if real_c is not None:
            x0, y0 = real_c.min(0)
            x1, y1 = real_c.max(0)
            show(viz.crop_to(real_hl, (int(x0), int(y0), int(x1 - x0), int(y1 - y0)), 160))
        else:
            md(empty("Not inspected in the photograph (occluded or not visible in this view)."))
    with c, st.container(key="panel_props"):
        v = cr.verdict
        r = rows[rows["component_id"].eq(sel)].iloc[0]
        md(section("Properties", f"ID {sel}"))
        md(kv_table([
            ("Status", chip(v.status.value)),
            ("Component", cr.component.name),
            ("Family / kind", f"{cr.component.family} / {cr.component.kind.value}"),
            ("Finding", v.reason.value),
            ("Evidence score", fmt(v.score, 3)),
            ("Confidence", fmt(v.confidence, 3)),
            ("Position deviation E_p", fmt(r["position_dev_px"], 1, " px")),
            ("Dimension deviation E_d", fmt(r["dimension_dev_pct"], 1, " %")),
            ("Geometry", chip(r["geometric_status"])),
        ], raw=True))
        if v.contributions:
            plot(charts.evidence_bars(v.contributions), key="vi_ev")
        if cr.detection:
            with st.expander("Raw evidence"):
                st.json(cr.detection.evidence.as_dict())
    with st.expander("Full-frame highlight"):
        a, b = st.columns(2)
        with a:
            show(cad_hl, "CAD")
        with b:
            show(real_hl, "Photograph")


# ============================================================================= PAGE 3 - COMPONENT ANALYSIS
STATUS_FILTERS = ["Present", "Absent", "Uncertain", "Position warning", "Dimension warning", "Not inspectable"]


def _status_style(v):
    k = status_key(str(v))
    return f"color: {PALETTE[k]}; font-weight: 600" if k != "na" else f"color: {PALETTE['muted']}"


TILE = 200


def _tile(img: np.ndarray, size: int = TILE) -> np.ndarray:
    """Fit a crop into a fixed square tile (letterboxed), so the gallery has a uniform grid."""
    h, w = img.shape[:2]
    f = size / max(h, w)
    r = cv2.resize(img, (max(1, int(round(w * f))), max(1, int(round(h * f)))), interpolation=cv2.INTER_AREA)
    out = np.full((size, size, 3), (250, 248, 247), np.uint8)
    y, x = (size - r.shape[0]) // 2, (size - r.shape[1]) // 2
    out[y:y + r.shape[0], x:x + r.shape[1]] = r
    return out


def page_components():
    md(page_header("Component analysis", "Per-component verdicts, evidence and deviations",
                   ["Inspection", case, image, "Component analysis"]))
    a, b, c = st.columns([1.3, 2, 0.9], vertical_alignment="bottom")
    q = a.text_input("Search", "", placeholder="Name, family or ID", key="ca_q")
    filt = b.multiselect("Status filter", STATUS_FILTERS, default=[], key="ca_f", placeholder="All statuses")
    only_vis = c.toggle("Inspectable only", value=False, key="ca_vis")
    df = rows.copy()
    if q:
        ql = q.lower()
        df = df[df.apply(lambda r: ql in str(r["component_name"]).lower() or ql in str(r["family"]).lower()
                         or ql == str(r["component_id"]), axis=1)]
    if only_vis:
        df = df[df["cad_visibility"].eq("VISIBLE")]
    if filt:
        m = pd.Series(False, index=df.index)
        if "Present" in filt:
            m |= df["detection_status"].eq("PRESENT")
        if "Absent" in filt:
            m |= df["detection_status"].eq("ABSENT")
        if "Uncertain" in filt:
            m |= df["detection_status"].eq("UNCERTAIN") & df["cad_visibility"].eq("VISIBLE")
        if "Position warning" in filt:
            m |= df["geometric_status"].str.contains("POSITION")
        if "Dimension warning" in filt:
            m |= df["geometric_status"].str.contains("DIMENSION")
        if "Not inspectable" in filt:
            m |= df["cad_visibility"].ne("VISIBLE")
        df = df[m]
    vis = df[df["cad_visibility"].eq("VISIBLE")]
    md(kpi_strip([
        {"label": "Shown", "value": len(df), "sub": f"of {len(rows)} JSON entries"},
        {"label": "Present", "value": int(vis["detection_status"].eq("PRESENT").sum()), "key": "present"},
        {"label": "Absent", "value": int(vis["detection_status"].eq("ABSENT").sum()), "key": "absent"},
        {"label": "Uncertain", "value": int(vis["detection_status"].eq("UNCERTAIN").sum()), "key": "uncertain"},
        {"label": "Not inspectable", "value": int(df["cad_visibility"].ne("VISIBLE").sum()), "sub": "hidden / no pixels"},
        {"label": "Geometric warnings", "value": int(df["geometric_status"].str.contains("WARNING").sum())},
    ]))
    cols = ["component_id", "component_name", "family", "expected_status", "detection_status", "reason", "confidence",
            "evidence_score", "position_dev_px", "dimension_dev_pct", "geometric_status", "final_result",
            "expected_x", "expected_y", "detected_x", "detected_y"]
    # Colour only; number formats come from column_config (Streamlit shows empty cells as a faint "None").
    styled = df[cols].style.map(_status_style, subset=["detection_status", "geometric_status", "final_result"])
    with st.container(key="panel_table"):
        st.dataframe(
            styled, hide_index=True, height=min(38 + 35 * len(df), 560), width="stretch",
            column_config={
                "component_id": st.column_config.NumberColumn("ID", width="small", pinned=True),
                "component_name": st.column_config.TextColumn("Component", width="medium", pinned=True),
                "family": st.column_config.TextColumn("Family", width="medium"),
                "expected_status": st.column_config.TextColumn("Expected status", width="medium"),
                "detection_status": st.column_config.TextColumn("Status", width="small"),
                "reason": st.column_config.TextColumn("Finding", width="medium"),
                "confidence": st.column_config.ProgressColumn("Confidence", min_value=0.0, max_value=1.0,
                                                              format="%.2f", width="small"),
                "evidence_score": st.column_config.ProgressColumn("Evidence", min_value=0.0, max_value=1.0,
                                                                  format="%.2f", width="small"),
                "position_dev_px": st.column_config.NumberColumn("E_p (px)", format="%.1f", width="small"),
                "dimension_dev_pct": st.column_config.NumberColumn("E_d (%)", format="%.1f", width="small"),
                "geometric_status": st.column_config.TextColumn("Geometry", width="medium"),
                "final_result": st.column_config.TextColumn("Result", width="medium"),
                "expected_x": st.column_config.NumberColumn("Nominal x", format="%.1f", width="small"),
                "expected_y": st.column_config.NumberColumn("Nominal y", format="%.1f", width="small"),
                "detected_x": st.column_config.NumberColumn("Measured x", format="%.1f", width="small"),
                "detected_y": st.column_config.NumberColumn("Measured y", format="%.1f", width="small"),
            })
        st.caption("Positions in registered pixels at original resolution (CAD frame). Parts that cannot be seen in "
                   "this view carry status UNCERTAIN with the finding 'occluded in this view' (or a CAD-data issue) "
                   "and are not counted as uncertain in the totals. Confidence is empty for UNCERTAIN results by design.")
    with st.expander("Raw measured cues (diagnostic)"):
        st.dataframe(df[["component_id", "component_name", "edge_support", "shape_ncc", "distinctiveness",
                         "texture", "geometry_completeness", "family_consistency", "cad_area_px", "cad_regions",
                         "notes"]], hide_index=True, width="stretch")

    shown = [cr for cr in result.components if cr.component.inspectable and cr.detection is not None
             and cr.component.stencil in set(df["component_id"].astype(int))]
    st.write("")
    md(section("Component crops", f"CAD (blue) vs photograph at the detected placement · {len(shown)} shown"))
    if not shown:
        md(empty("No inspected component matches the current filter."))
        return
    per_row = 5
    for i in range(0, len(shown), per_row):
        cols_ = st.columns(per_row, gap="small")
        for col, cr in zip(cols_, shown[i:i + per_row]):
            cad_c = viz.outlined_crop(cad_img, cr.component.bbox, cr.component.contour.reshape(-1, 2), viz.BLUE)
            pc = viz.placed_contour(cr, scale)
            real_c = viz.outlined_crop(real_img, cr.component.bbox, pc, viz.STATUS_COLOR[cr.verdict.status])
            pair = np.hstack([_tile(cad_c), np.full((TILE, 4, 3), 255, np.uint8), _tile(real_c)])
            with col, st.container(key=f"panel_crop_{cr.component.stencil}"):
                st.image(viz.to_rgb(pair), width="stretch")
                md(f'<div style="display:flex;justify-content:space-between;gap:6px;font-size:.72rem">'
                   f'<span title="{cr.component.name}" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">'
                   f'<b>{cr.component.stencil}</b> · {cr.component.name}</span>{chip(cr.verdict.status.value)}</div>')


# ============================================================================= PAGE 4 - GEOMETRIC INSPECTION
def page_geometry():
    md(page_header("Geometric inspection", "Position and dimension deviation from CAD nominal (Problem Statement 2)",
                   ["Inspection", case, image, "Geometric inspection"]))
    metro = result.metrology or {}
    if metro.get("calibrated"):
        md(note(f'<b>Millimetre values available</b> from reference calibration <code>{esc(metro["file"])}</code> '
                f'({esc(metro["method"])}, {metro["n_reference_points"]} points, fit RMS {metro["fit_rms_mm"]} mm; '
                f'source: {esc(metro["source"])}). Uncertainties U are expanded (k = 2) and exclude CAD-registration '
                'error; decisions follow ISO 14253-1 (CONFORMS / DOES_NOT_CONFORM / INCONCLUSIVE).', "ok"))
    else:
        md(note('<b>Not calibrated:</b> no reference calibration exists for this photograph '
                '(<code>calibration/metrology/&lt;TestCase&gt;.json</code>), so values stay in pixels. The metrology '
                'layer (perspective-corrected mm, uncertainty, physical tolerances) activates when one is supplied; '
                'see <code>calibration/metrology/README.md</code>.', "warn"))
    md(note(
        'Measured after registration in the CAD image frame, in <b>registered pixels at original resolution</b>. '
        f'Position resolution {1 / scale:.1f} px · size resolution {100 * pipe.cfg.detection.size_scale_step:g} % '
        f'(measured over {pipe.cfg.detection.size_scale_min:.2f}–{pipe.cfg.detection.size_scale_max:.2f}× CAD size). '
        'Parts reported UNCERTAIN as <i>wrong-size candidates</i> are measured too.'))
    meas = rows.dropna(subset=["position_dev_px"])
    if meas.empty:
        md(empty("No component could be measured (requires a PRESENT verdict or a wrong-size candidate, and a "
                 "registration that did not fail)."))
        return
    gs = meas["geometric_status"]
    md(kpi_strip([
        {"label": "Measured", "value": len(meas), "sub": f"of {counts['expected_visible']} inspectable"},
        {"label": "Within tolerance", "value": int(gs.eq("WITHIN_TOLERANCE").sum()), "key": "present"},
        {"label": "Position warnings", "value": int(gs.str.contains("POSITION").sum()),
         "key": "uncertain" if gs.str.contains("POSITION").any() else None},
        {"label": "Dimension warnings", "value": int(gs.str.contains("DIMENSION").sum()),
         "key": "uncertain" if gs.str.contains("DIMENSION").any() else None},
        {"label": "Median E_p", "value": f"{meas['position_dev_px'].median():.1f}", "unit": "px"},
        {"label": "Max E_p", "value": f"{meas['position_dev_px'].max():.1f}", "unit": "px"},
        {"label": "Median E_d", "value": f"{meas['dimension_dev_pct'].median():.1f}", "unit": "%"},
        {"label": "Tolerances", "value": f"{pos_tol:g} px", "sub": f"dimension {dim_tol:g} %"},
    ]))
    a, b = st.columns([1.15, 1], gap="small")
    with a, st.container(key="panel_scatter"):
        mag = st.slider("Deviation magnification (display only)", 1.0, 10.0, 3.0, 0.5, key="geo_mag")
        plot(charts.position_scatter(meas, mag), key="geo_sc")
    with b, st.container(key="panel_vectors"):
        md(section("Deviation vectors on the photograph", f"×{mag:g}"))
        show(viz.deviation_visualization(real_img, result, scale, mag))
    a, b = st.columns(2, gap="small")
    with a, st.container(key="panel_ep"):
        plot(charts.deviation_bars(meas, "position_dev_px", pos_tol, "Positional deviation E_p", " px"), key="geo_ep")
    with b, st.container(key="panel_ed"):
        plot(charts.deviation_bars(meas, "dimension_dev_pct", dim_tol, "Relative dimensional deviation E_d", " %"),
             key="geo_ed")
    with st.container(key="panel_geotable"):
        md(section("Measurement table", f"{len(meas)} components"))
        cols = ["component_id", "component_name", "detection_status", "expected_x", "expected_y", "detected_x",
                "detected_y", "position_dev_px", "width_dev_pct", "height_dev_pct", "dimension_dev_pct",
                "geometric_status"]
        if metro.get("calibrated"):  # physical columns only when a reference calibration supports them
            cols += ["position_dev_mm", "position_U_mm", "position_decision", "dimension_dev_mm", "dimension_U_mm",
                     "dimension_decision", "physical_status"]
        st.dataframe(meas[cols].style.map(_status_style, subset=["detection_status", "geometric_status"]),
                     hide_index=True, width="stretch",
                     column_config={"component_id": st.column_config.NumberColumn("ID", width="small"),
                                    "component_name": "Component", "detection_status": "Status",
                                    "expected_x": st.column_config.NumberColumn("Nominal x", format="%.1f"),
                                    "expected_y": st.column_config.NumberColumn("Nominal y", format="%.1f"),
                                    "detected_x": st.column_config.NumberColumn("Measured x", format="%.1f"),
                                    "detected_y": st.column_config.NumberColumn("Measured y", format="%.1f"),
                                    "position_dev_px": st.column_config.NumberColumn("E_p (px)", format="%.2f"),
                                    "width_dev_pct": st.column_config.NumberColumn("Width dev. (%)", format="%.1f"),
                                    "height_dev_pct": st.column_config.NumberColumn("Height dev. (%)", format="%.1f"),
                                    "dimension_dev_pct": st.column_config.NumberColumn("E_d (%)", format="%.1f"),
                                    "geometric_status": "Geometry",
                                    "position_dev_mm": st.column_config.NumberColumn("E_p (mm)", format="%.2f"),
                                    "position_U_mm": st.column_config.NumberColumn("U pos. (mm, k=2)", format="%.2f"),
                                    "position_decision": "Position decision",
                                    "dimension_dev_mm": st.column_config.NumberColumn("ΔD (mm)", format="%+.2f"),
                                    "dimension_U_mm": st.column_config.NumberColumn("U size (mm, k=2)", format="%.2f"),
                                    "dimension_decision": "Size decision", "physical_status": "Metrology"})
    with st.expander("Definitions"):
        st.latex(r"E_p=\sqrt{(x_{real}-x_{CAD})^2+(y_{real}-y_{CAD})^2}\qquad "
                 r"E_d=\frac{|D_{real}-D_{CAD}|}{D_{CAD}}\times100")
        st.caption("D is the component's bounding-box diagonal. A warning is raised when E_p exceeds the position "
                   "tolerance or E_d exceeds the dimension tolerance.")


# ============================================================================= PAGE 5 - REPORTS
GROUP_LABELS = {"calibration_fit": "1 · Calibration (fit)", "real_held_out_TestCase1": "2 · Real held-out · TestCase1",
                "real_held_out_TestCase2": "2 · Real held-out · TestCase2",
                "real_held_out_all": "2 · Real held-out · all photos"}
TRACK_LABELS = {"synthetic_defects": "3 · Synthetic defects (held-out bases)",
                "stress": "4 · Stress tests (held-out bases, no defects)"}
CLASS_COLS = [("gt", "GT class"), ("n", "Parts"), ("pred_present", "→ PRESENT"), ("pred_review", "→ REVIEW"),
              ("pred_absent", "→ ABSENT"), ("passed_as_present", "Defect passed"), ("false_absent", "False ABSENT"),
              ("caught_rate", "Caught"), ("present_rate", "Present rate")]


def _class_rows(m: dict, **extra) -> list[dict]:
    return [{**extra, "gt": cls, **v} for cls, v in m.items()]
METRIC_LABELS = {"group": "Group", "n_components": "Parts", "n_gt_absent": "GT absent", "n_gt_present": "GT present",
                 "tp": "TP", "fp": "FP", "fn": "FN", "tn": "TN", "missing_precision": "Precision",
                 "missing_recall": "Recall", "missing_f1": "F1", "missing_flagged_recall": "Flagged recall",
                 "false_positive_rate": "FPR", "present_recall": "Present recall", "uncertain_rate": "Uncertain rate",
                 "exact_accuracy": "Exact acc."}


def _metric_df(block: dict) -> pd.DataFrame:
    df = pd.DataFrame(metrics_table(block))
    if "group" in df:
        df["group"] = df["group"].map(lambda g: GROUP_LABELS.get(g, g))
    return df.rename(columns=METRIC_LABELS)


def _metric_numeric(df: pd.DataFrame) -> pd.DataFrame:
    num = [c for c in df.columns if c != "Group"]
    for c in num:  # numeric columns that contain None (undefined metric) -> float NaN -> "n/a"
        if all(v is None or isinstance(v, (int, float)) for v in df[c]):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def page_reports():
    md(page_header("Reports", "Inspection report exports, dataset evaluation and validation status",
                   ["Records", case, image, "Reports"]))
    stem = f"{result.test_case}_{Path(result.real_file).stem}"
    a, b = st.columns([1.25, 1], gap="small")
    with a, st.container(key="panel_exports"):
        md(section("Inspection report exports", f"run {inspection_id}"))
        st.caption("Data")
        c1, c2, c3 = st.columns(3)
        c1.download_button("Component report (CSV)", to_csv(result), f"{stem}_components.csv", "text/csv",
                           width="stretch", icon=":material/table_view:")
        c2.download_button("Inspection report (JSON)", to_json(result), f"{stem}_report.json", "application/json",
                           width="stretch", icon=":material/data_object:")
        c3.download_button("Summary (TXT)", summary_text(result), f"{stem}_summary.txt", "text/plain",
                           width="stretch", icon=":material/article:")
        st.caption("Images")
        c1, c2, c3 = st.columns(3)
        c1.download_button("Annotated CAD (PNG)", encode_png(viz.annotate_cad(cad_img, result)),
                           f"{stem}_cad_annotated.png", "image/png", width="stretch", icon=":material/image:")
        c2.download_button("Annotated photo (PNG)", encode_png(viz.annotate_real(real_img, result, scale)),
                           f"{stem}_real_annotated.png", "image/png", width="stretch", icon=":material/image:")
        c3.download_button("Missing items (PNG)", encode_png(viz.missing_visualization(real_img, result, scale)),
                           f"{stem}_missing.png", "image/png", width="stretch", icon=":material/image:")
        if st.button("Save complete report set to outputs/", icon=":material/save:"):
            paths = save_all(model, result, OUTPUT_ROOT)
            st.success("Saved:\n\n" + "\n".join(f"- `{p}`" for p in paths.values()))
    with b, st.container(key="panel_record"):
        md(section("Report record"))
        md(kv_table([
            ("Inspection ID", inspection_id), ("Result", chip(result.overall_status)),
            ("Photograph", result.real_file), ("CAD / mask / JSON", f"{result.cad_file} / {result.mask_file} / {result.json_file}"),
            ("Executed (UTC)", executed), ("Registration", f"{reg.status.value} · {reg.method}"),
            ("Units", "registered image pixels (uncalibrated); no millimetres"),
        ], raw=True))
    with st.expander("Inspection summary (text report preview)"):
        st.code(summary_text(result), language="text", height=420)

    # ---------------------------------------------------------------- validation status (pytest JUnit XML)
    st.write("")
    tr_path = OUTPUT_ROOT / "reports" / "test_results.xml"
    tr = load_test_results(tr_path)
    with st.container(key="panel_validation"):
        if tr is None:
            md(section("Validation status (automated test suite)"))
            md(empty("No test report found. Run `run.bat test` or "
                     "`python -m pytest --junitxml=outputs/reports/test_results.xml`."))
        else:
            when = _dt.datetime.fromtimestamp(tr["file_mtime"]).strftime("%Y-%m-%d %H:%M")
            md(section("Validation status (automated test suite)",
                       f"from {tr_path.relative_to(ROOT).as_posix()} · {when} · {tr['time_s']:.0f} s"))
            md(kpi_strip([
                {"label": "Tests", "value": tr["total"]},
                {"label": "Passed", "value": tr["passed"], "key": "present"},
                {"label": "Failed", "value": tr["failed"], "key": "absent" if tr["failed"] else None},
                {"label": "Skipped", "value": tr["skipped"]},
                {"label": "Errors", "value": tr["errors"], "key": "absent" if tr["errors"] else None},
                {"label": "Suite status", "value": "PASSING" if tr["failed"] + tr["errors"] == 0 else "NOT PASSING",
                 "key": "present" if tr["failed"] + tr["errors"] == 0 else "absent"},
            ]))
            if tr["not_passed"]:
                md(html_table(tr["not_passed"], [("test", "Test"), ("outcome", "Outcome"), ("message", "Message")],
                              status_cols=["outcome"]))
                st.caption("Failing acceptance tests are kept on purpose: they encode required behaviour that the "
                           "frozen system does not yet achieve on held-out photographs (see docs/limitations.md).")

    # ---------------------------------------------------------------- dataset evaluation
    st.write("")
    ev_path = OUTPUT_ROOT / "reports" / "evaluation.json"
    ev = load_json_report(ev_path)
    with st.container(key="panel_eval"):
        if ev is None:
            md(section("Dataset evaluation"))
            md(empty("No evaluation has been generated yet. Run `python main.py --evaluate`."))
        else:
            when = _dt.datetime.fromtimestamp(ev_path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
            md(section("Dataset evaluation (frozen calibration)",
                       f"from {ev_path.relative_to(ROOT).as_posix()} · {when}"))
            h = ev["metrics"].get("real_held_out_all", {})
            if h:
                md(kpi_strip([
                    {"label": "Real held-out parts", "value": h["n_components"], "sub": f"{h['n_gt_absent']} truly missing"},
                    {"label": "Detected ABSENT", "value": f"{h['tp']}/{h['n_gt_absent']}", "sub": "true positives"},
                    {"label": "Missed", "value": h["fn"], "sub": "false negatives", "key": "absent" if h["fn"] else None},
                    {"label": "False alarms", "value": h["fp"], "key": "present" if h["fp"] == 0 else "absent"},
                    {"label": "Precision", "value": fmt(h["missing_precision"], 3)},
                    {"label": "Recall", "value": fmt(h["missing_recall"], 3)},
                    {"label": "Flagged recall", "value": fmt(h["missing_flagged_recall"], 3), "sub": "ABSENT or UNCERTAIN"},
                    {"label": "Missing passed", "value": h.get("missing_passed_as_present", "—"),
                     "sub": "missing part reported PRESENT", "key": "present" if not h.get("missing_passed_as_present") else "absent"},
                ]))
            st.caption("Real held-out photographs only (track 2); positive class = ABSENT. Calibration, synthetic-defect "
                       "and stress tracks are reported separately and never pooled. TestCase1 held-out photos are edits "
                       "of the calibration exposure; TestCase2 is the only independent assembly.")
            t1, t5, t2, t3, t4 = st.tabs(["Presence / absence", "Synthetic defects & stress", "Counting",
                                          "Test-case level", "Geometry (PS2)"])
            with t5:
                su_path = OUTPUT_ROOT / "reports" / "evaluation_suite.json"
                su = load_json_report(su_path)
                if su is None:
                    md(empty("No suite results yet. Run `python main.py --evaluate-suite`."))
                else:
                    for tr, t in su["tracks"].items():
                        md(section(TRACK_LABELS.get(tr, tr), f"{t['n_images']} images · {t['n_parts']} parts · "
                                   f"registration {t['registration']}"))
                        rows = _class_rows(t["overall"], scope="all")
                        for c, m in t["by_test_case"].items():
                            rows += _class_rows(m, scope=c)
                        md(html_table(rows, [("scope", "Scope")] + CLASS_COLS, status_cols=[],
                                      num_cols=[k for k, _ in CLASS_COLS[1:]]))
                        with st.expander(f"By condition ({len(t['by_condition'])})"):
                            rows = [r for c, m in t["by_condition"].items() for r in _class_rows(m, condition=c)]
                            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
                    if su["failures"]:
                        md(note(f"{len(su['failures'])} suite job(s) failed: "
                                + "; ".join(f["name"] for f in su["failures"]), "bad"))
                    for n in su.get("notes", []):
                        st.markdown(f"- {n}")
            with t1:
                st.dataframe(_metric_numeric(_metric_df(ev["metrics"])), hide_index=True, width="stretch")
                st.caption("An empty precision cell means precision is undefined: no part in that group was "
                           "reported ABSENT.")
                errs = [dict(r, group=GROUP_LABELS.get(g, g)) for g, rr in ev["component_rows"].items() for r in rr
                        if r["gt"] != r["pred"]]
                md(section("Errors and uncertain results", f"{len(errs)} rows"))
                if errs:
                    md(html_table(errs, [("group", "Group"), ("test_case", "Test case"), ("image", "Image"),
                                         ("stencil", "ID"), ("name", "Component"), ("gt", "Ground truth"),
                                         ("pred", "InspectAI"), ("reason", "Reason"), ("score", "Score")],
                                  status_cols=["gt", "pred"], num_cols=["stencil", "score"]))
                else:
                    md(empty("none"))
            with t2:
                st.dataframe(_metric_df(ev["counting"]), hide_index=True, width="stretch")
            with t3:
                il = pd.DataFrame(ev["image_level"])
                st.dataframe(il.style.map(_status_style, subset=["overall_status"]), hide_index=True, width="stretch")
            with t4:
                st.dataframe(pd.DataFrame(metrics_table(ev["geometry"])), hide_index=True, width="stretch")
                if ev.get("geometry_rows"):
                    with st.expander(f"Perturbation rows ({len(ev['geometry_rows'])})"):
                        st.dataframe(pd.DataFrame(ev["geometry_rows"]), hide_index=True, width="stretch")
            with st.expander("Calibrated parameters and notes"):
                st.json(ev.get("calibration_parameters", {}))
                for n in ev.get("notes", []):
                    st.markdown(f"- {n}")
            mdp = OUTPUT_ROOT / "reports" / "evaluation.md"
            if mdp.exists():
                st.download_button("Evaluation report (Markdown)", mdp.read_text(encoding="utf-8"), "evaluation.md",
                                   "text/markdown", icon=":material/download:")

    st.write("")
    ds = OUTPUT_ROOT / "reports" / "dataset_inspection.md"
    if ds.exists():
        with st.expander("Dataset inspection report (files, mask encoding, visibility, edits)"):
            st.markdown(ds.read_text(encoding="utf-8"))
    else:
        md(empty("Run `python main.py --analyze-dataset` to generate the dataset report."))



# ============================================================================= HISTORY
_HS_LOCAL = threading.local()


def history_store():
    """One SQLite connection per Streamlit script thread (sqlite3 connections must not be shared across
    threads). Concurrent writers are serialised by SQLite itself (WAL, 30 s busy timeout)."""
    from src.history import HistoryStore

    hs = getattr(_HS_LOCAL, "store", None)
    if hs is None:
        hs = _HS_LOCAL.store = HistoryStore()
    return hs


def _record_form():
    """Explicit, attributed recording of the inspection shown (never automatic on rerun)."""
    from src.history import HistoryError

    hs = history_store()
    existing = hs.get(inspection_id)
    with st.expander("Record this inspection in the history (traceability)", expanded=False):
        if existing is not None:
            ap = existing["approval"]["state"]
            md(note(f"Recorded as <b>{esc(inspection_id)}</b> by {esc(existing['operator'])} at "
                    f"{esc(existing['created_utc'])} · approval: <b>{esc(ap)}</b>. Decisions are made on the "
                    "History &amp; approvals page.", "ok"))
            return
        c1, c2, c3 = st.columns([1.2, 1, 0.8], gap="small")
        op = c1.text_input("Operator (required)", key="hist_operator")
        stn = c2.text_input("Station / line", key="hist_station")
        c3.write("")
        if c3.button("Record", icon=":material/save:", disabled=not op.strip(), key="hist_record"):
            try:
                iid = hs.record(result, operator=op.strip(), station=stn.strip() or None,
                                source="dashboard-exploratory" if non_default else "dashboard",
                                image=real_img, inspection_id=inspection_id)
                st.success(f"Recorded {iid} · approval {hs.approval(iid).state}")
            except HistoryError as exc:
                st.error(str(exc))
        if non_default:
            st.caption("Settings differ from the calibrated defaults: the record will be marked exploratory.")


def _defect_heatmap_on_cad(case_name: str, rates: dict, names: dict, key: str):
    cases_all = discover_dataset(dataset)
    if case_name not in cases_all:
        md(empty(f"Test case {case_name} is not in the dataset folder; no CAD to draw on."))
        return
    tcx = cases_all[case_name]
    mdl = get_pipeline(work_scale).load_cad(tcx)
    zoomable(viz.cad_frequency_heatmap(cached_image(str(tcx.cad_path)), mdl.labels, rates, names), key=key)
    st.caption("Each component coloured by missing rate + 0.5 × review rate across the inspections shown "
               "(display weighting only). Labels give the rate.")


def _certificate_panel():
    """Exportable quality certificate for the inspection shown (HTML for print, PDF)."""
    from src.certificate import certificate_data, certificate_html, certificate_pdf
    from src.history import image_sha256

    key = f"cert_{inspection_id}_{present_thr}_{absent_thr}_{pos_tol}_{dim_tol}"
    c1, c2, c3 = st.columns([1.1, 1, 1], gap="small")
    if c1.button("Prepare quality certificate", icon=":material/workspace_premium:", key="cert_prep"):
        hs = history_store()
        rec = hs.get(inspection_id)
        data = certificate_data(result, inspection_id, tcfg, record=rec,
                                events=hs.events(inspection_id) if rec else None,
                                image_sha256=image_sha256(real_img))
        ann = viz.annotate_real(real_img, result, scale)
        st.session_state[key] = (certificate_html(data, ann).encode("utf-8"), certificate_pdf(data, ann))
    if key in st.session_state:
        html_b, pdf_b = st.session_state[key]
        c2.download_button("Certificate (HTML, printable)", html_b, f"{inspection_id}_certificate.html", "text/html",
                           icon=":material/download:", key="cert_html")
        c3.download_button("Certificate (PDF)", pdf_b, f"{inspection_id}_certificate.pdf", "application/pdf",
                           icon=":material/picture_as_pdf:", key="cert_pdf")
    st.caption("The certificate states the grade exactly as computed (REVIEW / REJECT are never upgraded), lists every "
               "finding, the inputs with SHA-256 hashes, the configuration hash, metrology status and, if the "
               "inspection is recorded, its approval state and audit trail. Record first to include the trail.")


def page_history():
    from src.history import HistoryError

    md(page_header("History & approvals", "Recorded inspections, manual approvals, recurring defects and audit trail",
                   ["Records & system", "History & approvals"]))
    hs = history_store()
    allrows = hs.list(limit=5000)
    if not allrows:
        md(empty("No inspection has been recorded yet. Record one from the Overview page, or run "
                 "python main.py --operator NAME."))
        return
    pend = [r for r in allrows if r["approval"] == "PENDING"]
    problems = hs.verify_chain()
    md(kpi_strip([
        {"label": "Inspections", "value": len(allrows), "sub": f"{len({r['test_case'] for r in allrows})} assembly type(s)"},
        {"label": "Awaiting approval", "value": len(pend), "key": "uncertain" if pend else None},
        {"label": "REJECT grade", "value": sum(r["aqi_grade"] == "REJECT" for r in allrows),
         "key": "absent" if any(r["aqi_grade"] == "REJECT" for r in allrows) else None},
        {"label": "ACCEPT grade", "value": sum(r["aqi_grade"].startswith("ACCEPT") for r in allrows), "key": "present"},
        {"label": "Audit chain", "value": "intact" if not problems else f"{len(problems)} problem(s)",
         "key": "present" if not problems else "absent"},
        {"label": "Database", "value": f"schema v{hs.schema_version}", "sub": hs.path.name if hs.path else "external"},
    ]))
    if problems:
        md(note("Audit-trail integrity problems: " + "; ".join(f"{esc(p['inspection_id'])}: {esc(p['problem'])}"
                                                               for p in problems), "bad"))
    t1, t2, t3, t4 = st.tabs(["Inspections", "Approvals", "Recurring defects", "Compare runs"])
    with t1:
        f1, f2, f3 = st.columns(3, gap="small")
        fc = f1.selectbox("Test case", ["All"] + sorted({r["test_case"] for r in allrows}), key="h_case")
        fg = f2.selectbox("Grade", ["All"] + sorted({r["aqi_grade"] for r in allrows}), key="h_grade")
        fa = f3.selectbox("Approval", ["All", "PENDING", "APPROVED", "REJECTED", "NOT_REQUIRED"], key="h_appr")
        sel = [r for r in allrows if (fc == "All" or r["test_case"] == fc) and (fg == "All" or r["aqi_grade"] == fg)
               and (fa == "All" or r["approval"] == fa)]
        md(html_table(sel, [("inspection_id", "Inspection"), ("created_utc", "Recorded (UTC)"), ("test_case", "Case"),
                            ("real_image", "Photo"), ("aqi", "AQI"), ("aqi_grade", "Grade"), ("n_absent", "Missing"),
                            ("n_uncertain", "Review"), ("approval", "Approval"), ("operator", "Operator"),
                            ("station", "Station"), ("source", "Source")],
                      status_cols=["aqi_grade", "approval"], num_cols=["aqi", "n_absent", "n_uncertain"],
                      max_height=420))
        st.download_button("Download list (CSV)", hs.export_csv(sel), "inspection_history.csv", "text/csv",
                           icon=":material/download:", key="h_dl_list")
        pick = st.selectbox("Inspection record", [r["inspection_id"] for r in sel], key="h_pick") if sel else None
        if pick:
            rec = hs.get(pick)
            a, b = st.columns([1, 1.3], gap="small")
            with a:
                md(kv_table([("Inspection", pick), ("Recorded", rec["created_utc"]), ("Operator", rec["operator"]),
                             ("Station", rec["station"] or "—"), ("Source", rec["source"]),
                             ("Engine version", rec["engine_version"]),
                             ("Photo SHA-256", (rec["image_sha256"] or "—")[:16] + "…"),
                             ("Config SHA-256", rec["config_sha256"][:16] + "…"),
                             ("Grade / AQI", f"{rec['aqi_grade']} / {rec['aqi']}"),
                             ("Approval", rec["approval"]["state"])]))
                st.download_button("Download full record (JSON)", hs.export_report(pick), f"{pick}.json",
                                   "application/json", icon=":material/download:", key="h_dl_rec")
            with b:
                md(section("Audit trail", "hash-chained, append-only"))
                md(html_table([{**e, "hash": e["hash"][:12] + "…"} for e in hs.events(pick)],
                              [("seq", "#"), ("ts_utc", "Time (UTC)"), ("actor", "Actor"), ("action", "Action"),
                               ("comment", "Comment"), ("hash", "Hash")], num_cols=["seq"]))
            comps = [c for c in hs.components(pick) if c["status"] != "NOT_INSPECTABLE"]
            md(html_table(comps, [("stencil", "ID"), ("name", "Component"), ("status", "Status"), ("reason", "Reason"),
                                  ("position_dev_px", "E_p (px)"), ("dimension_dev_pct", "E_d (%)"),
                                  ("geometric_status", "Geometry")],
                          status_cols=["status", "geometric_status"], num_cols=["stencil"], max_height=320))
    with t2:
        if not pend:
            md(empty("No inspection is awaiting approval."))
        else:
            md(html_table(pend, [("inspection_id", "Inspection"), ("created_utc", "Recorded"), ("test_case", "Case"),
                                 ("real_image", "Photo"), ("aqi_grade", "Grade"), ("n_absent", "Missing"),
                                 ("n_uncertain", "Review"), ("operator", "Operator")],
                          status_cols=["aqi_grade"], num_cols=["n_absent", "n_uncertain"]))
        decided = [r for r in allrows if r["approval"] in ("PENDING", "APPROVED", "REJECTED")]
        if decided:
            with st.form("h_decide", clear_on_submit=True):
                md(section("Record a decision", "named person and comment required; every decision is audited"))
                c1, c2 = st.columns([1.3, 1], gap="small")
                iid = c1.selectbox("Inspection", [f"{r['inspection_id']} · {r['approval']}" for r in decided])
                dec = c2.selectbox("Decision", ["APPROVED", "REJECTED", "REOPENED", "COMMENT"])
                actor = st.text_input("Your name")
                com = st.text_area("Comment (reason, deviation permit, rework order …)", height=80)
                if st.form_submit_button("Record decision", icon=":material/gavel:"):
                    try:
                        e = hs.decide(iid.split(" · ")[0], actor, dec, com)
                        st.success(f"{dec} recorded (event {e['seq']}).")
                    except HistoryError as exc:
                        st.error(str(exc))
    with t3:
        freq = [r for r in hs.defect_frequency() if r["n_absent"] or r["n_review"] or r["n_geometric_warnings"]]
        md(section("Components most often missing or sent to review", f"over {len(allrows)} inspection(s)"))
        if freq:
            md(html_table(freq, [("test_case", "Case"), ("stencil", "ID"), ("name", "Component"),
                                 ("n_inspections", "Inspected"), ("n_absent", "Missing"), ("absent_rate", "Missing rate"),
                                 ("n_review", "Review"), ("review_rate", "Review rate"),
                                 ("n_geometric_warnings", "Geo. warnings")],
                          num_cols=["stencil", "n_inspections", "n_absent", "absent_rate", "n_review", "review_rate",
                                    "n_geometric_warnings"], max_height=420))
            st.download_button("Download defect statistics (CSV)", hs.export_csv(freq), "defect_frequency.csv",
                               "text/csv", icon=":material/download:", key="h_dl_freq")
            hcases = sorted({r["test_case"] for r in freq})
            hc = st.selectbox("Heatmap for assembly", hcases, key="h_heat_case")
            _defect_heatmap_on_cad(hc, {r["stencil"]: r["absent_rate"] + 0.5 * r["review_rate"]
                                        for r in freq if r["test_case"] == hc},
                                   {r["stencil"]: r["name"] for r in freq if r["test_case"] == hc}, key="h_heat")
        else:
            md(empty("No component has been missing or in review in the recorded inspections."))
    with t4:
        ids = [r["inspection_id"] for r in allrows]
        if len(ids) < 2:
            md(empty("Record at least two inspections to compare them."))
        else:
            c1, c2 = st.columns(2, gap="small")
            ia = c1.selectbox("Run A", ids, index=min(1, len(ids) - 1), key="h_cmp_a")
            ib = c2.selectbox("Run B", ids, index=0, key="h_cmp_b")
            diff = hs.compare(ia, ib)
            ch = [d for d in diff if d["changed"]]
            md(section("Differences", f"{len(ch)} component(s) changed status"))
            md(html_table(diff, [("stencil", "ID"), ("name", "Component"), ("status_a", "Status A"),
                                 ("status_b", "Status B"), ("position_dev_px_a", "E_p A"), ("position_dev_px_b", "E_p B"),
                                 ("position_change_px", "ΔE_p (px)")],
                          status_cols=["status_a", "status_b"],
                          num_cols=["stencil", "position_dev_px_a", "position_dev_px_b", "position_change_px"],
                          max_height=420))

# ============================================================================= BATCH
BATCH_UI_MAX = 6 if HOSTED else 20


def _save_uploads(files) -> list[Path]:
    """Copy uploaded photos to outputs/batch/_uploads/<stamp>/ (originals elsewhere are never touched)."""
    d = OUTPUT_ROOT / "batch" / "_uploads" / _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    d.mkdir(parents=True, exist_ok=True)
    out, seen = [], set()
    for f in files:
        name = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(f.name).name) or "photo.png"
        stem, k = Path(name).stem, 1
        while name.lower() in seen:
            name, k = f"{stem}_{k}{Path(f.name).suffix}", k + 1
        seen.add(name.lower())
        (d / name).write_bytes(f.getvalue())
        out.append(d / name)
    return out


def page_batch():
    from src.batch import record_batch, run_batch, save_batch

    md(page_header("Batch inspection", f"Many photographs of one assembly type against CAD reference "
                                       f"<b>{tc.cad_path.name}</b>", ["Inspection", case, "Batch"]))
    with st.container(key="panel_batch_input"):
        md(section("Photos", f"upload up to {BATCH_UI_MAX} photos and/or use the dataset photos of {esc(case)}"))
        c1, c2 = st.columns([1.6, 1], gap="small")
        ups = c1.file_uploader("Assembly photographs", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
                               accept_multiple_files=True, key="batch_upl")
        use_ds = c2.checkbox(f"Include the {len(tc.real_paths)} dataset photo(s) of {case}", value=not ups,
                             key="batch_ds")
        if HOSTED:
            workers = 1
            c2.caption("Hosted demo: photos are inspected one after another in a single process (memory limit "
                       "of the free hosting). Run locally for parallel workers and up to 100 photos.")
        else:
            workers = c2.select_slider("Parallel worker processes", options=[1, 2, 3, 4], value=2, key="batch_w",
                                       help="Each worker holds its own engine; more workers = more memory.")
        n = len(ups or []) + (len(tc.real_paths) if use_ds else 0)
        too_many = len(ups or []) > BATCH_UI_MAX
        if too_many:
            md(note(f"{len(ups)} photos uploaded; the dashboard batch limit is {BATCH_UI_MAX}. Use "
                    "<code>python main.py --batch FOLDER --case …</code> for larger batches (up to 100).", "bad"))
        st.caption(f"Every photo is inspected independently against {esc(case)} with the calibrated defaults at "
                   f"{int(work_scale * 100)} % resolution (the sidebar threshold sliders do not apply here). A photo "
                   "that cannot be inspected is listed as ERROR with its message; it is never dropped.")
        go = st.button(f"Inspect {n} photo(s)", icon=":material/play_arrow:", type="primary",
                       disabled=n == 0 or too_many, key="batch_go")
    if go:
        imgs = (_save_uploads(ups) if ups else []) + (list(tc.real_paths) if use_ds else [])
        bar = st.progress(0.0, text="Starting worker processes…")
        log_box = st.empty()
        lines: list[str] = []

        def _progress(k, total, it):
            sm = it.summary()
            lines.append(f"{k}/{total} · {it.name} · {sm['grade']} · {it.seconds:.0f} s"
                         + (f" · ERROR {it.error}" if it.error else ""))
            bar.progress(k / total, text=f"Inspected {k} of {total}")
            log_box.code("\n".join(lines[-8:]), language=None)

        lock = engine_lock() if HOSTED else None
        if lock:
            bar.progress(0.0, text="Waiting for the engine (another inspection may be running)…")
            lock.acquire()
        try:
            b = run_batch(Path(dataset), case, imgs, workers=workers, work_scale=work_scale, progress=_progress,
                          pipeline=get_pipeline(work_scale) if HOSTED else None)
        except Exception as exc:
            st.error(f"Batch failed: {type(exc).__name__}: {exc}")
            st.exception(exc)
            return
        finally:
            if lock:
                lock.release()
                _release_memory()
        bar.empty()
        log_box.empty()
        st.session_state["batch"] = b
        st.session_state.pop("batch_saved", None)
    b = st.session_state.get("batch")
    if b is None:
        md(empty("No batch has been run in this session yet."))
        return
    if b.test_case != case:
        md(note(f"The batch below was run against <b>{esc(b.test_case)}</b>; the sidebar now shows "
                f"{esc(case)}.", "warn"))
    agg, rows = b.aggregate(), b.rows()
    g = agg["grades"]
    md(kpi_strip([
        {"label": "Photos", "value": agg["photos"], "sub": f"{agg['inspected']} inspected · {agg['errors']} error(s)",
         "key": "absent" if agg["errors"] else None},
        {"label": "ACCEPT", "value": g.get("ACCEPT", 0) + g.get("ACCEPT WITH DEVIATIONS", 0),
         "sub": f"{g.get('ACCEPT WITH DEVIATIONS', 0)} with deviations", "key": "present"},
        {"label": "REVIEW", "value": g.get("REVIEW", 0), "key": "uncertain" if g.get("REVIEW") else None},
        {"label": "REJECT", "value": g.get("REJECT", 0), "sub": f"{agg['assemblies_with_missing_parts']} with "
         "missing parts", "key": "absent" if g.get("REJECT") else None},
        {"label": "Not assessable", "value": g.get("NOT ASSESSABLE", 0)},
        {"label": "Mean AQI", "value": fmt(agg["mean_aqi"], 1), "sub": "grade governs, not the mean"},
        {"label": "Throughput", "value": f"{agg['throughput_photos_per_min']} /min",
         "sub": f"{agg['wall_time_s']} s · {agg['workers']} worker(s)"},
    ]))
    md(note(f"Batch <b>{esc(b.batch_id)}</b> · {esc(b.started_utc)}. Each row is an independent inspection; a "
            "REJECT or REVIEW grade on any photo is never averaged away by the batch mean."))
    t1, t2, t3, t4 = st.tabs(["Summary", "Recurring defects", "Photo drill-down", "Record & export"])
    with t1:
        md(html_table(rows, [("photo", "Photo"), ("grade", "Grade"), ("aqi", "AQI"), ("missing", "Missing"),
                             ("missing_ids", "Missing IDs"), ("review", "Review"), ("review_ids", "Review IDs"),
                             ("geometric_warnings", "Geo. warn."), ("registration", "Registration"),
                             ("seconds", "Time (s)"), ("inspection_id", "Recorded as"), ("error", "Error")],
                      status_cols=["grade", "registration"],
                      num_cols=["aqi", "missing", "review", "geometric_warnings", "seconds"], max_height=520))
    with t2:
        freq = b.component_frequency()
        bad = [c for c in freq if c["missing"] or c["review"]]
        if not bad:
            md(empty("No component was missing or in review in this batch."))
        else:
            md(html_table(bad, [("stencil", "ID"), ("name", "Component"), ("inspected", "Inspected"),
                                ("missing", "Missing"), ("missing_rate", "Missing rate"), ("review", "Review"),
                                ("review_rate", "Review rate")],
                          num_cols=["stencil", "inspected", "missing", "missing_rate", "review", "review_rate"],
                          max_height=360))
        if freq:
            _defect_heatmap_on_cad(b.test_case, {c["stencil"]: c["missing_rate"] + 0.5 * c["review_rate"]
                                                 for c in freq}, {c["stencil"]: c["name"] for c in freq},
                                   key="batch_heat")
    with t3:
        ok = [it for it in b.items if it.result is not None]
        errs = [it for it in b.items if it.result is None]
        for it in errs:
            md(note(f"<b>{esc(it.name)}</b>: {esc(it.error)}", "bad"))
        if ok:
            pick = st.selectbox("Photo", [it.name for it in ok], key="batch_pick")
            it = next(i for i in ok if i.name == pick)
            r = it.result
            q = assembly_quality(r)
            a, c = st.columns([1.5, 1], gap="small")
            with a:
                zoomable(viz.annotate_real(load_color(Path(it.path)), r, r.registration.work_scale), height=520,
                         key="batch_ann")
            with c:
                md(kv_table([("Grade", q.grade), ("AQI", fmt(q.aqi, 1)), ("Gate", q.gate),
                             ("Registration", f"{r.registration.status.value} · {r.registration.edge_score:.3f}"),
                             ("Overall", r.overall_status), ("Time", f"{it.seconds:.1f} s")]))
                exc_rows = [{"stencil": cr.component.stencil, "name": cr.component.name,
                             "status": cr.verdict.status.value, "reason": cr.verdict.reason.value}
                            for cr in r.components if cr.component.inspectable
                            and cr.verdict.status.value in ("ABSENT", "UNCERTAIN")]
                exc_rows.sort(key=lambda x: (x["status"] != "ABSENT", x["stencil"]))
                if exc_rows:
                    md(html_table(exc_rows, [("stencil", "ID"), ("name", "Component"), ("status", "Status"),
                                             ("reason", "Reason")], status_cols=["status"], num_cols=["stencil"],
                                  max_height=300))
                else:
                    md(empty("Every inspectable component is PRESENT."))
    with t4:
        hs = history_store()
        c1, c2, c3 = st.columns([1.2, 1, 0.8], gap="small")
        op = c1.text_input("Operator (required)", key="batch_op")
        stn = c2.text_input("Station / line", key="batch_stn")
        c3.write("")
        n_new = sum(1 for it in b.items if it.result is not None and it.inspection_id is None)
        if c3.button(f"Record {n_new} inspection(s)", icon=":material/save:", disabled=not op.strip() or not n_new,
                     key="batch_rec"):
            record_batch(b, hs, op.strip(), stn.strip() or None)
            st.session_state.pop("batch_saved", None)
            st.success(f"Recorded {n_new} inspection(s) as source batch:{b.batch_id}. Pending approvals appear on "
                       "the History & approvals page.")
        if non_default and work_scale != 0.5:
            st.caption("Processing resolution differs from the calibrated default (50 %).")
        if st.button("Write batch outputs (summary, certificates, heatmap)", icon=":material/folder_zip:",
                     key="batch_save"):
            import io
            import zipfile

            d = save_batch(b, OUTPUT_ROOT, Path(dataset))
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
                for f in sorted(d.rglob("*")):
                    if f.is_file():
                        z.write(f, f.relative_to(d.parent))
            st.session_state["batch_saved"] = (str(d), buf.getvalue())
        if "batch_saved" in st.session_state:
            d, zb = st.session_state["batch_saved"]
            st.caption(f"Written to {d}")
            st.download_button("Download batch package (ZIP)", zb, f"{b.batch_id}.zip", "application/zip",
                               icon=":material/download:", key="batch_zip")
        csv_rows = b.rows()
        st.download_button("Download summary (CSV)", pd.DataFrame(csv_rows).to_csv(index=False).encode("utf-8"),
                           f"{b.batch_id}_summary.csv", "text/csv", icon=":material/download:", key="batch_csv")
        st.caption("Record first if the certificates should carry the inspection IDs and audit trail.")


# ============================================================================= PAGE 6 - ABOUT
def _architecture_table() -> list[dict] | None:
    """The implemented-vs-proposed table from docs/architecture.md (single source of truth)."""
    p = ROOT / "docs" / "architecture.md"
    if not p.exists():
        return None
    txt = p.read_text(encoding="utf-8")
    m = re.search(r"## 9\. Implemented vs proposed.*?\n\n(\|.*?)(?:\n\n|\Z)", txt, re.S)
    if not m:
        return None
    lines = [l for l in m.group(1).splitlines() if l.startswith("|") and not set(l) <= set("|-: ")]
    head = [c.strip() for c in lines[0].strip("|").split("|")]
    return [dict(zip(head, [c.strip() for c in l.strip("|").split("|")])) for l in lines[1:]]


def page_about():
    md(page_header("About / Architecture", "Processing pipeline, decision method, production architecture and limits",
                   ["Records & system", "About"]))
    a, b = st.columns([1.6, 1], gap="small")
    with a, st.container(key="panel_pipeline"):
        md(section("Processing pipeline (prototype)"))
        st.graphviz_chart("""
digraph G { rankdir=LR; bgcolor="transparent"; nodesep=0.25; ranksep=0.35;
 node [shape=box style="rounded,filled" fillcolor="#ffffff" fontcolor="#1f2933" color="#1f5fa8" penwidth=1.1
       fontname="Segoe UI" fontsize=10]; edge [color="#8a94a3" arrowsize=0.6];
 json [label="JSON\\nstencil map" fillcolor="#f3f4f6" color="#8a94a3"]; mask [label="Mask BMP\\n(R-channel stencil)" fillcolor="#f3f4f6" color="#8a94a3"];
 cad [label="CAD render\\nFG_*" fillcolor="#f3f4f6" color="#8a94a3"]; real [label="Photograph\\nBG_*" fillcolor="#f3f4f6" color="#8a94a3"];
 ext [label="A  Component extraction\\nvisible / fringe / empty"]; pre [label="B  Preprocessing\\nCLAHE, flat-field, edges"];
 reg [label="C  Registration\\nchamfer edge model\\n+ SIFT/RANSAC, piecewise"];
 det [label="D  Detection\\noriented chamfer search\\nsize measurement"]; ver [label="E  Verification\\nPRESENT / ABSENT / UNCERTAIN"];
 geo [label="G  Geometry\\nE_p, E_d"]; cnt [label="F  Counting"]; out [label="H/I  Visuals, reports,\\ndashboard" fillcolor="#e8f0fa"];
 json -> ext; mask -> ext; cad -> pre; real -> pre; ext -> reg; pre -> reg; reg -> det; ext -> det; det -> ver;
 ver -> geo; ver -> cnt; geo -> out; cnt -> out; }""", width="stretch")
    with b, st.container(key="panel_sysinfo"):
        md(section("System information"))
        md(kv_table([
            ("Application", f"InspectAI {VERSION}"),
            ("Engine", "src/ (CAD extraction, registration, detection, verification, geometry)"),
            ("Dataset", f"{DATASET_ROOT.name} · {len(cases)} test cases · {sum(len(v) for v in cases.values())} photographs"),
            ("Calibration set", "TestCase1/BG_00 + synthetic removals (frozen)"),
            ("PRESENT threshold", f"{VerificationConfig().present_threshold:.2f} (calibrated default)"),
            ("ABSENT threshold", f"{VerificationConfig().absent_threshold:.2f} (calibrated default)"),
            ("Default tolerances", f"{ToleranceConfig().position_tol_px:g} px · {ToleranceConfig().dimension_tol_pct:g} %"),
            ("Units", "registered pixels / percent (no camera calibration)"),
        ]))

    with st.container(key="panel_method"):
        md(section("How a verdict is produced"))
        st.markdown("""
1. **Registration** maps the CAD frame to the photograph. Rendered and photographed appearance differ too much for
   local descriptors (SIFT finds matches but fewer than 10 geometric inliers on this data), so the primary model is
   **chamfer edge registration**: CAD component boundaries are aligned to photo edges (multi-start similarity search,
   coarse-to-fine refinement, homography polish). Every candidate, including SIFT/RANSAC models and the identity
   hypothesis, is scored by the same chance-corrected *edge-alignment score*; the best wins.
2. **Detection** warps the photo into the CAD frame and, for each visible component, searches nearby placements (and
   spin angle for face-on hex heads) for the one whose **oriented** CAD boundary is best supported by photo edges.
3. **Evidence** at the located placement: oriented edge support, contour angular completeness (and the longest
   unsupported arc), the size measured over 0.70–1.40×, and for hexagonal heads the support of a clearance-hole-size
   round edge and a hexagon-vs-round model comparison. Correlation, colour contrast,
   texture and family colour consistency are reported for diagnosis only (they did not separate present from missing
   parts on the labelled data).
4. **Hierarchical decision** (non-compensatory): every consistency stage is normalised to 0–1 and
   S = min(edge, contour, edge vs peers, contour vs peers). PRESENT needs S ≥ threshold, so one weak stage cannot be
   outvoted. A clear outline only at another size is a *wrong-size candidate* (REVIEW); ABSENT needs every geometric
   cue weak and a RELIABLE registration; one contiguous unsupported arc is reported as *probable occlusion*
   (REVIEW). Three further stages (size consistency, inner opening, hexagon vs round) are implemented but
   **disabled**: none separated present heads from synthetic empty openings on the calibration photo, so empty
   openings close to head size can still be passed as PRESENT (see Limitations).
5. **Calibration**: floors and references were derived from the calibration set only (`python main.py --calibrate`):
   TestCase1 `BG_00.png`, synthetic stack removals and synthetic empty openings from it. TestCase1's edited
   photographs and all of TestCase2 are held out (Reports page). The min-over-stages score and the optional stages
   were designed after the held-out failures had been inspected, so held-out results are no longer fully
   independent.
""")

    a, b = st.columns([1.25, 1], gap="small")
    with a, st.container(key="panel_arch"):
        md(section("Production architecture (Problem Statement 2)", "docs/architecture.md"))
        arch = _architecture_table()
        if arch:
            cols = list(arch[0].keys())
            impl = cols[1]
            for r in arch:
                v = r[impl]
                state = "Implemented" if v.startswith("✅") else "Not implemented" if v.startswith("❌") else ""
                r["State"] = state
                r[impl] = v.lstrip("✅❌ ").strip("() ") or "—"
            md(html_table(arch, [(cols[0], cols[0]), ("State", "Prototype"), (impl, "Prototype scope"),
                                 (cols[2], cols[2])], status_cols=["State"]))
        else:
            md(empty("docs/architecture.md not found."))
    with b, st.container(key="panel_limits"):
        md(section("Known limitations", "docs/limitations.md"))
        st.markdown("""
- **Single uncalibrated view**: measurements are in registered pixels, not millimetres.
- **Hidden parts** (nuts behind plates etc.) cannot be inspected from one view; they are reported as such.
- **Known held-out misses** (frozen calibration): the scribbled bolt head 25 in TestCase1 `BG_00_TestImage3.png`
  is reported PRESENT, because most of its silhouette survives the marks; the empty bolt hole 30 in TestCase2 is
  reported PRESENT, because the round hole and boss partly fit the CAD hexagon (hole 31 goes to review as a
  wrong-size candidate). Separating a hexagonal head from a round hole needs a corner or straight-edge cue.
- **Real parts larger than CAD** (TestCase2 M8 heads) are matched on their inner face; their size is not measured
  correctly.
- **Extra objects** that are not in the CAD are not reported; inspection is CAD-driven.
- **Small calibration set**: one baseline photo plus synthetic removals; re-validate on production data.
""")
    with st.expander("Effective configuration (this run)"):
        st.json(result.config, expanded=False)


# ============================================================================= SHELL
pg = st.navigation(_pages(), position="sidebar")

dataset = str(DATASET_ROOT)
try:
    cases = list_cases(dataset)
except Exception as exc:  # surfaced, never swallowed
    st.error(f"Could not load dataset at {dataset}: {exc}")
    st.stop()

with st.sidebar:
    md('<div class="ia-side-sec">Inspection input</div>')
    case = st.selectbox("Test case", list(cases), key="case")
    image = st.selectbox("Physical photograph", cases[case], key=f"image_{case}")

    dv, dt = VerificationConfig(), ToleranceConfig()
    with st.expander("Processing & decision settings", icon=":material/tune:"):
        work_scale = st.select_slider("Processing resolution", options=[0.35, 0.5] if HOSTED else [0.35, 0.5, 0.75],
                                      value=0.5,
                                      format_func=lambda s: f"{int(s * 100)} % of original", key="work_scale",
                                      help="Higher = finer but slower. Originals are never modified.")
        present_thr = st.slider("PRESENT if evidence ≥", 0.30, 0.95, dv.present_threshold, 0.01, key="thr_p")
        absent_thr = st.slider("ABSENT if strongest cue ≤", 0.05, float(present_thr),
                               min(dv.absent_threshold, present_thr), 0.01, key="thr_a",
                               help="ABSENT needs every normalised geometric cue at or below this value.")
        pos_tol = st.number_input("Position tolerance (registered px)", 1.0, 500.0, dt.position_tol_px, 1.0,
                                  key="tol_p")
        dim_tol = st.number_input("Dimension tolerance (%)", 0.5, 100.0, dt.dimension_tol_pct, 0.5, key="tol_d")
        st.caption(f"Calibrated defaults: PRESENT ≥ {dv.present_threshold:.2f}, ABSENT ≤ {dv.absent_threshold:.2f}. "
                   "Changing them re-evaluates cached detections for exploration only; the frozen calibration "
                   "and saved reports are not affected.")

    preview = load_case_preview(dataset, case)
    tc = discover_dataset(Path(dataset))[case]
    with st.expander("Manual 4-point alignment", icon=":material/control_camera:"):
        st.caption("Fallback if automatic registration is FAILED / DEGRADED. Enter four corresponding points "
                   "(original pixels) in the CAD image and in the photograph.")
        cad_shape = cached_image(str(tc.cad_path)).shape
        defaults = [(0.25, 0.25), (0.75, 0.25), (0.75, 0.75), (0.25, 0.75)]
        pts_c, pts_r = [], []
        for i, (fx, fy) in enumerate(defaults):
            c1, c2, c3, c4 = st.columns(4)
            cx = c1.number_input(f"CAD x{i + 1}", value=float(int(fx * cad_shape[1])), key=f"cx{i}")
            cy = c2.number_input(f"CAD y{i + 1}", value=float(int(fy * cad_shape[0])), key=f"cy{i}")
            rx = c3.number_input(f"Real x{i + 1}", value=float(int(fx * cad_shape[1])), key=f"rx{i}")
            ry = c4.number_input(f"Real y{i + 1}", value=float(int(fy * cad_shape[0])), key=f"ry{i}")
            pts_c.append((cx, cy))
            pts_r.append((rx, ry))
        use_manual = st.checkbox("Include manual alignment as a registration candidate", key="use_manual")
    manual_key = ""
    if use_manual:
        try:
            manual_key = json.dumps(homography_from_points(np.array(pts_c), np.array(pts_r)).round(8).tolist())
        except ValueError as exc:
            st.error(f"Manual alignment rejected: {exc}")

# ----------------------------------------------------------------------------- run the engine
with st.spinner(f"Inspecting {image}: registration, detection and verification…"):
    try:
        base_result = run_inspection(dataset, case, image, work_scale, manual_key)
    except Exception as exc:
        st.error(f"Inspection failed: {type(exc).__name__}: {exc}")
        st.exception(exc)
        st.stop()

pipe = get_pipeline(work_scale)
model = pipe.load_cad(tc)
vcfg = VerificationConfig(present_threshold=present_thr, absent_threshold=absent_thr)
tcfg = ToleranceConfig(position_tol_px=pos_tol, dimension_tol_pct=dim_tol)
result = reverify(base_result, vcfg, tcfg, pipe.cfg)
counts = result.counts()
rows = pd.DataFrame(result.rows)
reg = result.registration
cad_img = cached_image(str(tc.cad_path))
real_img = cached_image(str(next(p for p in tc.real_paths if p.name == image)))
scale = reg.work_scale

ts = _dt.datetime.fromisoformat(result.timestamp)
executed = ts.strftime("%Y-%m-%d %H:%M:%S UTC")
inspection_id = f"INS-{ts:%Y%m%d-%H%M%S}-{case_code(case)}"
reg_ok = reg.status.value == "RELIABLE"
non_default = (abs(present_thr - dv.present_threshold) > 1e-9 or abs(absent_thr - dv.absent_threshold) > 1e-9
               or pos_tol != dt.position_tol_px or dim_tol != dt.dimension_tol_pct or work_scale != 0.5
               or bool(manual_key))

md(topbar([
    ("Inspection ID", inspection_id, True),
    ("Test case", case, False),
    ("Photograph", image, False),
    ("Registration", f"{reg.status.value} · {reg.edge_score:.3f}", False),
    ("Processing", f"Completed · {result.timings['total']:.1f} s", False),
    ("Executed", executed, False),
    ("Version", VERSION, True),
], result.overall_status))

if not reg_ok:
    md(note(f"Registration is <b>{reg.status.value}</b> (edge alignment {reg.edge_score:.3f}). ABSENT verdicts are "
            "suppressed; consider the manual 4-point alignment in the sidebar.", "warn"))
if non_default:
    md(note("Settings differ from the calibrated defaults. Results on screen are exploratory and do not "
            "correspond to the saved reports.", "warn"))
for w in result.warnings:
    md(note(f"Dataset note: {w}"))

with st.sidebar:
    md(side_footer([
        ("Engine", f"ready · last run {result.timings['total']:.1f} s", "present"),
        ("Registration", reg.status.value, "present" if reg_ok else "uncertain"),
        ("Calibration", "frozen (TestCase1/BG_00)", None),
        ("Dataset", f"{DATASET_ROOT.name} · {len(cases)} cases", None),
        ("Version", f"InspectAI {VERSION}", None),
    ]))

pg.run()

md(footer([
    ("InspectAI", VERSION),
    ("Run", inspection_id),
    ("Engine", f"registration {reg.method} · {len(result.components)} JSON components"),
    ("Dataset", f"{DATASET_ROOT.name} / {case}"),
    ("Units", "registered px · %"),
]))
