"""Exportable inspection certificate (HTML and PDF).

A certificate states exactly what the automated inspection found for one
photograph and on what basis: inputs with hashes, engine version and
configuration hash, registration, grade and AQI with the gate that set them,
every critical / major / minor finding, the complete component table, the
annotated photograph, metrology status, the approval state and audit trail
(when the inspection is recorded in the history), and the limits of the
method. It never upgrades a result: a REVIEW or REJECT grade is printed as
such, and an automated ACCEPT is labelled as automated.
"""

from __future__ import annotations

import base64
import hashlib
import html
import io
import json
from datetime import datetime, timezone

import cv2
import numpy as np

from . import __version__
from .quality_index import assembly_quality

LIMITS = [
    "Automated 2D inspection of one photograph against the CAD reference; parts hidden in this view are listed "
    "as not inspectable and are not verified.",
    "Positions and sizes are in registered image pixels unless a reference calibration is listed under "
    "Metrology; millimetre values are given only with their expanded uncertainty (k = 2).",
    "REVIEW and REJECT grades require a documented decision by an authorised person before release.",
    "Evaluation on the supplied dataset is small (see the evaluation report); the result is decision support, "
    "not a substitute for the product's release procedure.",
]


def _png_b64(img_bgr: np.ndarray, max_w: int = 1400) -> str:
    h, w = img_bgr.shape[:2]
    if w > max_w:
        img_bgr = cv2.resize(img_bgr, (max_w, int(h * max_w / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", img_bgr)
    return base64.b64encode(buf.tobytes()).decode()


def certificate_data(result, inspection_id: str, tol=None, record: dict | None = None,
                     events: list[dict] | None = None, image_sha256: str | None = None) -> dict:
    from .report_generator import result_tolerance

    tol = tol or result_tolerance(result)
    q = assembly_quality(result, tol)
    rows = [r for r, cr in zip(result.rows, result.components) if cr.component.inspectable]
    cfg_hash = hashlib.sha256(json.dumps(result.config, sort_keys=True, default=str).encode()).hexdigest()
    return {
        "certificate_no": inspection_id,
        "issued_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inspected_utc": result.timestamp,
        "engine_version": __version__,
        "config_sha256": cfg_hash,
        "inputs": {"test_case": result.test_case, "photo": result.real_file, "cad": result.cad_file,
                   "mask": result.mask_file, "json": result.json_file,
                   "photo_sha256": image_sha256 or (record or {}).get("image_sha256")},
        "registration": {"status": result.registration.status.value, "method": result.registration.method,
                         "edge_score": round(float(result.registration.edge_score), 4),
                         "reliability": round(float(result.registration.reliability), 3)},
        "grade": q.grade, "aqi": q.aqi, "aqi_raw": q.aqi_raw, "gate": q.gate, "sub_indices": q.sub_indices,
        "counts": q.counts,
        "findings": [f.__dict__ for f in q.findings],
        "components": [{k: r[k] for k in ("component_id", "component_name", "detection_status", "reason",
                                          "position_dev_px", "dimension_dev_pct", "geometric_status",
                                          "position_dev_mm", "position_U_mm", "dimension_dev_mm", "dimension_U_mm")}
                       for r in rows],
        "tolerances": {"position_px": tol.position_tol_px, "dimension_pct": tol.dimension_tol_pct,
                       "position_mm": tol.position_tol_mm, "dimension_mm": tol.dimension_tol_mm},
        "metrology": result.metrology,
        "approval": (record or {}).get("approval") or {"state": "NOT RECORDED"},
        "audit_trail": events or [],
        "limits": LIMITS,
    }


def _e(x) -> str:
    return html.escape("—" if x is None else str(x))


def certificate_html(data: dict, annotated_bgr: np.ndarray | None = None) -> str:
    g = data["grade"]
    col = {"ACCEPT": "#1e7d46", "ACCEPT WITH DEVIATIONS": "#b26a00", "REVIEW": "#b26a00",
           "REJECT": "#c0392b"}.get(g, "#5b6573")
    automated = data["approval"]["state"] in ("NOT RECORDED", "NOT_REQUIRED", "PENDING")
    appr = data["approval"]
    find_rows = "".join(f"<tr><td class='sev {f['severity'].lower()}'>{_e(f['severity'])}</td><td>{_e(f['stencil'])}</td>"
                        f"<td>{_e(f['name'])}</td><td>{_e(f['finding'])}</td></tr>" for f in data["findings"]) \
        or "<tr><td colspan='4'>No findings.</td></tr>"
    mm = data["metrology"].get("calibrated")
    comp_rows = "".join(
        f"<tr><td>{_e(c['component_id'])}</td><td>{_e(c['component_name'])}</td><td>{_e(c['detection_status'])}</td>"
        f"<td>{_e(c['position_dev_px'])}</td><td>{_e(c['dimension_dev_pct'])}</td><td>{_e(c['geometric_status'])}</td>"
        + (f"<td>{_e(c['position_dev_mm'])} ± {_e(c['position_U_mm'])}</td>"
           f"<td>{_e(c['dimension_dev_mm'])} ± {_e(c['dimension_U_mm'])}</td>" if mm else "")
        + "</tr>" for c in data["components"])
    audit = "".join(f"<tr><td>{_e(e['seq'])}</td><td>{_e(e['ts_utc'])}</td><td>{_e(e['actor'])}</td>"
                    f"<td>{_e(e['action'])}</td><td>{_e(e['comment'])}</td><td class='mono'>{_e(e['hash'][:16])}…</td></tr>"
                    for e in data["audit_trail"]) or "<tr><td colspan='6'>Not recorded in the inspection history.</td></tr>"
    img = (f"<img alt='annotated photograph' src='data:image/png;base64,{_png_b64(annotated_bgr)}'>"
           if annotated_bgr is not None else "")
    si = data["sub_indices"]
    sub = " · ".join(f"{k} {'—' if v is None else f'{v:.3f}'}" for k, v in si.items())
    i = data["inputs"]
    metro = (f"Calibrated: {_e(data['metrology'].get('method'))}, {_e(data['metrology'].get('n_reference_points'))} "
             f"reference points, fit RMS {_e(data['metrology'].get('fit_rms_mm'))} mm; source: "
             f"{_e(data['metrology'].get('source'))}" if mm else
             "Not calibrated: values in registered image pixels; no millimetre claims.")
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>Inspection certificate {_e(data['certificate_no'])}</title>
<style>
body{{font-family:Inter,'Segoe UI',Roboto,Arial,sans-serif;color:#1f2933;margin:28px auto;max-width:960px;font-size:12.5px}}
h1{{font-size:18px;margin:0;color:#14273e}} h2{{font-size:12px;text-transform:uppercase;letter-spacing:.06em;color:#14273e;
border-bottom:1px solid #d5dae1;padding-bottom:3px;margin:18px 0 6px}}
.head{{display:flex;justify-content:space-between;align-items:flex-start;border-bottom:2px solid #14273e;padding-bottom:8px}}
.grade{{border:2px solid {col};color:{col};font-weight:700;font-size:16px;padding:6px 12px;border-radius:4px;text-align:center}}
.grade small{{display:block;font-weight:500;font-size:11px;color:#5b6573}}
table{{border-collapse:collapse;width:100%}} td,th{{border:1px solid #e3e7ec;padding:3px 6px;text-align:left;vertical-align:top}}
th{{background:#eef1f5;font-weight:600}} .kv td:first-child{{width:28%;color:#5b6573}}
.sev.critical{{color:#c0392b;font-weight:700}} .sev.major{{color:#b26a00;font-weight:700}} .sev.minor{{color:#b26a00}}
.mono{{font-family:Consolas,monospace;font-size:11px}} img{{width:100%;border:1px solid #d5dae1;margin-top:6px}}
.note{{background:#fffaf2;border-left:3px solid #b26a00;padding:6px 10px;margin:8px 0}}
.sign td{{height:46px}} @media print{{body{{margin:10mm}} h2{{break-after:avoid}} img{{break-inside:avoid}}}}
</style></head><body>
<div class="head"><div><h1>InspectAI — Assembly Inspection Certificate</h1>
<div>Certificate no. <b>{_e(data['certificate_no'])}</b> · issued {_e(data['issued_utc'])} · engine {_e(data['engine_version'])}</div></div>
<div class="grade">{_e(g)}<small>AQI {_e(data['aqi'])} / 100</small></div></div>
{"<div class='note'><b>Automated result.</b> " + ("A documented decision is required before release." if g not in ("ACCEPT", "ACCEPT WITH DEVIATIONS") else "No manual decision recorded.") + "</div>" if automated else ""}
<h2>Result</h2><table class="kv">
<tr><td>Grade / gate</td><td><b>{_e(g)}</b> — {_e(data['gate'])}</td></tr>
<tr><td>Assembly Quality Index</td><td>{_e(data['aqi'])} (raw {_e(data['aqi_raw'])}); {_e(sub)}</td></tr>
<tr><td>Components</td><td>{_e(data['counts']['inspectable'])} inspectable: {_e(data['counts']['present'])} present,
{_e(data['counts']['absent'])} missing, {_e(data['counts']['uncertain'])} in review, {_e(data['counts']['geometric_warnings'])}
geometric warning(s); {_e(data['counts']['not_inspectable'])} not inspectable in this view</td></tr>
<tr><td>Approval</td><td>{_e(appr.get('state'))}{(' by ' + _e(appr.get('by')) + ' at ' + _e(appr.get('at')) + ': ' + _e(appr.get('comment'))) if appr.get('by') else ''}</td></tr>
</table>
<h2>Findings</h2><table><tr><th>Severity</th><th>ID</th><th>Component</th><th>Finding</th></tr>{find_rows}</table>
<h2>Inputs and traceability</h2><table class="kv">
<tr><td>Test case / photograph</td><td>{_e(i['test_case'])} / {_e(i['photo'])}</td></tr>
<tr><td>Photo SHA-256</td><td class="mono">{_e(i['photo_sha256'])}</td></tr>
<tr><td>CAD / mask / JSON</td><td>{_e(i['cad'])} / {_e(i['mask'])} / {_e(i['json'])}</td></tr>
<tr><td>Inspected (UTC)</td><td>{_e(data['inspected_utc'])}</td></tr>
<tr><td>Configuration SHA-256</td><td class="mono">{_e(data['config_sha256'])}</td></tr>
<tr><td>Registration</td><td>{_e(data['registration']['status'])} via {_e(data['registration']['method'])}
(edge alignment {_e(data['registration']['edge_score'])}, reliability {_e(data['registration']['reliability'])})</td></tr>
<tr><td>Tolerances</td><td>position {_e(data['tolerances']['position_px'])} px, dimension {_e(data['tolerances']['dimension_pct'])} %
{('; position ' + _e(data['tolerances']['position_mm']) + ' mm, dimension ' + _e(data['tolerances']['dimension_mm']) + ' mm') if mm else ''}</td></tr>
<tr><td>Metrology</td><td>{metro}</td></tr></table>
<h2>Component results</h2><table><tr><th>ID</th><th>Component</th><th>Status</th><th>E_p (px)</th><th>E_d (%)</th><th>Geometry</th>
{"<th>E_p (mm, ±U)</th><th>ΔD (mm, ±U)</th>" if mm else ""}</tr>{comp_rows}</table>
<h2>Annotated photograph</h2>{img}
<h2>Audit trail</h2><table><tr><th>#</th><th>Time (UTC)</th><th>Actor</th><th>Action</th><th>Comment</th><th>Hash</th></tr>{audit}</table>
<h2>Limits of this result</h2><ul>{"".join(f"<li>{_e(x)}</li>" for x in data['limits'])}</ul>
<h2>Release</h2><table class="sign"><tr><th>Inspected by</th><th>Released by</th><th>Date</th></tr><tr><td></td><td></td><td></td></tr></table>
</body></html>"""


def certificate_pdf(data: dict, annotated_bgr: np.ndarray | None = None) -> bytes:
    """A two-page A4 PDF of the same content (matplotlib; no extra dependency)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    buf = io.BytesIO()
    A4 = (8.27, 11.69)
    with PdfPages(buf) as pdf:
        fig = plt.figure(figsize=A4)
        fig.text(0.07, 0.955, "InspectAI — Assembly Inspection Certificate", fontsize=14, weight="bold", color="#14273e")
        fig.text(0.07, 0.935, f"Certificate no. {data['certificate_no']} · issued {data['issued_utc']} · "
                              f"engine {data['engine_version']}", fontsize=8, color="#5b6573")
        col = {"ACCEPT": "#1e7d46", "REJECT": "#c0392b"}.get(data["grade"], "#b26a00")
        fig.text(0.93, 0.95, f"{data['grade']}\nAQI {data['aqi']} / 100", ha="right", va="top", fontsize=12,
                 weight="bold", color=col)
        c = data["counts"]
        i = data["inputs"]
        lines = [
            ("Gate", data["gate"]),
            ("Components", f"{c['inspectable']} inspectable: {c['present']} present, {c['absent']} missing, "
                           f"{c['uncertain']} review, {c['geometric_warnings']} geometric warning(s)"),
            ("Approval", data["approval"].get("state")),
            ("Test case / photo", f"{i['test_case']} / {i['photo']}"),
            ("Photo SHA-256", (i["photo_sha256"] or "—")),
            ("Config SHA-256", data["config_sha256"]),
            ("Registration", f"{data['registration']['status']} ({data['registration']['method']}, "
                             f"reliability {data['registration']['reliability']})"),
            ("Metrology", "calibrated" if data["metrology"].get("calibrated") else
             "not calibrated: pixels only, no millimetre claims"),
        ]
        y = 0.9
        for k, v in lines:
            fig.text(0.07, y, k, fontsize=8, color="#5b6573")
            fig.text(0.27, y, str(v)[:110], fontsize=8, family="monospace" if "SHA" in k else None)
            y -= 0.018
        y -= 0.01
        fig.text(0.07, y, "Findings", fontsize=10, weight="bold", color="#14273e")
        y -= 0.02
        for f in data["findings"][:22] or [{"severity": "", "stencil": "", "name": "No findings.", "finding": ""}]:
            fig.text(0.07, y, f"{f['severity']:9s} {str(f['stencil']):>4s}  {str(f['name'])[:30]:30s}  {str(f['finding'])[:70]}",
                     fontsize=7, family="monospace",
                     color="#c0392b" if f["severity"] == "CRITICAL" else "#1f2933")
            y -= 0.015
        if annotated_bgr is not None:
            ax = fig.add_axes([0.07, 0.05, 0.86, max(0.1, y - 0.08)])
            ax.imshow(cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB))
            ax.axis("off")
        pdf.savefig(fig)
        plt.close(fig)
        fig = plt.figure(figsize=A4)
        fig.text(0.07, 0.955, f"Component results — {data['certificate_no']}", fontsize=11, weight="bold",
                 color="#14273e")
        y = 0.93
        fig.text(0.07, y, f"{'ID':>4s}  {'Component':30s} {'Status':10s} {'E_p px':>8s} {'E_d %':>7s}  Geometry",
                 fontsize=7, family="monospace", weight="bold")
        y -= 0.014
        for r in data["components"][:48]:
            fig.text(0.07, y, f"{str(r['component_id']):>4s}  {str(r['component_name'])[:30]:30s} "
                              f"{str(r['detection_status']):10s} {str(r['position_dev_px'] or '—'):>8s} "
                              f"{str(r['dimension_dev_pct'] or '—'):>7s}  {r['geometric_status']}",
                     fontsize=7, family="monospace")
            y -= 0.0135
        y -= 0.01
        fig.text(0.07, y, "Audit trail", fontsize=10, weight="bold", color="#14273e")
        y -= 0.016
        for e in data["audit_trail"][:12] or [{"seq": "", "ts_utc": "", "actor": "", "action": "Not recorded", "comment": ""}]:
            fig.text(0.07, y, f"{e['seq']} {e['ts_utc']} {e['actor']} {e['action']}: {str(e['comment'] or '')[:70]}",
                     fontsize=7, family="monospace")
            y -= 0.014
        y -= 0.01
        fig.text(0.07, y, "Limits of this result", fontsize=10, weight="bold", color="#14273e")
        y -= 0.016
        import textwrap

        for lim in data["limits"]:
            for ln in textwrap.wrap(lim, 120):
                fig.text(0.07, y, ln, fontsize=7)
                y -= 0.013
            y -= 0.004
        fig.text(0.07, 0.06, "Inspected by: ____________________   Released by: ____________________   "
                             "Date: ____________", fontsize=8)
        pdf.savefig(fig)
        plt.close(fig)
    return buf.getvalue()
