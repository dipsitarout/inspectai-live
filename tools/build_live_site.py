"""Build the static live dashboard (site/index.html).

Runs the real Python pipeline on every supplied photograph and exports, per
inspectable component, the measured evidence and its outlines in photo
coordinates. The browser then re-runs only the *decision* layer (verification,
geometric tolerance check, Assembly Quality Index) as a JavaScript port
(site/engine.js) whenever a threshold or tolerance changes. Image analysis is
not repeated in the browser.

Parity: the same decisions are computed here in Python over a grid of
settings and written to outputs/site_parity.json; tools/check_site_parity.js
checks the JavaScript port reproduces them exactly.

    python tools/build_live_site.py
    node tools/check_site_parity.js
"""

from __future__ import annotations

import base64
import itertools
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from datetime import datetime
from dataclasses import asdict, fields
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dashboard.app_core import reverify  # noqa: E402
from src import __version__  # noqa: E402
from src.config import DATASET_ROOT, OUTPUT_ROOT, InspectAIConfig, ToleranceConfig, VerificationConfig  # noqa: E402
from src.data_loader import discover_dataset, load_color  # noqa: E402
from src.pipeline import InspectionPipeline  # noqa: E402
from src.quality_index import QualityConfig, assembly_quality  # noqa: E402
from src.visualization import expected_contour_real, placed_contour  # noqa: E402

SITE = ROOT / "site"
MAX_W = 1100  # width of the embedded photo
EV_KEYS = ("edge_support", "geometry", "peer_edge_support", "peer_geometry", "size_edge_support", "size_geometry",
           "measured_scale", "in_frame", "largest_gap", "inner_support", "hexness")
GRID = {"present_threshold": (0.45, 0.6, 0.75), "absent_threshold": (0.2, 0.35),
        "position_tol_px": (20.0, 40.0), "dimension_tol_pct": (5.0, 10.0)}


def _poly(pts, f):
    if pts is None or len(pts) < 3:
        return None
    p = np.asarray(pts, np.float32).reshape(-1, 1, 2) * f
    p = cv2.approxPolyDP(p, 1.0, True).reshape(-1, 2)
    return [[round(float(x), 1), round(float(y), 1)] for x, y in p]


def _jpeg(img: np.ndarray) -> tuple[str, float]:
    f = min(1.0, MAX_W / img.shape[1])
    small = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else img
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode(), f


def export_photo(pipe, tc, path, gt_absent):
    res = pipe.run(tc, path)
    img = load_color(path)
    uri, f = _jpeg(img)
    reg = res.registration
    comps, skipped = [], 0
    for cr in res.components:
        c, d = cr.component, cr.detection
        if not c.inspectable:
            skipped += 1
            continue
        ev = d.evidence if d else None
        comps.append({
            "id": c.stencil, "name": c.name, "family": c.family, "visibility": c.visibility.value,
            "ev": None if ev is None else {k: getattr(ev, k) for k in EV_KEYS},
            "det": None if d is None else {"exp_c": list(d.expected_centroid), "det_c": list(d.detected_centroid_cad),
                                           "exp_wh": list(d.expected_size), "det_wh": list(d.detected_size)},
            "exp_poly": _poly(expected_contour_real(cr, reg.work_scale), f) if d else None,
            "det_poly": _poly(placed_contour(cr, reg.work_scale), f) if d else None,
            "gt": "ABSENT" if c.stencil in gt_absent else "PRESENT",
        })
    return res, {
        "case": tc.name, "photo": path.name, "image": uri, "w": round(img.shape[1] * f), "h": round(img.shape[0] * f),
        "cad": tc.cad_path.name,
        "reg": {"status": reg.status.value, "reliability": reg.reliability, "edge_score": round(reg.edge_score, 3),
                "work_scale": reg.work_scale, "method": reg.method},
        "not_inspectable": skipped, "components": comps, "seconds": round(res.timings["total"], 1),
    }


def parity_rows(pipe, res, key):
    out = []
    for vals in itertools.product(*GRID.values()):
        s = dict(zip(GRID, vals))
        v = VerificationConfig(present_threshold=s["present_threshold"], absent_threshold=s["absent_threshold"])
        t = ToleranceConfig(position_tol_px=s["position_tol_px"], dimension_tol_pct=s["dimension_tol_pct"])
        r = reverify(res, v, t, pipe.cfg)
        q = assembly_quality(r, t)
        out.append({"photo": key, "settings": s, "overall": r.overall_status, "aqi": q.aqi, "grade": q.grade,
                    "components": {str(cr.component.stencil): [cr.verdict.status.value, cr.verdict.reason.name,
                                                               cr.geometry.status.value]
                                   for cr in r.components if cr.component.inspectable}})
    return out


def summary_tables():
    ev = json.loads((OUTPUT_ROOT / "reports" / "evaluation.json").read_text(encoding="utf-8"))
    su = json.loads((OUTPUT_ROOT / "reports" / "evaluation_suite.json").read_text(encoding="utf-8"))
    keep = ("n_components", "n_gt_absent", "tp", "fp", "fn", "missing_flagged_recall", "false_positive_rate",
            "present_recall", "exact_accuracy", "missing_passed_as_present")
    real = {g: {k: m.get(k) for k in keep} for g, m in ev["metrics"].items() if g.startswith("real_held_out")}
    tracks = {}
    for name, t in su["tracks"].items():
        tracks[name] = {"n_images": t["n_images"], "n_parts": t["n_parts"], "overall": t["overall"],
                        "by_condition": t["by_condition"], "aqi_grades": t["aqi_grades"],
                        "defective_images_accepted": t["defective_images_accepted"]}
    return {"real": real, "tracks": tracks}


def test_counts():
    """Counts from the latest JUnit report (outputs/reports/test_results.xml), or None."""
    p = OUTPUT_ROOT / "reports" / "test_results.xml"
    if not p.exists():
        return None
    cases = ET.parse(p).getroot().iter("testcase")
    n = {"total": 0, "passed": 0, "failed": 0, "errors": 0, "xfailed": 0, "skipped": 0}
    for tc in cases:
        n["total"] += 1
        kids = {c.tag: c for c in tc}
        if "failure" in kids:
            n["failed"] += 1
        elif "error" in kids:
            n["errors"] += 1
        elif "skipped" in kids:
            n["xfailed" if "xfail" in (kids["skipped"].get("type", "") + kids["skipped"].get("message", "")) else
              "skipped"] += 1
        else:
            n["passed"] += 1
    n["when"] = datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    return n


def write_html(data):
    engine = (SITE / "engine.js").read_text(encoding="utf-8")
    html = (SITE / "template.html").read_text(encoding="utf-8")
    html = html.replace("/*__ENGINE__*/", engine).replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
    (SITE / "index.html").write_text(html, encoding="utf-8")
    return html


def main():
    if "--html-only" in sys.argv:  # re-render the template with the last exported data (no pipeline run)
        chk = subprocess.run(["node", str(ROOT / "tools" / "check_site_parity.js")], capture_output=True, text=True)
        print(chk.stdout.strip())
        if chk.returncode != 0:
            raise SystemExit("JavaScript decision layer does not match Python; site not written: " + chk.stdout)
        data = json.loads((OUTPUT_ROOT / "site_data.json").read_text(encoding="utf-8"))
        data["tests"], data["parity"] = test_counts(), chk.stdout.strip().splitlines()[0]
        print(f"site/index.html: {len(write_html(data)) / 1e6:.2f} MB (data reused)")
        return
    cases = discover_dataset(DATASET_ROOT)
    gt = json.loads((ROOT / "evaluation" / "ground_truth.json").read_text(encoding="utf-8"))
    pipe = InspectionPipeline(InspectAIConfig())
    photos, parity = [], []
    for name, tc in cases.items():
        for p in tc.real_paths:
            print(f"inspecting {name}/{p.name} ...", flush=True)
            res, data = export_photo(pipe, tc, p, set(gt.get(name, {}).get(p.name, {}).get("absent", [])))
            data["gt_note"] = gt.get(name, {}).get(p.name, {}).get("notes", "")
            photos.append(data)
            parity += parity_rows(pipe, res, f"{name}/{p.name}")
    vc = VerificationConfig()
    cfg = {"verification": {f.name: getattr(vc, f.name) for f in fields(vc)}, "tolerance": asdict(ToleranceConfig()),
           "quality": asdict(QualityConfig()), "scale_step": pipe.cfg.detection.size_scale_step}
    (OUTPUT_ROOT / "site_parity.json").write_text(json.dumps({"config": cfg, "photos": photos, "cases": parity}),
                                                  encoding="utf-8")
    chk = subprocess.run(["node", str(ROOT / "tools" / "check_site_parity.js")], capture_output=True, text=True)
    print(chk.stdout.strip())
    if chk.returncode != 0:
        raise SystemExit("JavaScript decision layer does not match Python; site not written: " + chk.stdout)
    data = {"version": __version__, "config": cfg, "photos": photos, "summary": summary_tables(),
            "tests": test_counts(), "parity": chk.stdout.strip().splitlines()[0]}
    (OUTPUT_ROOT / "site_data.json").write_text(json.dumps(data), encoding="utf-8")
    html = write_html(data)
    print(f"site/index.html: {len(html) / 1e6:.2f} MB; parity cases: {len(parity)}")


if __name__ == "__main__":
    main()
