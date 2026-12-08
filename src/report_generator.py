"""Report generation: CSV, JSON, text summary and annotated images."""

from __future__ import annotations

import csv
import io
import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from . import visualization as viz
from .data_loader import load_color
from .config import ToleranceConfig
from .pipeline import CADModel, InspectionResult
from .quality_index import assembly_quality


def result_tolerance(result: InspectionResult) -> ToleranceConfig:
    """Tolerances the result was inspected with (defaults if not recorded)."""
    t = (result.config or {}).get("tolerance") or {}
    return ToleranceConfig(**{k: v for k, v in t.items() if k in ToleranceConfig.__dataclass_fields__})


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(f"not serialisable: {type(o)}")


def to_csv(result: InspectionResult) -> str:
    rows = result.rows
    buf = io.StringIO()
    meta = [
        f"# InspectAI component report",
        f"# test_case={result.test_case} real={result.real_file} cad={result.cad_file} "
        f"mask={result.mask_file} json={result.json_file}",
        f"# timestamp_utc={result.timestamp} registration={result.registration.status.value} "
        f"overall={result.overall_status}",
        "# positions/deviations are registered image pixels at original resolution (uncalibrated)",
    ]
    buf.write("\n".join(meta) + "\n")
    w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def to_dict(result: InspectionResult) -> dict:
    return {
        "product": "InspectAI",
        "timestamp_utc": result.timestamp,
        "inputs": {
            "test_case": result.test_case,
            "cad_image": result.cad_file,
            "mask": result.mask_file,
            "json": result.json_file,
            "real_image": result.real_file,
        },
        "overall_status": result.overall_status,
        "completion_pct": round(result.completion_pct, 2),
        "assembly_quality": assembly_quality(result, result_tolerance(result)).as_dict(),
        "counts": result.counts(),
        "registration": result.registration.summary(),
        "family_summary": [asdict(f) for f in result.family_summary()],
        "components": [
            {**cr.row(), "evidence": cr.detection.evidence.as_dict() if cr.detection else None,
             "score_contributions": cr.verdict.contributions}
            for cr in result.components
        ],
        "timings_s": result.timings,
        "warnings": result.warnings,
        "metrology": result.metrology,
        "units_note": ("Positions and deviations are in registered image pixels at the original resolution. "
                       + ("Millimetre values (with expanded uncertainty, k=2) are added from the reference "
                          "calibration named under 'metrology'."
                          if result.metrology.get("calibrated") else
                          "No reference calibration is available for this photograph, so no millimetre values "
                          "are reported.")),
        "config": result.config,
    }


def to_json(result: InspectionResult) -> str:
    return json.dumps(to_dict(result), indent=2, default=_jsonable)


def _aqi_line(result: InspectionResult) -> str:
    q = assembly_quality(result, result_tolerance(result))
    if q.aqi is None:
        return f"Quality (AQI):     not assessable ({q.gate})"
    s = q.sub_indices
    return (f"Quality (AQI):     {q.aqi:.1f} / 100 - {q.grade} ({q.gate}); presence {s['presence']:.2f}, "
            f"certainty {s['certainty']:.2f}, position {s['position']:.2f}, dimension {s['dimension']:.2f}, "
            f"registration {s['registration']:.2f}")


def summary_text(result: InspectionResult) -> str:
    c = result.counts()
    r = result.registration
    lines = [
        "InspectAI - Inspection Summary",
        "=" * 40,
        f"Timestamp (UTC):   {result.timestamp}",
        f"Test case:         {result.test_case}",
        f"Real image:        {result.real_file}",
        f"CAD / mask / JSON: {result.cad_file} / {result.mask_file} / {result.json_file}",
        "",
        f"OVERALL STATUS:    {result.overall_status}",
        f"Completion:        {result.completion_pct:.1f}% of inspectable components verified present",
        _aqi_line(result),
        "",
        f"Registration:      {r.status.value} via {r.method} "
        f"(edge alignment {r.edge_score:.3f}, reliability {r.reliability:.2f})",
        "",
        f"Components in JSON:            {c['total_in_json']}",
        f"Inspectable in this view:      {c['expected_visible']}",
        f"  PRESENT:                     {c['present']}",
        f"  ABSENT:                      {c['absent']}",
        f"  UNCERTAIN:                   {c['uncertain']}",
        f"Not inspectable (occluded):    {c['not_inspectable'] - c['cad_data_issues']}",
        f"CAD-data issues (no pixels):   {c['cad_data_issues']}",
        f"Geometric warnings:            {c['geometric_warnings']}",
        "",
        "Missing components:",
    ]
    missing = [cr for cr in result.components if cr.verdict.status.value == "ABSENT"]
    lines += [f"  - [{m.component.stencil}] {m.component.name} (confidence {m.verdict.confidence:.2f})"
              for m in missing] or ["  none"]
    review = [cr for cr in result.components if cr.component.inspectable and cr.verdict.status.value == "UNCERTAIN"]
    lines += ["", "Requires manual review:"]
    lines += [f"  - [{m.component.stencil}] {m.component.name}: {m.verdict.reason.value}" for m in review] or ["  none"]
    lines += ["", "Family counts (expected visible / detected / missing / uncertain):"]
    for f in result.family_summary():
        lines.append(f"  {f.family:34s} {f.expected_visible:2d} / {f.detected:2d} / {f.missing:2d} / {f.uncertain:2d}"
                     f"   (JSON total {f.total_in_json})")
    lines += ["", "Timings (s): " + ", ".join(f"{k}={v}" for k, v in result.timings.items())]
    if result.warnings:
        lines += ["", "Warnings:"] + [f"  - {w}" for w in result.warnings]
    m = result.metrology or {}
    if m.get("calibrated"):
        lines += ["", f"Units: pixels, plus millimetres from reference calibration ({m['method']}, {m['n_reference_points']} "
                      f"points, fit RMS {m['fit_rms_mm']} mm; source: {m['source']}). Uncertainties are expanded (k=2)."]
        meas = [cr for cr in result.components if cr.physical is not None and cr.physical.status == "MEASURED"]
        for cr in meas:
            p = cr.physical
            lines.append(f"  - [{cr.component.stencil}] {cr.component.name}: position {p.position_dev_mm:.2f} ± "
                         f"{p.position_U_mm:.2f} mm ({p.position_decision}); size {p.dimension_dev_mm:+.2f} ± "
                         f"{p.dimension_U_mm:.2f} mm ({p.dimension_decision})")
    else:
        lines += ["", "Units: registered image pixels (no reference calibration for this photograph). "
                      "No millimetre claims are made."]
    return "\n".join(lines)


def render_images(model: CADModel, result: InspectionResult) -> dict[str, np.ndarray]:
    tc = model.test_case
    real_path = next(p for p in tc.real_paths if p.name == result.real_file)
    cad = load_color(tc.cad_path)
    real = load_color(real_path)
    s = model.work_scale
    return {
        "cad_segmentation": viz.cad_segmentation_overlay(cad, model.labels, model.components),
        "cad_annotated": viz.annotate_cad(cad, result),
        "real_annotated": viz.annotate_real(real, result, s),
        "missing": viz.missing_visualization(real, result, s),
        "deviation": viz.deviation_visualization(real, result, s),
        "registration": viz.registration_overlay(real, model.label_work, result.registration.H_work, s),
        "side_by_side": viz.side_by_side(viz.annotate_cad(cad, result), viz.annotate_real(real, result, s),
                                         ("CAD reference", "Real photograph")),
        "component_crops": viz.component_crop_sheet(cad, real, result, s),
    }


def save_all(model: CADModel, result: InspectionResult, out_root: Path, max_w: int = 2400) -> dict[str, Path]:
    stem = f"{result.test_case}_{Path(result.real_file).stem}"
    rep = out_root / "reports"
    ov = out_root / "overlays"
    rep.mkdir(parents=True, exist_ok=True)
    ov.mkdir(parents=True, exist_ok=True)
    paths = {}
    p = rep / f"{stem}_components.csv"
    p.write_text(to_csv(result), encoding="utf-8")
    paths["csv"] = p
    p = rep / f"{stem}_report.json"
    p.write_text(to_json(result), encoding="utf-8")
    paths["json"] = p
    p = rep / f"{stem}_summary.txt"
    p.write_text(summary_text(result), encoding="utf-8")
    paths["summary"] = p
    for name, img in render_images(model, result).items():
        p = ov / f"{stem}_{name}.jpg"
        cv2.imwrite(str(p), viz.downscale(img, max_w), [cv2.IMWRITE_JPEG_QUALITY, 90])
        paths[name] = p
    return paths


def encode_png(img_bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return buf.tobytes()
