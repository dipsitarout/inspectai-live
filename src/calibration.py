"""Threshold calibration for the verification engine (Module E).

Calibration data and evaluation data are kept apart:

* **Calibration set** - the TestCase1 baseline photograph (``BG_00.png``) and
  synthetic whole-stack removals generated from it (labels known by
  construction; baseline parts are present).
* **Held-out evaluation set** - the edited TestCase1 photographs, the whole of
  TestCase2 (an assembly never seen during calibration) and its synthetic
  removals. See ``evaluation.py``.

Rule (fixed before looking at any held-out result), per geometric cue
``c`` in {edge support, contour completeness, ratios to peers}::

    ref_c   = 10th percentile of c over PRESENT calibration parts
    floor_c = maximum of c over ABSENT calibration parts

Size-consistency stage (added 2026-12-06; larger is worse)::

    gain       = edge support at the measured size - edge support at CAD size
    size_ref   = 90th percentile of gain over PRESENT calibration parts
    size_floor = minimum of gain over synthetic empty OPENINGS that the
                 earlier stages (edge, contour, peers) would pass - the
                 openings the size stage exists to catch (a stack removed and
                 a clearance hole, or a hole in a raised boss, drawn
                 concentric with the hex fastener; ``evaluation.synthesize_opening``)

Shape stage (hexagon vs round outline): **disabled**. On the calibration
photo, near-head-size round openings and real (rounded, low-detail) heads
22/23 overlap in hexness, so the stage does not separate the classes and is
not used (``DetectionConfig.shape_model_comparison = False``). When the
evidence is measured, ``derive`` records whether it separates.

Openings are a separate label: a round edge partly coincides with the CAD
outline by construction, so they are *not* used for the edge / contour
floors (those stages are not meant to reject them; the size stage is).
Disclosure: the size stage was designed after the held-out TestCase2 empty
holes had been inspected; its thresholds come from the calibration set only,
but held-out results reported after this change are not fully independent.

so that 90 % of calibration present parts map to full evidence (1.0) and
every calibration absence maps to zero. The decision thresholds on the
normalised score (PRESENT >= 0.60, ABSENT <= 0.35) are fixed a priori and not
fitted: they define the width of the UNCERTAIN band. One shared floor/ref is
used for the two peer ratios (the lower ref and the higher floor of the
two, i.e. the stricter mapping).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from .config import VerificationConfig
from .data_loader import TestCase, discover_dataset, load_color
from .mask_processor import ComponentKind
from .pipeline import InspectionPipeline, InspectionResult
from .verification_engine import _lin, size_gain

log = logging.getLogger(__name__)

CALIBRATION_CASE = "TestCase1"
PRESENT_QUANTILE = 10.0  # percent


class CalibrationError(RuntimeError):
    pass


def evidence_rows(res: InspectionResult, absent: set[int], source: str, label_absent: str = "ABSENT",
                  targets: set[int] = frozenset()) -> list[dict]:
    """Raw geometric evidence of every inspected hardware part. Parts in
    ``absent`` get ``label_absent``; ``targets`` marks the parts a synthetic
    opening was drawn for."""
    rows = []
    for cr in res.components:
        c = cr.component
        if not c.inspectable or c.kind is ComponentKind.PANEL or cr.detection is None:
            continue
        e = cr.detection.evidence
        rows.append({
            "source": source, "stencil": c.stencil, "name": c.name,
            "label": label_absent if c.stencil in absent else "PRESENT",
            "opening_target": c.stencil in targets,
            "edge_support": round(e.edge_support, 4), "completeness": round(e.geometry, 4),
            "peer_edge_support": e.peer_edge_support, "peer_completeness": e.peer_geometry,
            "ratio_edge": None if e.peer_edge_support is None else round(e.edge_support / max(e.peer_edge_support, 1e-3), 4),
            "ratio_completeness": None if e.peer_geometry is None else round(e.geometry / max(e.peer_geometry, 1e-3), 4),
            "size_gain": round(size_gain(e), 4),
            "inner_support": None if e.inner_support is None else round(e.inner_support, 4),
            "hexness": None if e.hexness is None else round(e.hexness, 4),
        })
    return rows


def collect(pipe: InspectionPipeline, tc: TestCase) -> list[dict]:
    """Baseline + synthetic removals of every testable stack of one test case."""
    from .evaluation import OPENING_VARIANTS, opening_targets, remove_component, removable_stacks, synthesize_opening

    base_res = pipe.run(tc, tc.baseline_real)
    rows = evidence_rows(base_res, set(), tc.baseline_real.name)
    base = load_color(tc.baseline_real)
    testable, _ = removable_stacks(base_res)
    for g in testable:
        res = pipe.run(tc, tc.baseline_real, real_image=remove_component(base, base_res, g),
                       real_name=f"synthetic_remove_{'_'.join(map(str, sorted(g)))}")
        rows += evidence_rows(res, g, res.real_file)
        del res
    for g in testable:
        for tgt in opening_targets(base_res, g):
            for vname, f, boss in OPENING_VARIANTS:
                res = pipe.run(tc, tc.baseline_real,
                               real_image=synthesize_opening(base, base_res, g, tgt, f, boss_frac=boss),
                               real_name=f"synthetic_opening_{tgt}_{vname}")
                rows += evidence_rows(res, g, res.real_file, label_absent="OPENING", targets={tgt})
                del res
    return rows


def derive(rows: list[dict], present_quantile: float = PRESENT_QUANTILE) -> dict:
    """Apply the calibration rule. Raises CalibrationError if a *core* cue (edge,
    contour, peers) does not separate the classes on the calibration data.
    Optional stages (size gain, inner opening) are disabled - parameters None,
    reason recorded - when they do not separate."""
    def vals(key, label, openings=False):
        # Opening photos feed only the size stage (see module docstring).
        return np.array([r[key] for r in rows if r["label"] == label and r[key] is not None
                         and (openings or not str(r.get("source", "")).startswith("synthetic_opening"))], float)

    out, stats = {}, {}
    for key, fl, rf in (("edge_support", "edge_floor", "edge_ref"),
                        ("completeness", "completeness_floor", "completeness_ref")):
        p, a = vals(key, "PRESENT"), vals(key, "ABSENT")
        if len(p) < 5 or len(a) < 1:
            raise CalibrationError(f"not enough calibration data for {key} ({len(p)} present, {len(a)} absent)")
        out[fl], out[rf] = float(a.max()), float(np.percentile(p, present_quantile))
        stats[key] = {"n_present": len(p), "n_absent": len(a), "present_min": float(p.min()),
                      "present_median": float(np.median(p)), "absent_max": float(a.max()),
                      "absent_median": float(np.median(a))}
    floors, refs = [], []
    for key in ("ratio_edge", "ratio_completeness"):
        p, a = vals(key, "PRESENT"), vals(key, "ABSENT")
        if len(p) < 5 or len(a) < 1:
            raise CalibrationError(f"not enough calibration data for {key}")
        floors.append(float(a.max()))
        refs.append(float(np.percentile(p, present_quantile)))
        stats[key] = {"n_present": len(p), "n_absent": len(a), "present_min": float(p.min()),
                      "present_median": float(np.median(p)), "absent_max": float(a.max())}
    out["peer_floor"], out["peer_ref"] = max(floors), min(refs)
    for fl, rf in (("edge_floor", "edge_ref"), ("completeness_floor", "completeness_ref"),
                   ("peer_floor", "peer_ref")):
        if out[fl] >= out[rf]:
            raise CalibrationError(f"{fl}={out[fl]:.3f} >= {rf}={out[rf]:.3f}: cue does not separate the classes")
    # Size consistency (larger gain = worse). Hierarchical: its negatives are
    # the openings that the earlier stages (edge, contour, peers) would pass -
    # an opening those stages already reject needs no size stage.
    vcfg = VerificationConfig()

    def passes_earlier(r):
        n = [_lin(r["edge_support"], out["edge_floor"], out["edge_ref"]),
             _lin(r["completeness"], out["completeness_floor"], out["completeness_ref"])]
        n += [_lin(r[k], out["peer_floor"], out["peer_ref"]) for k in ("ratio_edge", "ratio_completeness")
              if r.get(k) is not None]
        return min(n) >= vcfg.present_threshold

    targets = [r for r in rows if r["label"] == "OPENING" and r.get("opening_target")]
    passing = [r for r in targets if passes_earlier(r)]
    out["disabled_stages"] = {}
    for key, ref_k, floor_k in (("size_gain", "size_gain_ref", "size_gain_floor"),
                                ("inner_support", "inner_ref", "inner_floor")):
        p = np.array([r[key] for r in rows if r["label"] == "PRESENT" and r.get(key) is not None], float)
        o = np.array([r[key] for r in passing if r.get(key) is not None], float)
        st = {"n_present": len(p), "n_opening_targets": len(targets), "n_openings_passing_earlier": len(o)}
        if len(p) >= 5 and len(o) >= 1:
            ref, floor = float(np.percentile(p, 100.0 - present_quantile)), float(o.min())
            st.update({"present_p90": ref, "present_max": float(p.max()), "opening_min": floor,
                       "opening_median": float(np.median(o))})
            if floor > ref:
                out[ref_k], out[floor_k] = ref, floor
                stats[key] = st
                continue
            why = f"does not separate (opening min {floor:.3f} <= present p90 {ref:.3f})"
        else:
            why = "no calibration openings reach this stage" if len(p) >= 5 else "too few present parts"
        out[ref_k] = out[floor_k] = None
        out["disabled_stages"][key] = why
        stats[key] = {**st, "disabled": why}
    hx = [r for r in rows if r.get("hexness") is not None]
    if hx:  # shape-stage diagnostics only (stage disabled; see module docstring)
        hp = [r["hexness"] for r in hx if r["label"] == "PRESENT"]
        ho = [r["hexness"] for r in hx if r["label"] == "OPENING" and r.get("opening_target")]
        if hp and ho:
            stats["hexness"] = {"present_p10": float(np.percentile(hp, present_quantile)), "opening_max": max(ho),
                                "separates": max(ho) < float(np.percentile(hp, present_quantile))}
    disabled = out.pop("disabled_stages")
    return {"parameters": {k: (None if v is None else round(v, 3)) for k, v in out.items()},
            "disabled_stages": disabled, "statistics": stats}


def run_calibration(dataset_root: Path, out_root: Path, work_scale: float | None = None) -> dict:
    pipe = InspectionPipeline()
    if work_scale:
        pipe.cfg.preprocess.work_scale = work_scale
    tc = discover_dataset(dataset_root)[CALIBRATION_CASE]
    rows = collect(pipe, tc)
    d = Path(out_root) / "calibration"
    d.mkdir(parents=True, exist_ok=True)
    # Raw evidence is kept even if derivation fails, so a failure can be inspected.
    (d / "calibration_rows.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    result = derive(rows)
    cfg = VerificationConfig()
    result.update({
        "rule": ("ref = 10th percentile over PRESENT calibration parts; floor = max over ABSENT calibration "
                 "parts; shared peer floor/ref = stricter of the two ratios. Size gain (larger = worse): "
                 "ref = 90th percentile over PRESENT parts, floor = min over synthetic OPENING targets that pass the "
                 "earlier stages. "
                 "Decision thresholds fixed a priori."),
        "calibration_set": (f"{CALIBRATION_CASE}/{tc.baseline_real.name} + synthetic stack removals and synthetic "
                            "empty openings from it"),
        "disclosure": ("The size-consistency stage, the boss opening variant and the non-compensatory minimum "
                       "were introduced after the held-out failures (TestCase2 holes 30/31, TestCase1 TestImage3 "
                       "head 25) had been inspected. Thresholds come from the calibration set only, but held-out "
                       "results after this change are not fully independent."),
        "held_out": "TestCase1 edited photographs, TestCase2 (all), TestCase2 synthetic removals",
        "decision_thresholds": {"present_threshold": cfg.present_threshold, "absent_threshold": cfg.absent_threshold},
        "config_defaults": {k: getattr(cfg, k) for k in result["parameters"]},
        "rows": rows,
    })
    d = Path(out_root) / "calibration"
    d.mkdir(parents=True, exist_ok=True)
    (d / "calibration.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
