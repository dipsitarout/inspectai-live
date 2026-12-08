"""Evaluation against verified ground truth.

Two sources of truth are used and reported separately:

1. ``evaluation/ground_truth.json`` - manually verified labels for the
   supplied photographs (see the file for the method).
2. Synthetic removals - for every visible hardware component of each
   baseline photo, the component is erased at its detected placement and
   the hole filled with the surrounding colour (as in the supplied edited
   photos). Only the part's own pixels are erased and no other inspected
   part is touched. Ground truth is known by construction: that component
   ABSENT, all others PRESENT. A bolt head erased from inside its washer
   leaves the washer itself, so the washer stays PRESENT.

The positive class is ABSENT (a missing component). UNCERTAIN predictions
are never counted as correct ABSENT detections; they are reported as the
"flagged for review" rate, which is the share a human would have to check.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

from .config import PROJECT_ROOT, InspectAIConfig
from .data_loader import discover_dataset, load_color
from .image_registration import warp_points, work_to_original
from .mask_processor import ComponentKind
from .pipeline import InspectionPipeline, InspectionResult

GT_PATH = PROJECT_ROOT / "evaluation" / "ground_truth.json"


def load_ground_truth(path: Path = GT_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def score_result(result: InspectionResult, absent_ids: set[int]) -> list[dict]:
    rows = []
    for cr in result.components:
        if not cr.component.inspectable:
            continue
        gt = "ABSENT" if cr.component.stencil in absent_ids else "PRESENT"
        rows.append({
            "image": result.real_file,
            "test_case": result.test_case,
            "stencil": cr.component.stencil,
            "name": cr.component.name,
            "gt": gt,
            "pred": cr.verdict.status.value,
            "score": None if cr.verdict.score is None else round(cr.verdict.score, 4),
            "confidence": None if cr.verdict.confidence is None else round(cr.verdict.confidence, 4),
            "reason": cr.verdict.reason.name,
        })
    return rows


CONFIDENCE_BINS = (0.0, 0.5, 0.7, 0.85, 1.0001)


def confidence_reliability(rows: list[dict]) -> list[dict]:
    """How often decisive verdicts (PRESENT / ABSENT) are correct, per
    reported-confidence bin. A calibrated confidence is one whose bins are
    correct at least as often as their confidence says."""
    out = []
    for lo, hi in zip(CONFIDENCE_BINS[:-1], CONFIDENCE_BINS[1:]):
        sel = [r for r in rows if r["pred"] in ("PRESENT", "ABSENT") and r.get("confidence") is not None
               and lo <= r["confidence"] < hi]
        out.append({"bin": f"{lo:.2f}-{min(hi, 1.0):.2f}", "n": len(sel),
                    "mean_confidence": round(float(np.mean([r["confidence"] for r in sel])), 4) if sel else None,
                    "share_correct": round(sum(r["gt"] == r["pred"] for r in sel) / len(sel), 4) if sel else None})
    return out


def metrics(rows: list[dict]) -> dict:
    tp = sum(r["gt"] == "ABSENT" and r["pred"] == "ABSENT" for r in rows)
    fp = sum(r["gt"] == "PRESENT" and r["pred"] == "ABSENT" for r in rows)
    fn = sum(r["gt"] == "ABSENT" and r["pred"] != "ABSENT" for r in rows)
    tn = sum(r["gt"] == "PRESENT" and r["pred"] != "ABSENT" for r in rows)
    flagged_missing = sum(r["gt"] == "ABSENT" and r["pred"] in ("ABSENT", "UNCERTAIN") for r in rows)
    n_abs = sum(r["gt"] == "ABSENT" for r in rows)
    n_pres = sum(r["gt"] == "PRESENT" for r in rows)
    correct = sum(r["gt"] == r["pred"] for r in rows)
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    f1 = 2 * prec * rec / (prec + rec) if prec and rec else (0.0 if prec == 0 or rec == 0 else None)
    return {
        "n_components": len(rows),
        "n_gt_absent": n_abs,
        "n_gt_present": n_pres,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "missing_precision": None if prec is None else round(prec, 4),
        "missing_recall": None if rec is None else round(rec, 4),
        "missing_f1": None if f1 is None else round(f1, 4),
        "missing_flagged_recall": None if not n_abs else round(flagged_missing / n_abs, 4),
        "false_positive_rate": None if not n_pres else round(fp / n_pres, 4),
        "present_recall": None if not n_pres else round(
            sum(r["gt"] == "PRESENT" and r["pred"] == "PRESENT" for r in rows) / n_pres, 4),
        "uncertain_rate": round(sum(r["pred"] == "UNCERTAIN" for r in rows) / len(rows), 4) if rows else None,
        "exact_accuracy": round(correct / len(rows), 4) if rows else None,
        # The critical failure: a missing part passed as PRESENT.
        "missing_passed_as_present": sum(r["gt"] == "ABSENT" and r["pred"] == "PRESENT" for r in rows),
    }


def fastener_stacks(result: InspectionResult, min_overlap: float = 0.5) -> list[set[int]]:
    """Group inspectable hardware into physical stacks (a washer and the bolt
    head / nut sitting in it). Part B joins part A's stack when at least
    ``min_overlap`` of B's pixels lie inside the convex hull of A's CAD mask
    (a washer partly covered by an overhanging head is an open C-shape, so
    hole filling is not enough).
    A missing bolt removes its whole stack, so synthetic removals act on
    stacks: erasing only a head would leave the washer's head-shaped inner
    edge behind - an image no physical assembly can produce."""
    hw = [c.component for c in result.components
          if c.component.inspectable and c.component.kind is not ComponentKind.PANEL]
    parent = {c.stencil: c.stencil for c in hw}

    def root(k: int) -> int:
        while parent[k] != k:
            k = parent[k]
        return k

    for a in hw:
        x, y, w, h = a.bbox
        pts = cv2.findNonZero(a.mask_window(x, y, w, h).astype(np.uint8))
        filled = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(filled, cv2.convexHull(pts), 1)
        filled = filled.astype(bool)
        for b in hw:
            if b is a:
                continue
            sub = b.mask_window(x, y, w, h)
            if b.clean_area_px and (sub & filled).sum() >= min_overlap * b.clean_area_px:
                parent[root(b.stencil)] = root(a.stencil)
    groups: dict[int, set[int]] = {}
    for c in hw:
        groups.setdefault(root(c.stencil), set()).add(c.stencil)
    return sorted(groups.values(), key=min)


def removable_stacks(result: InspectionResult, outline_px: float = 6.0) -> tuple[list[set[int]], list[set[int]]]:
    """Split fastener stacks into those that can be removed synthetically and
    those that cannot. A stack touching the assembly's outer outline (e.g. a
    bolt end seen side-on at the box edge) hides two different surfaces - the
    panel edge and the background - and no 2D fill can know what lies behind
    it; any fill leaves an edge along the removed part's border, which would
    bias the test. Such stacks are reported as not testable."""
    from .component_detector import assembly_outline
    from .image_preprocessing import resize_keep_aspect

    scale = result.registration.work_scale
    panels = [resize_keep_aspect(c.component.clean_mask.astype(np.uint8), scale, nearest=True) > 0
              for c in result.components
              if c.component.inspectable and c.component.kind is ComponentKind.PANEL]
    shape = panels[0].shape if panels else None
    band = assembly_outline(panels, shape, outline_px) if panels else None
    ok, skipped = [], []
    for g in fastener_stacks(result):
        touches = False
        if band is not None:
            for c in result.components:
                if c.component.stencil in g:
                    m = resize_keep_aspect(c.component.clean_mask.astype(np.uint8), scale, nearest=True) > 0
                    touches |= bool((m & band).any())
        (skipped if touches else ok).append(g)
    return ok, skipped


def _membrane_fill(img: np.ndarray, hole: np.ndarray) -> np.ndarray:
    """Harmonic (Laplace) interpolation of ``img`` inside ``hole`` from its
    border: the smoothest surface that matches the surroundings exactly, so
    the fill adds no seam edge. Exact sparse solve of the 5-point Laplacian
    with Dirichlet values from the surrounding pixels."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import splu

    h, w = hole.shape
    inside = hole > 0
    inside[0, :] = inside[-1, :] = inside[:, 0] = inside[:, -1] = False
    idx = -np.ones((h, w), np.int64)
    ys, xs = np.nonzero(inside)
    n = len(ys)
    idx[ys, xs] = np.arange(n)
    f = img.astype(np.float64).reshape(h, w, -1)
    rows, cols, vals = [np.arange(n)], [np.arange(n)], [np.full(n, 4.0)]
    b = np.zeros((n, f.shape[2]))
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        ny, nx = ys + dy, xs + dx
        nb = idx[ny, nx]
        unk = nb >= 0
        rows.append(np.arange(n)[unk]); cols.append(nb[unk]); vals.append(-np.ones(unk.sum()))
        b[~unk] += f[ny[~unk], nx[~unk]]
    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsc()
    sol = splu(A).solve(b)
    out = f.copy()
    out[ys, xs] = sol
    return out.reshape(img.shape).astype(np.float32)


def _stack_region(result: InspectionResult, targets: set[int], shape: tuple[int, int],
                  grow_frac: float) -> tuple[np.ndarray, int]:
    from .visualization import placed_mask

    scale = result.registration.work_scale
    parts = np.zeros(shape, np.uint8)
    for cr in result.components:
        if cr.component.stencil in targets:
            parts |= placed_mask(cr, scale, shape)
    pts = cv2.findNonZero(parts)
    if pts is None:
        raise ValueError(f"components {sorted(targets)} have no placed pixels")
    m = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(pts), 255)
    grow = max(6, int(round(grow_frac * np.sqrt((m > 0).sum() / np.pi))))
    return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1,) * 2)), grow


def remove_component(real: np.ndarray, result: InspectionResult, stencil: int | set[int],
                     grow_frac: float = 0.30, seed: int = 0) -> np.ndarray:
    """Synthesise a 'missing part' photo from a baseline where the part(s) are
    verified PRESENT (used only on baselines; see ``run_evaluation``).

    * Region: convex hull of the parts at their *detected* placement, grown by
      ``grow_frac`` of the equivalent radius (min 6 px) so that the real part
      is fully covered even where it differs slightly from CAD in size; other
      inspected hardware is never touched.
    * Fill: harmonic interpolation of the surrounding surface plus noise with
      the surface's own high-frequency texture level. A plain colour fill
      would leave a seam along the CAD contour - an edge exactly where the
      detector looks for the part, which would bias the test.
    """
    from .visualization import placed_mask

    scale = result.registration.work_scale
    targets = {stencil} if isinstance(stencil, int) else set(stencil)
    shape = real.shape[:2]
    m, grow = _stack_region(result, targets, shape, grow_frac)
    protect = np.zeros(shape, np.uint8)
    for o in result.components:
        if (o.component.stencil not in targets and o.component.inspectable and o.detection is not None
                and o.component.kind is not ComponentKind.PANEL):
            protect |= placed_mask(o, scale, shape)
    m &= ~cv2.dilate(protect, np.ones((5, 5), np.uint8))
    # Work on a crop around the region.
    x, y, w, h = cv2.boundingRect(m)
    pad = 3 * grow + 8
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(shape[1], x + w + pad), min(shape[0], y + h + pad)
    crop, hole = real[y0:y1, x0:x1], m[y0:y1, x0:x1]
    smooth = _membrane_fill(crop, hole)
    ring = cv2.dilate(hole, np.ones((2 * grow + 1,) * 2, np.uint8)) & ~hole
    hf = crop.astype(np.float32) - cv2.GaussianBlur(crop.astype(np.float32), (0, 0), 2.0)
    dev = hf[ring > 0]
    sd = 1.4826 * np.median(np.abs(dev - np.median(dev, axis=0)), axis=0)  # robust to edges in the ring
    rng = np.random.default_rng(seed)
    noise = cv2.GaussianBlur(rng.normal(0, 1, crop.shape).astype(np.float32), (0, 0), 0.8)
    noise *= sd / max(1e-6, float(noise.std()))
    alpha = cv2.GaussianBlur(hole.astype(np.float32) / 255.0, (0, 0), 1.0)[..., None]
    filled = crop.astype(np.float32) * (1 - alpha) + (smooth + noise) * alpha
    out = real.copy()
    out[y0:y1, x0:x1] = np.clip(filled, 0, 255).astype(np.uint8)
    return out


# Synthetic empty openings: (name, hole diameter, boss outer diameter or None),
# both relative to the fitted CAD head outline. A clearance hole is about
# 0.62-0.70 of the head; a boss / spot face reaches about 0.92.
OPENING_VARIANTS = (("hole62", 0.62, None), ("hole70", 0.70, None), ("boss", 0.66, 0.92))
# Near-head-size flat openings: a known undetectable class (no calibrated cue
# separates them on the supplied photos); evaluated in the suite, never used
# for calibration.
LARGE_OPENING = ("large90", 0.90, None)


def opening_targets(result: InspectionResult, stack: set[int]) -> list[int]:
    """Face-on hexagonal fasteners of a stack (same criterion as the spin
    search, ``search_angles``): the parts whose CAD outline a bare opening
    would be compared with. A side-viewed nut has no opening behind it."""
    from .component_analyzers import search_angles

    return [cr.component.stencil for cr in result.components
            if cr.component.stencil in stack and cr.component.kind is ComponentKind.HEX_FASTENER
            and len(search_angles(cr.component.kind, cr.component.aspect_ratio)) > 1]


def synthesize_opening(real: np.ndarray, result: InspectionResult, stack: set[int], target: int,
                       size_frac: float, seed: int = 0, boss_frac: float | None = None) -> np.ndarray:
    """Synthesise an *empty opening*: the whole stack is removed
    (``remove_component``) and a round hole is drawn where the fastener was -
    a dark, shaded interior with a lighter rim, concentric with the detected
    head and ``size_frac`` times its fitted ellipse.

    ``boss_frac`` adds a raised **boss / spot face** around the hole (outer
    diameter ``boss_frac`` x head): a lighter annulus lit from the upper left,
    with a highlight and a shadow on its outer edge. Bolts often sit on such a
    boss; when the bolt is missing, the boss's round outer edge lies close to
    the head outline (the hard case for outline matching) while the hole is
    clearly smaller. Disclosure: this variant was added after the held-out
    TestCase2 empty holes (which show a raised boss) had been inspected; the
    geometry is generic and nothing is copied from those photographs."""
    from .visualization import placed_mask

    out = remove_component(real, result, stack, seed=seed)
    cr = next(c for c in result.components if c.component.stencil == target)
    m = placed_mask(cr, result.registration.work_scale, real.shape[:2])
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=cv2.contourArea)
    (cx, cy), (hx, hy), ang = cv2.fitEllipse(c)
    ax, ay = hx * size_frac, hy * size_frac
    outer = max(size_frac, boss_frac or 0.0)
    rim_w = max(3.0, 0.10 * min(ax, ay))
    h, w = real.shape[:2]
    R = max(hx, hy) * outer / 2 + 4 * rim_w
    x0, y0 = int(max(0, cx - R)), int(max(0, cy - R))
    x1, y1 = int(min(w, cx + R)), int(min(h, cy + R))
    crop = out[y0:y1, x0:x1].astype(np.float32)
    ctr = (cx - x0, cy - y0)
    yy, xx = np.mgrid[0:crop.shape[0], 0:crop.shape[1]].astype(np.float32)
    light = np.clip(((xx - ctr[0]) + (yy - ctr[1])) / max(hx, hy), -1, 1)  # -1 upper left .. +1 lower right
    rng = np.random.default_rng(seed)

    def ell(fx, fy):
        e = np.zeros(crop.shape[:2], np.uint8)
        cv2.ellipse(e, (ctr, (fx, fy), ang), 255, -1, cv2.LINE_AA)
        return e

    hole = ell(ax, ay)
    ring = cv2.subtract(ell(ax * 1.6, ay * 1.6), hole)
    surface = np.median(crop[ring > 0], axis=0)
    if boss_frac:
        bx, by = hx * boss_frac, hy * boss_frac
        boss = cv2.subtract(ell(bx, by), hole)
        edge = cv2.subtract(ell(bx + 2 * rim_w, by + 2 * rim_w), ell(bx - 2 * rim_w, by - 2 * rim_w))
        a_b = cv2.GaussianBlur(boss.astype(np.float32) / 255, (0, 0), 1.0)[..., None]
        crop = crop * (1 - a_b) + (surface[None, None, :] * (1.10 - 0.05 * light)[..., None]) * a_b
        a_e = cv2.GaussianBlur(edge.astype(np.float32) / 255, (0, 0), 1.2)[..., None]
        crop = crop * (1 - a_e) + (surface[None, None, :] * (1.0 - 0.35 * light)[..., None]) * a_e
    rim = cv2.subtract(ell(ax + 2 * rim_w, ay + 2 * rim_w), hole)
    inner = surface[None, None, :] * (0.5 + 0.15 * light)[..., None] + rng.normal(0, 3, crop.shape).astype(np.float32)
    a_h = cv2.GaussianBlur(hole.astype(np.float32) / 255, (0, 0), 1.2)[..., None]
    a_r = cv2.GaussianBlur(rim.astype(np.float32) / 255, (0, 0), 1.5)[..., None]
    crop = crop * (1 - a_r * 0.6) + np.minimum(255, crop * 1.3 + 10) * (a_r * 0.6)
    crop = crop * (1 - a_h) + inner * a_h
    out[y0:y1, x0:x1] = np.clip(crop, 0, 255).astype(np.uint8)
    return out


def perturb_component(real: np.ndarray, result: InspectionResult, stencils: set[int],
                      dx: float = 0.0, dy: float = 0.0, scale: float = 1.0, seed: int = 0) -> np.ndarray:
    """Synthesise a *displaced and/or resized* part with known geometry.

    The stack (e.g. washer + head) is cut out with a small margin, its
    original location is filled seamlessly (``remove_component``), and the
    cut-out is pasted back scaled by ``scale`` about its centre and shifted by
    (dx, dy) original px, with a feathered edge. Ground truth for the
    geometric inspection is then known by construction."""
    shape = real.shape[:2]
    region, _ = _stack_region(result, set(stencils), shape, 0.30)
    bg = remove_component(real, result, set(stencils), seed=seed)
    ys, xs = np.nonzero(region)
    cx, cy = float(xs.mean()), float(ys.mean())
    M = cv2.getRotationMatrix2D((cx, cy), 0.0, scale)
    M[:, 2] += (dx, dy)
    alpha = cv2.GaussianBlur(region.astype(np.float32) / 255.0, (0, 0), 1.5)
    warped = cv2.warpAffine(real, M, (shape[1], shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    a = cv2.warpAffine(alpha, M, (shape[1], shape[0]), flags=cv2.INTER_LINEAR)[..., None]
    out = bg.astype(np.float32) * (1 - a) + warped.astype(np.float32) * a
    return np.clip(out, 0, 255).astype(np.uint8)


# Perturbations applied in the geometric evaluation: (name, shift px, scale).
# Shift direction is chosen towards the assembly centre so parts stay on their panel.
GEOMETRY_PERTURBATIONS = (
    ("shift_20px", 20.0, 1.0),
    ("shift_60px", 60.0, 1.0),
    ("scale_0.85", 0.0, 0.85),
    ("scale_1.20", 0.0, 1.20),
    ("shift_30px_scale_1.15", 30.0, 1.15),
)


def run_geometry_evaluation(pipe: InspectionPipeline, tc, base_res: InspectionResult,
                            stacks: list[set[int]]) -> tuple[list[dict], list[dict]]:
    """Apply known shifts / scalings to every testable stack (all stacks per
    image, perturbation types cycled so every stack gets every type) and
    compare the measured change with the applied one.

    Reference = the part's own measurement in the unmodified baseline, so the
    test isolates the measurement (not the unknown true as-built deviation).
    Returns (rows, runs)."""
    from .geometric_inspection import GeoStatus

    base = load_color(tc.baseline_real)
    shape = base.shape[:2]
    tol = pipe.cfg.tolerance
    by_id = {c.component.stencil: c for c in base_res.components}
    centre = np.array(shape[::-1], float) / 2.0
    pan = [c for c in base_res.components if c.component.inspectable and c.component.kind is ComponentKind.PANEL]
    if pan:
        centre = np.mean([c.component.centroid for c in pan], axis=0)
    rows, runs = [], []
    n = len(GEOMETRY_PERTURBATIONS)
    for k in range(n):
        img = base.copy()
        applied = {}
        for i, g in enumerate(stacks):
            name, shift, sc = GEOMETRY_PERTURBATIONS[(i + k) % n]
            c0 = np.mean([by_id[s].component.centroid for s in g], axis=0)
            d = centre - c0
            d = d / (np.linalg.norm(d) + 1e-9) * shift
            img = perturb_component(img, base_res, g, float(d[0]), float(d[1]), sc, seed=k)
            for s in g:
                applied[s] = (name, float(d[0]), float(d[1]), sc)
        t0 = time.perf_counter()
        label = f"{tc.baseline_real.stem}__geometry_{k}"
        res = pipe.run(tc, tc.baseline_real, real_image=img, real_name=label)
        runs.append({"test_case": tc.name, "image": label, "registration": res.registration.status.value,
                     "method": res.registration.method, "edge_score": round(res.registration.edge_score, 4),
                     "reproj_median_px": res.registration.reproj_median,
                     "time_s": round(time.perf_counter() - t0, 2)})
        for cr in res.components:
            s = cr.component.stencil
            if s not in applied:
                continue
            name, adx, ady, asc = applied[s]
            b = by_id[s]
            row = {"test_case": tc.name, "image": label, "stencil": s, "name": cr.component.name,
                   "perturbation": name, "applied_dx": round(adx, 1), "applied_dy": round(ady, 1),
                   "applied_scale": asc, "status": cr.verdict.status.value}
            g0, g1 = b.geometry, cr.geometry
            if cr.verdict.status.value != "PRESENT" or g1.detected_centroid is None or g0.detected_centroid is None:
                row.update({"measured": False})
                rows.append(row)
                continue
            mdx = g1.detected_centroid[0] - g0.detected_centroid[0]
            mdy = g1.detected_centroid[1] - g0.detected_centroid[1]
            ms = cr.detection.evidence.measured_scale / max(1e-6, b.detection.evidence.measured_scale)
            true_pos = float(np.hypot(g0.dx + adx, g0.dy + ady))
            true_dim = abs(math.hypot(g0.detected_w, g0.detected_h) * asc
                           / math.hypot(g0.expected_w, g0.expected_h) - 1) * 100
            row.update({
                "measured": True,
                "measured_dx": round(mdx, 1), "measured_dy": round(mdy, 1),
                "position_error_px": round(float(np.hypot(mdx - adx, mdy - ady)), 2),
                "measured_scale_ratio": round(ms, 4),
                "scale_error_pct": round(abs(ms - asc) * 100, 2),
                "true_position_dev_px": round(true_pos, 1),
                "true_dim_dev_pct": round(true_dim, 1),
                "true_position_flag": true_pos > tol.position_tol_px,
                "true_dimension_flag": true_dim > tol.dimension_tol_pct,
                "pred_position_flag": g1.status in (GeoStatus.POSITION_WARNING, GeoStatus.POSITION_AND_DIMENSION_WARNING),
                "pred_dimension_flag": g1.status in (GeoStatus.DIMENSION_WARNING, GeoStatus.POSITION_AND_DIMENSION_WARNING),
            })
            rows.append(row)
        del res, img
    return rows, runs


def geometry_metrics(rows: list[dict]) -> dict:
    m = [r for r in rows if r.get("measured")]
    out = {"n_perturbed_parts": len(rows), "n_measured": len(m),
           "n_not_measured": len(rows) - len(m),
           "not_measured_statuses": sorted({r["status"] for r in rows if not r.get("measured")})}
    if not m:
        return out
    pe = np.array([r["position_error_px"] for r in m])
    se = np.array([r["scale_error_pct"] for r in m])
    out.update({
        "position_error_px_median": round(float(np.median(pe)), 2),
        "position_error_px_p90": round(float(np.percentile(pe, 90)), 2),
        "scale_error_pct_median": round(float(np.median(se)), 2),
        "scale_error_pct_p90": round(float(np.percentile(se, 90)), 2),
        "position_flag_accuracy": round(float(np.mean([r["true_position_flag"] == r["pred_position_flag"] for r in m])), 4),
        "dimension_flag_accuracy": round(float(np.mean([r["true_dimension_flag"] == r["pred_dimension_flag"] for r in m])), 4),
    })
    for name in sorted({r["perturbation"] for r in m}):
        mm = [r for r in m if r["perturbation"] == name]
        out[f"{name}__position_error_px_median"] = round(float(np.median([r["position_error_px"] for r in mm])), 2)
        out[f"{name}__scale_error_pct_median"] = round(float(np.median([r["scale_error_pct"] for r in mm])), 2)
    return out


CALIBRATION_IMAGES = {("TestCase1", "BG_00.png")}  # see src/calibration.py


def counting_rows(result: InspectionResult, absent_ids: set[int]) -> list[dict]:
    """Per family: true number of present (inspectable) instances vs the number
    predicted PRESENT. UNCERTAIN is not counted as detected."""
    fams: dict[str, list] = {}
    for cr in result.components:
        if cr.component.inspectable:
            fams.setdefault(cr.component.family, []).append(cr)
    return [{"image": result.real_file, "test_case": result.test_case, "family": f,
             "true_present": sum(c.component.stencil not in absent_ids for c in crs),
             "pred_present": sum(c.verdict.status.value == "PRESENT" for c in crs),
             "true_missing": sum(c.component.stencil in absent_ids for c in crs),
             "pred_missing": sum(c.verdict.status.value == "ABSENT" for c in crs)}
            for f, crs in sorted(fams.items())]


def counting_metrics(rows: list[dict]) -> dict:
    if not rows:
        return {}
    images = sorted({(r["test_case"], r["image"]) for r in rows})
    per_img = [all(r["true_present"] == r["pred_present"] for r in rows if (r["test_case"], r["image"]) == im)
               for im in images]
    return {
        "n_family_counts": len(rows),
        "family_present_count_exact": round(float(np.mean([r["true_present"] == r["pred_present"] for r in rows])), 4),
        "family_missing_count_exact": round(float(np.mean([r["true_missing"] == r["pred_missing"] for r in rows])), 4),
        "present_count_mae": round(float(np.mean([abs(r["true_present"] - r["pred_present"]) for r in rows])), 4),
        "images_all_counts_exact": f"{sum(per_img)}/{len(per_img)}",
    }


def image_level(result: InspectionResult, absent_ids: set[int]) -> dict:
    """Test-case-level outcome: does the overall verdict flag a defective
    assembly (FAIL or REVIEW) exactly when something is missing?"""
    from .quality_index import assembly_quality

    flagged = not result.overall_status.startswith("PASS")
    q = assembly_quality(result)
    return {"test_case": result.test_case, "image": result.real_file,
            "gt_defective": bool(absent_ids), "overall_status": result.overall_status,
            "flagged": flagged, "correct": flagged == bool(absent_ids),
            "aqi": q.aqi, "aqi_grade": q.grade,
            # A defective assembly must never get an ACCEPT grade.
            "aqi_defect_accepted": bool(absent_ids) and q.grade.startswith("ACCEPT")}


def _run_record(res: InspectionResult, t: float | None = None) -> dict:
    r = res.registration
    return {"test_case": res.test_case, "image": res.real_file, "registration": r.status.value,
            "method": r.method, "edge_score": round(r.edge_score, 4), "reproj_median_px": r.reproj_median,
            "time_s": round(res.timings["total"] if t is None else t, 2)}


def run_evaluation(dataset_root: Path, out_root: Path, work_scale: float | None = None,
                   synthetic: bool = True, geometry: bool = True) -> dict:
    """Calibration and real held-out tracks (plus the PS2 geometry check).

    * ``calibration_fit`` - track 1: TestCase1 BG_00 + its synthetic removals
      and openings. Thresholds were derived from it; transparency only.
    * ``real_held_out_<case>`` / ``real_held_out_all`` - track 2: the
      supplied photographs other than the calibration photo, real pixels only.
    * ``geometry`` - Problem Statement 2: known synthetic shifts / scalings.

    Synthetic defects and stress tests built from held-out photos are tracks
    3 and 4 (``evaluation_suite.run_suite``). Tracks are never pooled.
    """
    cfg = InspectAIConfig()
    if work_scale:
        cfg.preprocess.work_scale = work_scale
    pipe = InspectionPipeline(cfg)
    gt = load_ground_truth()
    cases = discover_dataset(dataset_root)
    groups: dict[str, list[dict]] = {}
    counts: dict[str, list[dict]] = {}
    image_rows, runs, skipped, geo_rows = [], [], [], []

    def add(group: str, rows: list[dict], crow: list[dict]):
        groups.setdefault(group, []).extend(rows)
        counts.setdefault(group, []).extend(crow)

    for case, images in gt.items():
        if case.startswith("_") or case not in cases:
            continue
        tc = cases[case]
        for img, lab in images.items():
            rp = next((p for p in tc.real_paths if p.name == img), None)
            if rp is None:
                raise FileNotFoundError(f"ground truth lists {case}/{img}, which is not in the dataset")
            absent = set(lab["absent"])
            res = pipe.run(tc, rp)
            calib = (case, img) in CALIBRATION_IMAGES
            grp = "calibration_fit" if calib else f"real_held_out_{case}"
            add(grp, score_result(res, absent), counting_rows(res, absent))
            image_rows.append({**image_level(res, absent), "set": "calibration" if calib else "real_held_out"})
            runs.append(_run_record(res))
            if img != tc.baseline_real.name:
                continue
            base = load_color(rp)
            testable, not_testable = removable_stacks(res)
            skipped += [{"test_case": case, "stencils": sorted(g),
                         "reason": "on the assembly outline: no faithful 2D fill possible"} for g in not_testable]
            testable = [g for g in testable if not g & absent]  # only parts verified PRESENT
            # Synthetic tests built from a held-out photo belong to the separate
            # synthetic-defect track (evaluation_suite.py); here only the
            # calibration photo's own removals / openings (calibration track).
            if synthetic and calib:
                for g in testable:
                    t0 = time.perf_counter()
                    name = f"{rp.stem}__synthetic_remove_{'_'.join(map(str, sorted(g)))}"
                    sres = pipe.run(tc, rp, real_image=remove_component(base, res, g), real_name=name)
                    # Parts already missing in the baseline are scored once (supplied set).
                    rows = [r for r in score_result(sres, g) if r["stencil"] not in absent]
                    add("calibration_fit", rows, counting_rows(sres, g | absent))
                    runs.append(_run_record(sres, time.perf_counter() - t0))
                    del sres
                # Synthetic empty openings (stack removed, round hole drawn).
                for g in testable:
                    for tgt in opening_targets(res, g):
                        for vname, f, boss in OPENING_VARIANTS:
                            t0 = time.perf_counter()
                            name = f"{rp.stem}__synthetic_opening_{tgt}_{vname}"
                            sres = pipe.run(tc, rp, real_image=synthesize_opening(base, res, g, tgt, f, boss_frac=boss),
                                            real_name=name)
                            rows = [r for r in score_result(sres, g) if r["stencil"] not in absent]
                            add("calibration_fit", rows, counting_rows(sres, g | absent))
                            runs.append(_run_record(sres, time.perf_counter() - t0))
                            del sres
            if geometry and testable:
                rows, gruns = run_geometry_evaluation(pipe, tc, res, testable)
                geo_rows += rows
                runs += gruns
            del base, res

    # Real held-out photographs only: never pooled with calibration or synthetic data.
    held = [r for k, v in groups.items() if k.startswith("real_held_out") for r in v]
    held_counts = [r for k, v in counts.items() if k.startswith("real_held_out") for r in v]
    report = {
        "metrics": {**{k: metrics(v) for k, v in sorted(groups.items())},
                    "real_held_out_all": metrics(held)},
        "confidence_reliability": {**{k: confidence_reliability(v) for k, v in sorted(groups.items())},
                                   "real_held_out_all": confidence_reliability(held)},
        "counting": {**{k: counting_metrics(v) for k, v in sorted(counts.items())},
                     "real_held_out_all": counting_metrics(held_counts)},
        "image_level": image_rows,
        "geometry": {"all": geometry_metrics(geo_rows),
                     **{c: geometry_metrics([r for r in geo_rows if r["test_case"] == c])
                        for c in sorted({r["test_case"] for r in geo_rows})}},
        "calibration_parameters": {k: getattr(cfg.verification, k) for k in (
            "edge_floor", "edge_ref", "completeness_floor", "completeness_ref", "peer_floor", "peer_ref",
            "size_gain_ref", "size_gain_floor", "inner_ref", "inner_floor", "shape_ref", "shape_floor", "present_threshold", "absent_threshold")},
        "registration_runs": runs,
        "synthetic_not_testable": skipped,
        "component_rows": {k: v for k, v in sorted(groups.items())},
        "geometry_rows": geo_rows,
        "notes": [
            "Positive class = ABSENT. UNCERTAIN never counts as a correct ABSENT detection; "
            "'missing_flagged_recall' counts ABSENT or UNCERTAIN (sent to a human).",
            "Tracks: calibration_fit (TestCase1/BG_00.png + synthetic removals and openings from it; thresholds "
            "fitted here) and real_held_out_* (supplied photographs only). Synthetic-defect and stress tracks are in "
            "evaluation_suite.md. Tracks are never pooled.",
            "Independence: TestCase1 held-out photos are edited copies of the calibration exposure; TestCase2 is the "
            "only independently photographed assembly (8 inspectable parts). The size and shape stages were "
            "designed after the held-out failures had been inspected, so held-out results are not fully independent.",
            "Supplied-photo labels: evaluation/ground_truth.json (developer-verified; method recorded there).",
            "Synthetic removals: whole fastener stacks erased at their detected placement (grown convex hull) and "
            "filled by harmonic interpolation + matching texture noise; labels known by construction. Parts "
            "already missing in a baseline are scored once, in the supplied set.",
            "Synthetic empty openings (calibration photo only in this report): a stack is removed as above and a "
            "round hole is drawn concentric with the hexagonal fastener - clearance holes of 0.62 and 0.70 x the "
            "head, and a 0.66 hole in a raised boss of 0.92 x the head; that stack is ABSENT.",
            "Stacks on the assembly outline cannot be synthesised faithfully (synthetic_not_testable).",
            "Geometry (Problem Statement 2): each testable stack is cut out and pasted back shifted and/or "
            "scaled by a known amount. Errors are measured against the part's own baseline measurement; flags "
            "use the configured tolerances. Real as-built position/size deviations of the supplied photos are "
            "not annotated, so they cannot be scored.",
            "Small sample (5 photographs, 2 assemblies). Metrics describe this dataset only.",
        ],
    }
    d = Path(out_root) / "reports"
    d.mkdir(parents=True, exist_ok=True)
    (d / "evaluation.json").write_text(json.dumps(report, indent=2, default=_json_default), encoding="utf-8")
    (d / "evaluation.md").write_text(evaluation_markdown(report), encoding="utf-8")
    _write_csv(d / "evaluation_components.csv", [dict(r, group=k) for k, v in report["component_rows"].items() for r in v])
    _write_csv(d / "evaluation_geometry.csv", geo_rows)
    _write_csv(d / "evaluation_images.csv", image_rows)
    return report


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def _write_csv(path: Path, rows: list[dict]) -> None:
    import csv

    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _table(d: dict) -> list[str]:
    return ["| Metric | Value |", "|---|---|"] + [f"| {k} | {v} |" for k, v in d.items()]


def evaluation_markdown(rep: dict) -> str:
    L = ["# InspectAI Evaluation", "",
         "Calibration set: TestCase1/BG_00.png + synthetic removals from it. Everything else is held out.", "",
         "## Calibrated parameters", ""] + _table(rep["calibration_parameters"]) + [""]
    L += ["## Presence / absence (component level)", ""]
    for k, m in rep["metrics"].items():
        L += [f"### {k}", ""] + _table(m) + [""]
    L += ["## Confidence reliability (decisive verdicts)", "",
          "| Group | Confidence bin | n | Mean confidence | Share correct |", "|---|---|---|---|---|"]
    L += [f"| {g} | {b['bin']} | {b['n']} | {b['mean_confidence']} | {b['share_correct']} |"
          for g, bins in rep.get("confidence_reliability", {}).items() for b in bins if b["n"]]
    L += ["", "## Counting", ""]
    for k, m in rep["counting"].items():
        if m:
            L += [f"### {k}", ""] + _table(m) + [""]
    L += ["## Test-case level (overall verdict and Assembly Quality Index)", "",
          "| Set | Case | Image | Defective (GT) | Overall status | Correct | AQI | AQI grade | Defect accepted |",
          "|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {r['set']} | {r['test_case']} | {r['image']} | {r['gt_defective']} | {r['overall_status']} | {r['correct']} "
          f"| {r.get('aqi')} | {r.get('aqi_grade')} | {r.get('aqi_defect_accepted')} |"
          for r in rep["image_level"]]
    L += ["", "## Geometric inspection (Problem Statement 2)", ""]
    for k, m in rep["geometry"].items():
        if m:
            L += [f"### {k}", ""] + _table(m) + [""]
    L += ["## Errors and uncertain results", "", "| Group | Image | ID | Name | GT | Prediction | Reason | Score |",
          "|---|---|---|---|---|---|---|---|"]
    L += [f"| {g} | {r['image']} | {r['stencil']} | {r['name']} | {r['gt']} | {r['pred']} | {r.get('reason', '')} | {r['score']} |"
          for g, rows in rep["component_rows"].items() for r in rows if r["gt"] != r["pred"]] or ["| - | none | | | | | | |"]
    L += ["", "## Not synthetically testable", ""]
    L += [f"- {r['test_case']}: {r['stencils']} - {r['reason']}" for r in rep["synthetic_not_testable"]] or ["- none"]
    L += ["", "## Registration", "", "| Case | Image | Status | Method | Edge score | Time (s) |",
          "|---|---|---|---|---|---|"]
    L += [f"| {r['test_case']} | {r['image']} | {r['registration']} | {r['method']} | {r['edge_score']} | {r['time_s']} |"
          for r in rep["registration_runs"]]
    L += ["", "## Notes", ""] + [f"- {n}" for n in rep["notes"]]
    return "\n".join(L)
