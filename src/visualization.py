"""Annotated visual outputs (Module H).

Colour conventions (BGR): green = PRESENT, red = ABSENT, orange = UNCERTAIN,
blue = CAD reference, yellow = position/dimension warning, grey = not
inspectable in this view.
"""

from __future__ import annotations

from collections.abc import Iterable

import cv2
import numpy as np

from .geometric_inspection import GeoStatus
from .image_registration import warp_points, work_to_original
from .mask_processor import component_colors
from .verification_engine import Status

GREEN = (60, 190, 60)
RED = (40, 40, 230)
ORANGE = (0, 150, 255)
BLUE = (230, 140, 30)
YELLOW = (0, 225, 255)
GREY = (150, 150, 150)
WHITE = (255, 255, 255)

STATUS_COLOR = {Status.PRESENT: GREEN, Status.ABSENT: RED, Status.UNCERTAIN: ORANGE}


def _font(img: np.ndarray) -> tuple[float, int]:
    w = img.shape[1]
    return max(0.45, w / 3400), max(1, int(round(w / 1300)))


def draw_label(img: np.ndarray, text: str, org: tuple[int, int], color, bg=(25, 25, 30)) -> None:
    fs, th = _font(img)
    (tw, tht), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
    x, y = int(org[0]), int(org[1])
    x = int(np.clip(x, 0, img.shape[1] - tw - 6))
    y = int(np.clip(y, tht + 6, img.shape[0] - 4))
    cv2.rectangle(img, (x, y - tht - 6), (x + tw + 6, y + base - 2), bg, -1)
    cv2.rectangle(img, (x, y - tht - 6), (x + tw + 6, y + base - 2), color, max(1, th // 2))
    cv2.putText(img, text, (x + 3, y - 3), cv2.FONT_HERSHEY_SIMPLEX, fs, color, th, cv2.LINE_AA)


def short_name(name: str, n: int = 22) -> str:
    return name if len(name) <= n else name[: n - 1] + "…"


def placed_contour(cr, scale: float, use_detection: bool = True) -> np.ndarray | None:
    """CAD contour of a component mapped into the real photo (original px)."""
    c = cr.component
    if c.contour is None:
        return None
    pts = c.contour.reshape(-1, 2).astype(np.float64)
    d = cr.detection
    if d is None:
        return None
    if use_detection:
        ev = d.evidence
        M = cv2.getRotationMatrix2D(c.centroid, ev.angle, ev.scale)
        pts = pts @ M[:, :2].T + M[:, 2]
        pts += np.array(ev.offset_work) / scale
    H = work_to_original(d.H_work, scale)
    return warp_points(H, pts)


def placed_mask(cr, scale: float, shape: tuple[int, int], use_detection: bool = True) -> np.ndarray:
    """The component's own CAD pixels (holes respected, e.g. a washer ring)
    mapped into the photo (original px) at its detected placement."""
    c = cr.component
    out = np.zeros(shape, np.uint8)
    if c.mask_crop is None or cr.detection is None:
        return out
    x, y, w, h = c.bbox
    sub = c.mask_window(x, y, w, h).astype(np.uint8)
    cnts, hier = cv2.findContours(sub, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is None:
        return out
    ev = cr.detection.evidence
    M = cv2.getRotationMatrix2D(c.centroid, ev.angle, ev.scale) if use_detection else np.eye(2, 3)
    off = np.array(ev.offset_work) / scale if use_detection else np.zeros(2)
    H = work_to_original(cr.detection.H_work, scale)
    for cnt, hi in zip(cnts, hier[0]):
        pts = cnt.reshape(-1, 2).astype(np.float64) + [x, y]
        pts = pts @ M[:, :2].T + M[:, 2] + off
        poly = np.round(warp_points(H, pts)).astype(np.int32)
        cv2.fillPoly(out, [poly], 0 if hi[3] >= 0 else 255)  # hole if it has a parent
    return out


def expected_contour_real(cr, scale: float) -> np.ndarray | None:
    return placed_contour(cr, scale, use_detection=False)


def _poly(img, pts, color, thickness, fill_alpha=0.0):
    p = np.round(pts).astype(np.int32).reshape(-1, 1, 2)
    if fill_alpha > 0:
        ov = img.copy()
        cv2.fillPoly(ov, [p], color)
        cv2.addWeighted(ov, fill_alpha, img, 1 - fill_alpha, 0, dst=img)
    cv2.polylines(img, [p], True, color, thickness, cv2.LINE_AA)


def cad_segmentation_overlay(cad: np.ndarray, labels: np.ndarray, components, alpha: float = 0.55,
                             show_ids: bool = True) -> np.ndarray:
    """Every JSON component's mask in a distinct colour, with stencil IDs."""
    out = cad.copy()
    cols = component_colors(max(int(labels.max()) + 1, 2))
    col_img = cols[labels % len(cols)]
    m = labels > 0
    out[m] = (alpha * col_img[m] + (1 - alpha) * out[m]).astype(np.uint8)
    if show_ids:
        for c in components:
            if c.centroid is None or not c.inspectable:
                continue
            draw_label(out, str(c.stencil), (int(c.centroid[0]), int(c.centroid[1])), WHITE)
    return out


def annotate_cad(cad: np.ndarray, result, visible: Iterable[int] | None = None,
                 by_status: bool = True) -> np.ndarray:
    """CAD rendering with component outlines (blue reference, or status colour)."""
    out = cad.copy()
    vis = set(visible) if visible is not None else None
    _, th = _font(out)
    for cr in result.components:
        c = cr.component
        if c.contour is None or not c.inspectable or (vis is not None and c.stencil not in vis):
            continue
        col = STATUS_COLOR[cr.verdict.status] if by_status else BLUE
        _poly(out, c.contour.reshape(-1, 2), col, th + 1, 0.18)
        x, y, w, h = c.bbox
        draw_label(out, f"{c.stencil} {short_name(c.name)}", (x, y - 4), col)
    return out


def annotate_real(real: np.ndarray, result, scale: float, visible: Iterable[int] | None = None,
                  show_labels: bool = True) -> np.ndarray:
    """Photo with every inspected component at its detected placement:
    green PRESENT, red ABSENT (drawn at the expected location), orange
    UNCERTAIN, yellow arrow for a positional warning."""
    out = real.copy()
    vis = set(visible) if visible is not None else None
    _, th = _font(out)
    for cr in result.components:
        c = cr.component
        if not c.inspectable or cr.detection is None or (vis is not None and c.stencil not in vis):
            continue
        st = cr.verdict.status
        col = STATUS_COLOR[st]
        exp = expected_contour_real(cr, scale)
        if st is Status.ABSENT:
            if exp is not None:
                _poly(out, exp, RED, th + 2, 0.35)
            anchor = exp
        else:
            det = placed_contour(cr, scale)
            if det is not None:
                _poly(out, det, col, th + 1, 0.15)
            anchor = det
        g = cr.geometry
        if g.status in (GeoStatus.POSITION_WARNING, GeoStatus.POSITION_AND_DIMENSION_WARNING,
                        GeoStatus.DIMENSION_WARNING) and exp is not None:
            _poly(out, exp, YELLOW, max(1, th // 2))
            e = warp_points(work_to_original(cr.detection.H_work, scale), np.array([c.centroid]))[0]
            d = cr.detection.detected_centroid_real
            cv2.arrowedLine(out, tuple(np.round(e).astype(int)), tuple(np.round(d).astype(int)),
                            YELLOW, th + 1, cv2.LINE_AA, tipLength=0.3)
        if show_labels and anchor is not None:
            x0, y0 = anchor.min(0)
            tag = st.value if g.status in (GeoStatus.WITHIN_TOLERANCE, GeoStatus.NOT_MEASURED) else f"{st.value} !"
            draw_label(out, f"{c.stencil} {short_name(c.name, 16)} {tag}", (int(x0), int(y0) - 4), col)
    return out


def missing_visualization(real: np.ndarray, result, scale: float) -> np.ndarray:
    """Dimmed photo; ABSENT parts in red, UNCERTAIN in orange."""
    out = (real.astype(np.float32) * 0.45).astype(np.uint8)
    _, th = _font(out)
    for cr in result.components:
        if not cr.component.inspectable or cr.detection is None:
            continue
        st = cr.verdict.status
        if st is Status.PRESENT:
            continue
        exp = expected_contour_real(cr, scale)
        if exp is None:
            continue
        col = STATUS_COLOR[st]
        _poly(out, exp, col, th + 3, 0.45)
        x0, y0 = exp.min(0)
        draw_label(out, f"{'MISSING' if st is Status.ABSENT else 'CHECK'}: {cr.component.name}",
                   (int(x0), int(y0) - 6), col)
    return out


def deviation_visualization(real: np.ndarray, result, scale: float, magnify: float = 3.0) -> np.ndarray:
    """Position deviation vectors (magnified) from expected to detected centroid."""
    out = (real.astype(np.float32) * 0.6).astype(np.uint8)
    _, th = _font(out)
    for cr in result.components:
        g = cr.geometry
        if g.position_dev_px is None or cr.detection is None:
            continue
        c = cr.component
        H = work_to_original(cr.detection.H_work, scale)
        e = warp_points(H, np.array([c.centroid]))[0]
        d = np.array(cr.detection.detected_centroid_real)
        tip = e + (d - e) * magnify
        warn = g.status is not GeoStatus.WITHIN_TOLERANCE
        col = YELLOW if warn else GREEN
        cv2.circle(out, tuple(np.round(e).astype(int)), th * 4, BLUE, -1, cv2.LINE_AA)
        cv2.arrowedLine(out, tuple(np.round(e).astype(int)), tuple(np.round(tip).astype(int)), col,
                        th + 1, cv2.LINE_AA, tipLength=0.25)
        draw_label(out, f"{c.stencil}: {g.position_dev_px:.0f}px", tuple(np.round(e + [12, -12]).astype(int)), col)
    return out


def registration_overlay(real: np.ndarray, label_work: np.ndarray, H_work: np.ndarray, scale: float) -> np.ndarray:
    """CAD component boundaries (blue) warped onto the photo with the selected
    registration transform - a direct visual check of alignment quality."""
    out = real.copy()
    lab = label_work
    b = np.zeros(lab.shape, bool)
    b[:, 1:] |= lab[:, 1:] != lab[:, :-1]
    b[1:, :] |= lab[1:, :] != lab[:-1, :]
    ys, xs = np.nonzero(b)
    pts = warp_points(work_to_original(H_work, scale), np.stack([xs, ys], 1) / scale)
    pts = np.round(pts).astype(int)
    ok = (pts[:, 0] >= 0) & (pts[:, 0] < out.shape[1]) & (pts[:, 1] >= 0) & (pts[:, 1] < out.shape[0])
    pts = pts[ok]
    k = max(1, out.shape[1] // 1500)
    for dy in range(-k + 1, k):
        for dx in range(-k + 1, k):
            yy = np.clip(pts[:, 1] + dy, 0, out.shape[0] - 1)
            xx = np.clip(pts[:, 0] + dx, 0, out.shape[1] - 1)
            out[yy, xx] = BLUE
    return out


def highlight_component(img: np.ndarray, contour_pts: np.ndarray | None, color, label: str) -> np.ndarray:
    out = (img.astype(np.float32) * 0.55).astype(np.uint8)
    if contour_pts is None:
        return out
    _, th = _font(out)
    _poly(out, contour_pts, color, th + 3, 0.30)
    x0, y0 = contour_pts.min(0)
    draw_label(out, label, (int(x0), int(y0) - 6), color)
    return out


def side_by_side(left: np.ndarray, right: np.ndarray, titles: tuple[str, str] = ("CAD", "Real")) -> np.ndarray:
    h = max(left.shape[0], right.shape[0])

    def fit(im):
        s = h / im.shape[0]
        return cv2.resize(im, (int(im.shape[1] * s), h))

    a, b = fit(left), fit(right)
    gap = np.full((h, max(8, h // 150), 3), 30, np.uint8)
    out = np.hstack([a, gap, b])
    draw_label(out, titles[0], (10, 40 + h // 40), BLUE)
    draw_label(out, titles[1], (a.shape[1] + gap.shape[1] + 10, 40 + h // 40), GREEN)
    return out


def crop_to(img: np.ndarray, bbox: tuple[int, int, int, int], pad: int = 40) -> np.ndarray:
    x, y, w, h = bbox
    x0, y0 = max(0, x - pad), max(0, y - pad)
    return img[y0 : y + h + pad, x0 : x + w + pad]


def downscale(img: np.ndarray, max_w: int = 1600) -> np.ndarray:
    if img.shape[1] <= max_w:
        return img
    s = max_w / img.shape[1]
    return cv2.resize(img, (max_w, int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)


def to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def outlined_crop(img: np.ndarray, bbox, contour: np.ndarray | None, color) -> np.ndarray:
    """Crop around ``bbox`` (25 % margin) and draw ``contour`` on the crop only
    (no full-image copy)."""
    x, y, w, h = bbox
    pad = max(12, int(0.25 * max(w, h)))
    x0, y0 = max(0, x - pad), max(0, y - pad)
    crop = img[y0:y + h + pad, x0:x + w + pad].copy()
    if contour is not None and len(contour):
        pts = (np.asarray(contour, np.float64) - (x0, y0)).round().astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(crop, [pts], True, color, max(2, crop.shape[1] // 150), cv2.LINE_AA)
    return crop


def component_crop_sheet(cad: np.ndarray, real: np.ndarray, result, scale: float,
                         tile_h: int = 200, per_row: int = 4) -> np.ndarray:
    """Contact sheet: for every inspectable component, the CAD crop (blue
    outline) next to the photo crop at the detected placement (status colour)."""
    tiles = []
    for cr in result.components:
        c = cr.component
        if not c.inspectable or c.contour is None:
            continue
        a = outlined_crop(cad, c.bbox, c.contour.reshape(-1, 2), BLUE)
        b = outlined_crop(real, c.bbox, placed_contour(cr, scale) if cr.detection else None,
                          STATUS_COLOR[cr.verdict.status])
        pair = np.hstack([cv2.resize(a, (max(1, int(a.shape[1] * tile_h / a.shape[0])), tile_h)),
                          cv2.resize(b, (max(1, int(b.shape[1] * tile_h / b.shape[0])), tile_h))])
        bar = np.full((28, pair.shape[1], 3), 20, np.uint8)
        cv2.putText(bar, f"{c.stencil} {c.name[:28]} {cr.verdict.status.value}", (6, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, STATUS_COLOR[cr.verdict.status], 1, cv2.LINE_AA)
        tiles.append(np.vstack([bar, pair]))
    if not tiles:
        return np.full((tile_h, tile_h, 3), 20, np.uint8)
    w = max(t.shape[1] for t in tiles)
    tiles = [np.hstack([t, np.full((t.shape[0], w - t.shape[1], 3), 20, np.uint8)]) for t in tiles]
    rows = []
    for i in range(0, len(tiles), per_row):
        r = tiles[i:i + per_row]
        r += [np.full_like(tiles[0], 20)] * (per_row - len(r))
        rows.append(np.hstack(r))
    return np.vstack(rows)


# ----------------------------------------------------------------- heatmaps

# Severity weights for the defect heatmap (display only; not used for any decision).
SEVERITY = {"ABSENT": 1.0, "UNCERTAIN": 0.6, "WARNING": 0.35}


def _severity_ramp(v: np.ndarray) -> np.ndarray:
    """0 -> transparent, low -> amber, high -> red (BGR)."""
    amber = np.array([0, 150, 255], np.float32)
    red = np.array([40, 40, 220], np.float32)
    t = np.clip(v, 0, 1)[..., None]
    return amber * (1 - t) + red * t


def _overlay_heat(base: np.ndarray, heat: np.ndarray, gain: float = 0.75) -> np.ndarray:
    grey = cv2.cvtColor(cv2.cvtColor(base, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR).astype(np.float32)
    grey = grey * 0.55 + 90
    a = (np.clip(heat, 0, 1) * gain)[..., None]
    out = grey * (1 - a) + _severity_ramp(heat) * a
    return np.clip(out, 0, 255).astype(np.uint8)


def component_severity(cr, pos_tol: float, dim_tol: float) -> float:
    """Display severity of one inspectable component (0 = verified, in tolerance)."""
    st = cr.verdict.status
    if st is Status.ABSENT:
        return SEVERITY["ABSENT"]
    if st is Status.UNCERTAIN:
        return SEVERITY["UNCERTAIN"]
    g = cr.geometry
    if g.status not in (GeoStatus.WITHIN_TOLERANCE, GeoStatus.NOT_MEASURED):
        r = max((g.position_dev_px or 0) / pos_tol, (g.diag_dev_pct or 0) / dim_tol)
        return SEVERITY["WARNING"] * min(1.6, r) / 1.6 + 0.15
    return 0.0


def defect_heatmap(real: np.ndarray, result, scale: float, pos_tol: float = 40.0, dim_tol: float = 10.0
                   ) -> np.ndarray:
    """Where the problems are: each missing / review / out-of-tolerance part
    spreads its severity over its expected area (soft blob), on a dimmed
    photo. Severity weights are for display only."""
    h, w = real.shape[:2]
    heat = np.zeros((h, w), np.float32)
    labels = []
    for cr in result.components:
        if not cr.component.inspectable or cr.detection is None:
            continue
        s = component_severity(cr, pos_tol, dim_tol)
        if s <= 0:
            continue
        m = placed_mask(cr, scale, (h, w), use_detection=cr.verdict.status is Status.PRESENT)
        if not m.any():
            continue
        x, y, bw, bh = cv2.boundingRect(m)
        sig = max(6.0, 0.35 * max(bw, bh))
        blob = cv2.GaussianBlur((m > 0).astype(np.float32), (0, 0), sig)
        blob /= max(1e-6, float(blob.max()))
        heat = np.maximum(heat, blob * s)
        labels.append((cr, x, y, s))
    out = _overlay_heat(real, heat)
    for cr, x, y, s in labels:
        tag = "MISSING" if cr.verdict.status is Status.ABSENT else "REVIEW" if cr.verdict.status is Status.UNCERTAIN \
            else "DEVIATION"
        draw_label(out, f"{tag} {cr.component.stencil}", (x, max(12, y - 6)), RED if s >= 0.9 else ORANGE)
    return out


def cad_frequency_heatmap(cad: np.ndarray, labels: np.ndarray, rates: dict[int, float],
                          names: dict[int, str] | None = None) -> np.ndarray:
    """Recurring defects across many inspections, drawn on the CAD image:
    each component's area is coloured by its defect rate (e.g. missing rate +
    0.5 x review rate). ``labels`` is the full-resolution stencil image."""
    h, w = cad.shape[:2]
    heat = np.zeros((h, w), np.float32)
    for s, r in rates.items():
        if r <= 0:
            continue
        m = (labels == s).astype(np.float32)
        if not m.any():
            continue
        ys, xs = np.nonzero(m)
        sig = max(5.0, 0.2 * max(np.ptp(xs), np.ptp(ys)))
        blob = cv2.GaussianBlur(m, (0, 0), sig)
        blob /= max(1e-6, float(blob.max()))
        heat = np.maximum(heat, blob * min(1.0, r))
    out = _overlay_heat(cad, heat, 0.85)
    for s, r in sorted(rates.items(), key=lambda kv: -kv[1]):
        if r <= 0:
            continue
        ys, xs = np.nonzero(labels == s)
        if len(xs):
            nm = short_name((names or {}).get(s, ""), 16)
            draw_label(out, f"{s} {nm} {r:.0%}", (int(xs.min()), max(12, int(ys.min()) - 6)),
                       RED if r >= 0.5 else ORANGE)
    return out


def blend_cad_on_photo(cad: np.ndarray, real: np.ndarray, H_original: np.ndarray, alpha: float) -> np.ndarray:
    """The CAD render warped into the photograph with the registration
    homography and blended with opacity ``alpha`` (0 = photo, 1 = CAD)."""
    h, w = real.shape[:2]
    warped = cv2.warpPerspective(cad, H_original, (w, h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    valid = cv2.warpPerspective(np.ones(cad.shape[:2], np.uint8), H_original, (w, h)) > 0
    out = real.astype(np.float32)
    out[valid] = out[valid] * (1 - alpha) + warped[valid].astype(np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)
