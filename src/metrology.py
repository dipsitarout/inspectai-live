"""Physical (millimetre) measurement from a reference calibration.

InspectAI reports millimetres **only** when a reference calibration for the
photograph is supplied; otherwise every value stays in registered pixels and
the result says ``NOT_CALIBRATED``. The supplied dataset contains no camera
calibration and no reference measurement, so out of the box nothing is
converted. No millimetre value is ever derived from assumed nominal sizes.

Calibration file: ``calibration/metrology/<TestCase>.json`` (see
``calibration/metrology/README.md``)::

    {
      "test_case": "TestCase2",
      "images": ["BG_00.png"],             # photos taken from this camera pose
      "method": "plane_homography",        # or "two_point_scale"
      "plane": "front face of the side cover",
      "points": [ {"image_px": [x, y], "plane_mm": [X, Y]}, ... ],   # >= 4 (2 for a scale)
      "pick_sigma_px": 1.5,                 # std. dev. of picking a point in the photo
      "reference_sigma_mm": 0.05,          # std. dev. of the reference coordinates
      "camera_matrix": [[fx,0,cx],[0,fy,cy],[0,0,1]],   # optional (lens distortion)
      "dist_coeffs": [k1, k2, p1, p2, k3],               # optional
      "source": "who measured it, with what instrument, when"
    }

Method
------
* **Perspective correction.** ``plane_homography`` fits an image -> plane (mm)
  homography to >= 4 reference points (least squares; the RMS residual is
  reported and enters the uncertainty). Points are undistorted first when
  camera intrinsics are given. ``two_point_scale`` assumes a fronto-parallel
  view (one scale factor) and is only acceptable for small fields.
* **Mapping a part.** CAD-frame centroids are mapped into the photo through
  the part's own registration homography, then onto the reference plane.
  Sizes are mapped with the local Jacobian of the composite mapping at the
  part, so perspective foreshortening is corrected locally.
* **Uncertainty** (expanded, k = 2): Monte-Carlo propagation of the picking
  and reference errors (re-fitting the mapping per sample) and of the
  measurement resolution (position quantisation ``1/work_scale`` px, size
  step), combined in quadrature with the homography RMS residual.
  Registration error of the CAD model is *not* included: it is unknown
  without independent ground truth, so the stated uncertainty is a lower
  bound for the CAD-relative deviation.
* **Validity.** Points outside the area covered by the reference points
  (convex hull, 5 % margin) are not converted (no extrapolation). Parts that
  stand off the reference plane have parallax; their values are flagged.
* **Decision rules** (ISO 14253-1 style), per measurand with tolerance T,
  deviation d and expanded uncertainty U::

      |d| + U <= T  -> CONFORMS
      |d| - U >  T  -> DOES_NOT_CONFORM
      otherwise     -> INCONCLUSIVE (inside the uncertainty zone)
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config import PROJECT_ROOT

METROLOGY_DIR = PROJECT_ROOT / "calibration" / "metrology"
N_SAMPLES = 300
K_COVERAGE = 2.0


class MetrologyError(ValueError):
    pass


@dataclass
class MetrologyCalibration:
    test_case: str
    images: list[str]
    method: str
    image_px: np.ndarray  # (N, 2) photo original px
    plane_mm: np.ndarray  # (N, 2)
    pick_sigma_px: float = 1.0
    reference_sigma_mm: float = 0.05
    camera_matrix: np.ndarray | None = None
    dist_coeffs: np.ndarray | None = None
    plane: str = ""
    source: str = ""
    path: str = ""

    @classmethod
    def from_dict(cls, d: dict, path: str = "") -> "MetrologyCalibration":
        pts = d.get("points") or []
        method = d.get("method", "plane_homography")
        need = 4 if method == "plane_homography" else 2 if method == "two_point_scale" else None
        if need is None:
            raise MetrologyError(f"unknown method {method!r}")
        if len(pts) < need:
            raise MetrologyError(f"{method} needs >= {need} reference points, got {len(pts)}")
        img = np.array([p["image_px"] for p in pts], np.float64)
        mm = np.array([p["plane_mm"] for p in pts], np.float64)
        if img.shape != (len(pts), 2) or mm.shape != (len(pts), 2):
            raise MetrologyError("each point needs image_px [x, y] and plane_mm [X, Y]")
        K = d.get("camera_matrix")
        D = d.get("dist_coeffs")
        cal = cls(d.get("test_case", ""), list(d.get("images", [])), method, img, mm,
                  float(d.get("pick_sigma_px", 1.0)), float(d.get("reference_sigma_mm", 0.05)),
                  None if K is None else np.array(K, np.float64), None if D is None else np.array(D, np.float64),
                  d.get("plane", ""), d.get("source", ""), path)
        if not cal.source:
            raise MetrologyError("a metrology calibration must state its source (who measured, instrument, date)")
        return cal

    def applies_to(self, image: str) -> bool:
        return not self.images or image in self.images


def load_calibration(test_case: str, image: str, root: Path = METROLOGY_DIR) -> MetrologyCalibration | None:
    """The calibration for this photo, or None. A malformed file raises."""
    p = Path(root) / f"{test_case}.json"
    if not p.exists():
        return None
    cal = MetrologyCalibration.from_dict(json.loads(p.read_text(encoding="utf-8")), str(p))
    return cal if cal.applies_to(image) else None


class PlaneMapper:
    """Image (original px) -> reference plane (mm)."""

    def __init__(self, cal: MetrologyCalibration, image_px: np.ndarray | None = None,
                 plane_mm: np.ndarray | None = None):
        self.cal = cal
        img = cal.image_px if image_px is None else image_px
        mm = cal.plane_mm if plane_mm is None else plane_mm
        u = self._undistort(img)
        if cal.method == "plane_homography":
            H, _ = cv2.findHomography(u, mm, 0)
            if H is None:
                raise MetrologyError("degenerate reference points (collinear?)")
            self.H = H
        else:
            d_img = np.linalg.norm(u[1] - u[0])
            d_mm = np.linalg.norm(mm[1] - mm[0])
            if d_img < 1e-6:
                raise MetrologyError("two-point reference points coincide")
            s = d_mm / d_img
            self.H = np.array([[s, 0, 0], [0, s, 0], [0, 0, 1]], np.float64)
        pred = self._apply(u)
        self.rms_mm = float(np.sqrt(np.mean(np.sum((pred - mm) ** 2, axis=1))))
        hull = cv2.convexHull(cal.image_px.astype(np.float32))
        c = hull.reshape(-1, 2).mean(axis=0)
        self.hull = (c + 1.05 * (hull.reshape(-1, 2) - c)).astype(np.float32).reshape(-1, 1, 2)

    def _undistort(self, pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, np.float64).reshape(-1, 2)
        if self.cal.camera_matrix is None:
            return pts
        K = self.cal.camera_matrix
        D = self.cal.dist_coeffs if self.cal.dist_coeffs is not None else np.zeros(5)
        return cv2.undistortPoints(pts.reshape(-1, 1, 2), K, D, P=K).reshape(-1, 2)

    def _apply(self, u: np.ndarray) -> np.ndarray:
        return cv2.perspectiveTransform(u.reshape(-1, 1, 2), self.H).reshape(-1, 2)

    def to_mm(self, pts_img: np.ndarray) -> np.ndarray:
        return self._apply(self._undistort(pts_img))

    def covers(self, pt_img) -> bool:
        if self.cal.method == "two_point_scale":
            return True  # validity is the stated fronto-parallel assumption, reported in the note
        return cv2.pointPolygonTest(self.hull, (float(pt_img[0]), float(pt_img[1])), False) >= 0

    def jacobian(self, pt_img, h: float = 1.0) -> np.ndarray:
        """d(mm)/d(image px) at a point (central differences)."""
        x, y = float(pt_img[0]), float(pt_img[1])
        p = self.to_mm(np.array([[x + h, y], [x - h, y], [x, y + h], [x, y - h]]))
        return np.column_stack([(p[0] - p[1]) / (2 * h), (p[2] - p[3]) / (2 * h)])

    def perturbed(self, rng: np.random.Generator) -> "PlaneMapper":
        c = self.cal
        return PlaneMapper(c, c.image_px + rng.normal(0, c.pick_sigma_px, c.image_px.shape),
                           c.plane_mm + rng.normal(0, c.reference_sigma_mm, c.plane_mm.shape))


def _jac_h(H: np.ndarray, p) -> np.ndarray:
    """Jacobian of a homography at point p."""
    x, y = float(p[0]), float(p[1])
    w = H[2, 0] * x + H[2, 1] * y + H[2, 2]
    u = H[0, 0] * x + H[0, 1] * y + H[0, 2]
    v = H[1, 0] * x + H[1, 1] * y + H[1, 2]
    return np.array([[(H[0, 0] * w - u * H[2, 0]) / w ** 2, (H[0, 1] * w - u * H[2, 1]) / w ** 2],
                     [(H[1, 0] * w - v * H[2, 0]) / w ** 2, (H[1, 1] * w - v * H[2, 1]) / w ** 2]])


def _warp(H, p) -> np.ndarray:
    return cv2.perspectiveTransform(np.array([[p]], np.float64), H).reshape(2)


@dataclass
class PhysicalResult:
    stencil: int
    status: str  # NOT_CALIBRATED | NOT_MEASURED | OUTSIDE_REFERENCE_AREA | MEASURED
    position_dev_mm: float | None = None
    position_U_mm: float | None = None
    expected_diag_mm: float | None = None
    detected_diag_mm: float | None = None
    dimension_dev_mm: float | None = None  # signed: detected - expected
    dimension_U_mm: float | None = None
    position_decision: str | None = None  # CONFORMS | DOES_NOT_CONFORM | INCONCLUSIVE | NO_TOLERANCE
    dimension_decision: str | None = None
    note: str = ""

    def as_dict(self) -> dict:
        return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in asdict(self).items()}


def decide(dev: float, U: float, tol: float | None) -> str:
    if tol is None:
        return "NO_TOLERANCE"
    d = abs(dev)
    if d + U <= tol:
        return "CONFORMS"
    if d - U > tol:
        return "DOES_NOT_CONFORM"
    return "INCONCLUSIVE"


def _measure_once(mapper: PlaneMapper, Hc2i, exp_c, det_c, exp_wh, det_wh):
    e_img, d_img = _warp(Hc2i, exp_c), _warp(Hc2i, det_c)
    e_mm, d_mm = mapper.to_mm(np.array([e_img, d_img]))
    pos = float(np.linalg.norm(d_mm - e_mm))
    Je = mapper.jacobian(e_img) @ _jac_h(Hc2i, exp_c)
    Jd = mapper.jacobian(d_img) @ _jac_h(Hc2i, det_c)
    ed = float(np.linalg.norm(Je @ np.array([exp_wh[0], exp_wh[1]])))
    dd = float(np.linalg.norm(Jd @ np.array([det_wh[0], det_wh[1]])))
    return pos, ed, dd, e_img, d_img


def measure_physical(stencil: int, det, geo, mapper: PlaneMapper | None, work_scale: float,
                     size_step: float, tol_pos_mm: float | None, tol_dim_mm: float | None,
                     seed: int = 0) -> PhysicalResult:
    from .image_registration import work_to_original

    if mapper is None:
        return PhysicalResult(stencil, "NOT_CALIBRATED", note="no reference calibration: values in pixels only")
    if det is None or geo.position_dev_px is None:
        return PhysicalResult(stencil, "NOT_MEASURED", note=geo.note if geo is not None else "")
    Hc2i = work_to_original(det.H_work, work_scale)
    exp_c, det_c = det.expected_centroid, det.detected_centroid_cad
    exp_wh, det_wh = det.expected_size, det.detected_size
    pos, ed, dd, e_img, d_img = _measure_once(mapper, Hc2i, exp_c, det_c, exp_wh, det_wh)
    if not (mapper.covers(e_img) and mapper.covers(d_img)):
        return PhysicalResult(stencil, "OUTSIDE_REFERENCE_AREA",
                              note="part lies outside the area covered by the reference points; not extrapolated")
    rng = np.random.default_rng(seed)
    res_px = 1.0 / work_scale
    q_sigma = res_px / math.sqrt(12.0)  # position quantisation
    s_sigma = size_step / math.sqrt(12.0)  # relative size quantisation
    P, Dv = [], []
    for _ in range(N_SAMPLES):
        m = mapper.perturbed(rng)
        dc = (det_c[0] + rng.normal(0, q_sigma), det_c[1] + rng.normal(0, q_sigma))
        f = 1.0 + rng.normal(0, s_sigma)
        p, e2, d2, _, _ = _measure_once(m, Hc2i, exp_c, dc, exp_wh, (det_wh[0] * f, det_wh[1] * f))
        P.append(p)
        Dv.append(d2 - e2)
    U_pos = K_COVERAGE * math.sqrt(float(np.std(P)) ** 2 + mapper.rms_mm ** 2)
    U_dim = K_COVERAGE * math.sqrt(float(np.std(Dv)) ** 2 + mapper.rms_mm ** 2)
    note = (f"{mapper.cal.method} on '{mapper.cal.plane or 'reference plane'}' (fit RMS {mapper.rms_mm:.3f} mm); "
            "U excludes CAD-registration error; parts off the reference plane have parallax")
    if mapper.cal.method == "two_point_scale":
        note += "; two-point scale assumes a fronto-parallel view"
    return PhysicalResult(stencil, "MEASURED", pos, U_pos, ed, dd, dd - ed, U_dim,
                          decide(pos, U_pos, tol_pos_mm), decide(dd - ed, U_dim, tol_dim_mm), note)


def metrology_summary(cal: MetrologyCalibration | None, mapper: PlaneMapper | None) -> dict:
    if cal is None:
        return {"calibrated": False,
                "note": "No reference calibration for this photograph (calibration/metrology/<TestCase>.json). "
                        "All positions and sizes are in registered image pixels; no millimetre values are reported."}
    return {"calibrated": True, "method": cal.method, "plane": cal.plane, "source": cal.source, "file": cal.path,
            "n_reference_points": int(len(cal.image_px)), "fit_rms_mm": round(mapper.rms_mm, 4),
            "pick_sigma_px": cal.pick_sigma_px, "reference_sigma_mm": cal.reference_sigma_mm,
            "lens_model": "camera matrix + distortion" if cal.camera_matrix is not None else "none (pinhole assumed)",
            "coverage_factor_k": K_COVERAGE}
