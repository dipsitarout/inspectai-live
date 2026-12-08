"""CAD-to-real registration (Module C).

Strategy
--------
1. Detect SIFT (or AKAZE) keypoints on contrast-normalised images. CAD
   keypoints are restricted to the rendered object (dilated mask).
2. Match with Lowe's ratio test, then fit candidate models with RANSAC:
   homography (planar) and partial-affine/similarity (more stable for a 3-D
   object seen from nearly the same viewpoint).
3. When CAD and photo share a resolution, the identity transform is also a
   *hypothesis* - it is never assumed, only accepted if it scores best.
4. Every candidate is scored by **edge alignment**: the share of CAD component
   boundary pixels that land within a few pixels of a real image edge,
   corrected for chance (edge density). This is independent of the feature
   matches, so it also validates the RANSAC model.
5. Piecewise registration: for each large visible surface (panel component)
   a local homography is fitted from the matches on that surface and used
   for components on it when it aligns better than the global model.

A registration is RELIABLE / DEGRADED / FAILED. Downstream, ABSENT verdicts
are only allowed on reliable alignment.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum

import cv2
import numpy as np

from .config import RegistrationConfig
from .image_preprocessing import PreparedImage

logger = logging.getLogger(__name__)


class RegStatus(str, Enum):
    RELIABLE = "RELIABLE"
    DEGRADED = "DEGRADED"
    FAILED = "FAILED"


@dataclass
class Candidate:
    name: str
    H_work: np.ndarray  # 3x3, CAD work px -> real work px
    n_inliers: int = 0
    reproj_median: float | None = None
    reproj_rmse: float | None = None
    edge_score: float = 0.0  # chance-corrected, [-1, 1]
    raw_edge_score: float = 0.0
    valid: bool = True
    note: str = ""


@dataclass
class SurfaceRegistration:
    stencil: int
    name: str
    H_work: np.ndarray
    n_inliers: int
    edge_score: float
    global_edge_score: float
    used: bool


@dataclass
class RegistrationResult:
    status: RegStatus
    method: str
    H_work: np.ndarray
    work_scale: float
    reliability: float  # [0, 1]
    edge_score: float
    n_matches: int
    n_inliers: int
    reproj_median: float | None
    reproj_rmse: float | None
    candidates: list[Candidate] = field(default_factory=list)
    surfaces: list[SurfaceRegistration] = field(default_factory=list)
    match_vis_data: dict = field(default_factory=dict)
    messages: list[str] = field(default_factory=list)

    @property
    def H_original(self) -> np.ndarray:
        return work_to_original(self.H_work, self.work_scale)

    def H_for_surface(self, stencil: int | None) -> np.ndarray:
        for s in self.surfaces:
            if s.used and s.stencil == stencil:
                return s.H_work
        return self.H_work

    def summary(self) -> dict:
        return {
            "status": self.status.value,
            "method": self.method,
            "reliability": round(self.reliability, 4),
            "edge_alignment_score": round(self.edge_score, 4),
            "n_matches": self.n_matches,
            "n_inliers": self.n_inliers,
            "reprojection_median_px_work": _r(self.reproj_median),
            "reprojection_rmse_px_work": _r(self.reproj_rmse),
            "work_scale": self.work_scale,
            "H_original": np.round(self.H_original, 6).tolist(),
            "candidates": [
                {
                    "name": c.name,
                    "edge_score": round(c.edge_score, 4),
                    "n_inliers": c.n_inliers,
                    "reproj_median": _r(c.reproj_median),
                    "valid": c.valid,
                    "note": c.note,
                }
                for c in self.candidates
            ],
            "surfaces": [
                {
                    "stencil": s.stencil,
                    "name": s.name,
                    "n_inliers": s.n_inliers,
                    "edge_score": round(s.edge_score, 4),
                    "global_edge_score": round(s.global_edge_score, 4),
                    "used": s.used,
                }
                for s in self.surfaces
            ],
            "messages": self.messages,
        }


def _r(v, n=3):
    return None if v is None else round(float(v), n)


def work_to_original(H_work: np.ndarray, scale: float) -> np.ndarray:
    S = np.diag([scale, scale, 1.0])
    return np.linalg.inv(S) @ H_work @ S


def original_to_work(H_orig: np.ndarray, scale: float) -> np.ndarray:
    S = np.diag([scale, scale, 1.0])
    return S @ H_orig @ np.linalg.inv(S)


def warp_points(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def _create_detector(cfg: RegistrationConfig):
    if cfg.detector.upper() == "AKAZE":
        return cv2.AKAZE_create(), cv2.NORM_HAMMING
    return cv2.SIFT_create(nfeatures=cfg.max_features), cv2.NORM_L2


def detect_and_match(
    cad: PreparedImage,
    real: PreparedImage,
    cad_roi_mask: np.ndarray,
    cfg: RegistrationConfig,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Return matched point arrays (CAD, real) in work px and keypoint counts."""
    det, norm = _create_detector(cfg)
    kp1, d1 = det.detectAndCompute(cad.enhanced, cad_roi_mask)
    kp2, d2 = det.detectAndCompute(real.enhanced, None)
    if d1 is None or d2 is None or len(kp1) < 2 or len(kp2) < 2:
        return np.empty((0, 2)), np.empty((0, 2)), len(kp1 or []), len(kp2 or [])
    matcher = cv2.BFMatcher(norm)
    knn = matcher.knnMatch(d1, d2, k=2)
    good = [m for m, n in (p for p in knn if len(p) == 2) if m.distance < cfg.ratio_test * n.distance]
    p1 = np.float32([kp1[m.queryIdx].pt for m in good])
    p2 = np.float32([kp2[m.trainIdx].pt for m in good])
    return p1.reshape(-1, 2), p2.reshape(-1, 2), len(kp1), len(kp2)


def boundary_mask(label_work: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    """Pixels where the stencil label changes (component boundaries)."""
    lab = label_work.astype(np.int32)
    b = np.zeros(lab.shape, bool)
    b[:, 1:] |= lab[:, 1:] != lab[:, :-1]
    b[1:, :] |= lab[1:, :] != lab[:-1, :]
    if valid is not None:
        b &= valid
    return b


def edge_alignment_score(
    H_work: np.ndarray,
    boundary_pts: np.ndarray,
    real: PreparedImage,
    tol: float,
) -> tuple[float, float]:
    """Chance-corrected share of CAD boundary points near a real edge.

    raw = fraction of warped boundary points with edge distance <= tol.
    chance = fraction of *all* pixels in the warped object's bounding box with
    edge distance <= tol (what random points would score).
    score = (raw - chance) / (1 - chance).
    """
    if len(boundary_pts) == 0:
        return 0.0, 0.0
    w = warp_points(H_work, boundary_pts)
    h, wd = real.edge_dist.shape
    inside = (w[:, 0] >= 0) & (w[:, 0] < wd - 1) & (w[:, 1] >= 0) & (w[:, 1] < h - 1)
    if inside.mean() < 0.5:
        return -1.0, 0.0
    wi = w[inside]
    d = real.edge_dist[wi[:, 1].astype(int), wi[:, 0].astype(int)]
    raw = float((d <= tol).mean()) * float(inside.mean())
    x0, y0 = np.floor(wi.min(0)).astype(int)
    x1, y1 = np.ceil(wi.max(0)).astype(int)
    region = real.edge_dist[max(0, y0) : y1 + 1, max(0, x0) : x1 + 1]
    chance = float((region <= tol).mean()) if region.size else 0.0
    score = (raw - chance) / (1 - chance) if chance < 1 else 0.0
    return score, raw


def _is_sane(H: np.ndarray, shape: tuple[int, int]) -> tuple[bool, str]:
    if H is None or not np.all(np.isfinite(H)):
        return False, "non-finite transform"
    h, w = shape
    corners = np.float64([[0, 0], [w, 0], [w, h], [0, h]])
    wc = warp_points(H, corners)
    area0 = w * h
    area1 = cv2.contourArea(wc.astype(np.float32))
    if not cv2.isContourConvex(wc.astype(np.float32)):
        return False, "warped frame not convex (degenerate homography)"
    ratio = area1 / area0
    if not 0.25 < ratio < 4.0:
        return False, f"implausible scale change (area ratio {ratio:.2f})"
    return True, ""


def _reproj(H: np.ndarray, p1: np.ndarray, p2: np.ndarray, inl: np.ndarray):
    if inl is None or inl.sum() == 0:
        return None, None
    e = np.linalg.norm(warp_points(H, p1[inl]) - p2[inl], axis=1)
    return float(np.median(e)), float(np.sqrt(np.mean(e**2)))


def _chamfer_cost(bpts: np.ndarray, dist: np.ndarray, tau: float):
    """Truncated chamfer cost: mean distance from warped CAD boundary points to
    the nearest real edge, capped at ``tau`` (robust to clutter/occlusion)."""
    h, w = dist.shape

    def cost(H: np.ndarray) -> float:
        q = warp_points(H, bpts)
        out = (q[:, 0] < 0) | (q[:, 0] >= w) | (q[:, 1] < 0) | (q[:, 1] >= h)
        xi = np.clip(q[:, 0], 0, w - 1).astype(int)
        yi = np.clip(q[:, 1], 0, h - 1).astype(int)
        d = np.minimum(dist[yi, xi], tau)
        d[out] = tau
        return float(d.mean())

    return cost


def _similarity(p: np.ndarray, c: np.ndarray) -> np.ndarray:
    tx, ty, th, ls = p
    s = np.exp(ls)
    C, S = s * np.cos(th), s * np.sin(th)
    T1 = np.array([[1, 0, -c[0]], [0, 1, -c[1]], [0, 0, 1.0]])
    R = np.array([[C, -S, 0], [S, C, 0], [0, 0, 1.0]])
    T2 = np.array([[1, 0, c[0] + tx], [0, 1, c[1] + ty], [0, 0, 1.0]])
    return T2 @ R @ T1


def _refine_homography(H0, bpts, dist, corners, tau=4.0, maxfev=3000) -> np.ndarray:
    """Polish H by moving the 4 projected object corners (8 well-scaled DOF)."""
    from scipy.optimize import minimize

    cost = _chamfer_cost(bpts, dist, tau)
    src = corners.astype(np.float32)
    base = warp_points(H0, corners)

    def H_of(q):
        return cv2.getPerspectiveTransform(src, (base + q.reshape(4, 2)).astype(np.float32)).astype(np.float64)

    r = minimize(lambda q: cost(H_of(q)), np.zeros(8), method="Powell",
                 options={"xtol": 0.05, "ftol": 1e-6, "maxfev": maxfev})
    return H_of(r.x)


def chamfer_register(
    bpts: np.ndarray,
    dist: np.ndarray,
    search_px: int = 300,
    rot_range_deg: float = 10.0,
    scale_range: tuple[float, float] = (0.85, 1.16),
    taus: tuple[float, ...] = (60, 30, 15, 8, 4),
) -> np.ndarray:
    """Edge-based (chamfer) model registration, domain-independent.

    1. Multi-start grid over rotation x scale; translation by grid search on a
       truncated chamfer cost (subsampled points).
    2. Coarse-to-fine Powell refinement in similarity space (tau shrinking).
    3. Final 8-DOF homography polish via projected-corner parametrisation.
    """
    from scipy.optimize import minimize

    c = bpts.mean(0)
    sub = bpts[::4]
    cost0 = _chamfer_cost(sub, dist, taus[0])
    best = None
    step = max(10, search_px // 10)
    shifts = np.arange(-search_px, search_px + 1, step)
    for th0 in np.deg2rad(np.arange(-rot_range_deg, rot_range_deg + 0.1, 2.5)):
        for ls0 in np.log(np.linspace(scale_range[0], scale_range[1], 5)):
            for tx in shifts:
                for ty in shifts:
                    v = cost0(_similarity(np.array([tx, ty, th0, ls0]), c))
                    if best is None or v < best[0]:
                        best = (v, np.array([tx, ty, th0, ls0], float))
    p = best[1]
    for tau in taus:
        cost = _chamfer_cost(bpts, dist, tau)
        r = minimize(lambda q: cost(_similarity(q, c)), p, method="Powell",
                     options={"xtol": 1e-3, "ftol": 1e-6, "maxfev": 2000})
        p = r.x
    Hs = _similarity(p, c)
    x0, y0 = bpts.min(0)
    x1, y1 = bpts.max(0)
    corners = np.float64([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    return _refine_homography(Hs, bpts, dist, corners, tau=taus[-1])


def _fit_candidates(p1, p2, cfg: RegistrationConfig) -> list[Candidate]:
    cands: list[Candidate] = []
    if len(p1) >= 4:
        H, inl = cv2.findHomography(
            p1, p2, cv2.USAC_MAGSAC, cfg.ransac_reproj_px, maxIters=5000, confidence=0.999
        )
        if H is not None:
            inl = inl.ravel().astype(bool)
            med, rmse = _reproj(H, p1, p2, inl)
            cands.append(Candidate("feature_homography", H, int(inl.sum()), med, rmse))
    if len(p1) >= 3:
        A, inl = cv2.estimateAffinePartial2D(
            p1, p2, method=cv2.RANSAC, ransacReprojThreshold=cfg.ransac_reproj_px, maxIters=5000
        )
        if A is not None:
            H = np.vstack([A, [0, 0, 1]])
            inl = inl.ravel().astype(bool)
            med, rmse = _reproj(H, p1, p2, inl)
            cands.append(Candidate("feature_similarity", H, int(inl.sum()), med, rmse))
    return cands


def register(
    cad: PreparedImage,
    real: PreparedImage,
    label_work: np.ndarray,
    cfg: RegistrationConfig,
    surfaces: list[tuple[int, str, np.ndarray]] | None = None,
    manual_H_original: np.ndarray | None = None,
) -> RegistrationResult:
    """Estimate the CAD -> real mapping.

    ``label_work``: stencil label image at work scale (0 = background).
    ``surfaces``: (stencil, name, bool mask at work scale) for large panels.
    ``manual_H_original``: optional user-supplied homography (original px);
    it is scored like any other candidate.
    """
    fg = label_work > 0
    roi = cv2.dilate(fg.astype(np.uint8) * 255, np.ones((25, 25), np.uint8))
    p1, p2, nk1, nk2 = detect_and_match(cad, real, roi, cfg)
    messages = [f"keypoints CAD={nk1}, real={nk2}, ratio-test matches={len(p1)}"]

    cands = _fit_candidates(p1, p2, cfg)
    if cad.gray.shape == real.gray.shape:
        cands.append(Candidate("identity_hypothesis", np.eye(3), note="same resolution; tested, not assumed"))
    if manual_H_original is not None:
        cands.append(Candidate("manual_4pt", original_to_work(manual_H_original, cad.scale), note="user supplied"))

    bnd = boundary_mask(label_work, valid=cv2.erode(roi, np.ones((3, 3), np.uint8)) > 0)
    ys, xs = np.nonzero(bnd)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(xs), size=min(len(xs), 40000), replace=False) if len(xs) else []
    bpts = np.stack([xs[idx], ys[idx]], 1).astype(np.float64) if len(xs) else np.empty((0, 2))

    if cfg.use_chamfer and len(bpts) >= 100:
        cpts = bpts[: cfg.chamfer_points]
        search = int(cfg.chamfer_search_frac * max(real.gray.shape))
        try:
            Hc = chamfer_register(cpts, real.edge_dist, search_px=search,
                                  rot_range_deg=cfg.chamfer_rot_range_deg)
            cands.append(Candidate("chamfer_edge_model", Hc, note="CAD boundary -> real edge distance"))
        except (cv2.error, np.linalg.LinAlgError, ValueError) as exc:
            messages.append(f"chamfer registration failed: {exc}")
            logger.warning("chamfer registration failed: %s", exc)

    for c in cands:
        ok, why = _is_sane(c.H_work, cad.gray.shape)
        if not ok:
            c.valid, c.note = False, why
            c.edge_score = -1.0
            continue
        if c.name.startswith("feature") and c.n_inliers < cfg.min_inliers:
            c.note = f"only {c.n_inliers} RANSAC inliers (< {cfg.min_inliers})"
        c.edge_score, c.raw_edge_score = edge_alignment_score(c.H_work, bpts, real, cfg.edge_tol_px)

    valid = [c for c in cands if c.valid]
    if not valid:
        messages.append("No geometrically valid registration candidate")
        return RegistrationResult(
            RegStatus.FAILED, "none", np.eye(3), cad.scale, 0.0, 0.0, len(p1), 0, None, None, cands, [], {}, messages
        )
    # Manual alignment, when supplied, wins if it is at least as good as the best.
    best = max(valid, key=lambda c: c.edge_score)
    man = next((c for c in valid if c.name == "manual_4pt"), None)
    if man is not None and man.edge_score >= best.edge_score - 0.02:
        best = man

    if best.edge_score >= cfg.reliable_edge_score and (
        best.reproj_median is None or best.reproj_median <= cfg.max_reliable_reproj_px
    ):
        status = RegStatus.RELIABLE
    elif best.edge_score >= cfg.degraded_edge_score:
        status = RegStatus.DEGRADED
    else:
        status = RegStatus.FAILED
    reliability = float(np.clip(best.edge_score / cfg.reliable_edge_score, 0, 1))
    if status is RegStatus.FAILED:
        reliability = min(reliability, 0.3)
    messages.append(
        f"selected '{best.name}' (edge score {best.edge_score:.3f}); status {status.value}"
    )

    # Piecewise surface refinement: a 3-D assembly is not one plane, so each
    # large visible surface gets its own homography, refined from the global
    # one using only that surface's boundary geometry. It is adopted only if
    # it aligns that surface measurably better.
    surf_results: list[SurfaceRegistration] = []
    if cfg.piecewise and surfaces and status is not RegStatus.FAILED:
        for stencil, name, smask in surfaces:
            sm = cv2.dilate(smask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            sy, sx = np.nonzero(bnd & sm)
            if len(sx) < cfg.min_surface_boundary_px:
                continue
            sel = rng.choice(len(sx), size=min(len(sx), cfg.chamfer_points), replace=False)
            spts = np.stack([sx[sel], sy[sel]], 1).astype(np.float64)
            g_score, _ = edge_alignment_score(best.H_work, spts, real, cfg.edge_tol_px)
            x0, y0 = spts.min(0)
            x1, y1 = spts.max(0)
            corners = np.float64([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
            H = _refine_homography(best.H_work, spts, real.edge_dist, corners, tau=4.0, maxfev=1500)
            if not _is_sane(H, cad.gray.shape)[0]:
                continue
            s_score, _ = edge_alignment_score(H, spts, real, cfg.edge_tol_px)
            used = s_score > g_score + 0.02
            surf_results.append(SurfaceRegistration(stencil, name, H, len(spts), s_score, g_score, used))
            messages.append(
                f"surface '{name}': local refinement edge {s_score:.3f} vs global "
                f"{g_score:.3f} -> {'used' if used else 'kept global'}"
            )

    inl_count = best.n_inliers
    return RegistrationResult(
        status=status,
        method=best.name,
        H_work=best.H_work,
        work_scale=cad.scale,
        reliability=reliability,
        edge_score=best.edge_score,
        n_matches=len(p1),
        n_inliers=inl_count,
        reproj_median=best.reproj_median,
        reproj_rmse=best.reproj_rmse,
        candidates=cands,
        surfaces=surf_results,
        match_vis_data={"cad_pts": p1, "real_pts": p2},
        messages=messages,
    )


def homography_from_points(cad_pts_original: np.ndarray, real_pts_original: np.ndarray) -> np.ndarray:
    """Manual fallback: exact homography from >= 4 user-selected correspondences."""
    a = np.asarray(cad_pts_original, np.float64).reshape(-1, 2)
    b = np.asarray(real_pts_original, np.float64).reshape(-1, 2)
    if len(a) < 4 or len(a) != len(b):
        raise ValueError("Need at least 4 matching point pairs")
    H, _ = cv2.findHomography(a, b, 0)
    if H is None:
        raise ValueError("Points are degenerate (collinear?)")
    return H
