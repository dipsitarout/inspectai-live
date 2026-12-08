"""Component-specific evidence extractors (Module D building blocks).

All evidence is computed in the *CAD frame*: the real photograph is warped
into CAD coordinates with the registration transform, so a component's CAD
mask directly indicates where to look.

Evidence (each in [0, 1], all measured, none invented):

* ``shape_ncc``      - normalised cross-correlation between the component's
                       CAD boundary map and the real edge map, best over a
                       local translation/scale search. Domain-independent:
                       it compares geometry, not rendered colours.
* ``edge_support``   - share of the component's boundary pixels (at the best
                       offset) that have a real edge within ``edge_tol_px``,
                       corrected for the chance level given local edge density.
* ``distinctiveness``- Bhattacharyya distance between the colour histogram of
                       the component region and its surrounding ring in the
                       real photo. A painted-over / missing part looks like its
                       surroundings (low); a part present looks different.
* ``texture``        - edge density inside the region relative to the ring.
* ``geometry``       - kind-specific: angular completeness of the outer
                       contour (circular for washers, hexagonal for fasteners,
                       silhouette for panels) - partial shapes score low.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from .config import DetectionConfig
from .mask_processor import ComponentKind


@dataclass
class Evidence:
    shape_ncc: float = 0.0
    shape_ncc_at_expected: float = 0.0
    edge_support: float = 0.0
    edge_support_raw: float = 0.0
    edge_chance: float = 0.0
    distinctiveness: float = 0.0
    texture: float = 0.0
    geometry: float = 0.0
    offset_work: tuple[float, float] = (0.0, 0.0)  # best (dx, dy) in CAD-frame work px
    scale: float = 1.0  # scale of the presence placement (0.9-1.1)
    measured_scale: float = 1.0  # size measurement (wider range), see measure_scale
    measured_scale_support: float = 0.0
    size_edge_support: float | None = None  # evidence at the measured size (None = same as presence)
    size_geometry: float | None = None
    angle: float = 0.0  # in-plane spin found for hex heads (deg)
    family_consistency: float | None = None  # None = not enough peers
    n_family_peers: int = 0
    # Median edge support / completeness of shape-compatible family peers in
    # the same photograph (None = fewer than ``min_family_peers`` peers).
    peer_edge_support: float | None = None
    peer_geometry: float | None = None
    in_frame: float = 1.0  # share of the search window inside the photo
    # Longest run of contiguous unsupported angular sectors (share of all
    # sectors). Concentrated gaps indicate one-sided occlusion.
    largest_gap: float = 0.0
    # Best outline support at clearance-hole sizes (<= inner_scale_max x CAD),
    # hexagonal fasteners only (None otherwise).
    inner_support: float | None = None
    inner_scale: float | None = None
    # Shape stage for hexagonal outlines (None = CAD outline is not a hexagon).
    hex_support: float | None = None
    round_support: float | None = None
    hex_scale: float | None = None
    round_scale: float | None = None

    @property
    def hexness(self) -> float | None:
        """Hexagon support minus round-outline support (negative = rounder)."""
        if self.hex_support is None or self.round_support is None:
            return None
        return self.hex_support - self.round_support
    methods: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "shape_ncc": round(self.shape_ncc, 4),
            "shape_ncc_at_expected": round(self.shape_ncc_at_expected, 4),
            "edge_support": round(self.edge_support, 4),
            "edge_support_raw": round(self.edge_support_raw, 4),
            "edge_chance": round(self.edge_chance, 4),
            "distinctiveness": round(self.distinctiveness, 4),
            "texture": round(self.texture, 4),
            "geometry": round(self.geometry, 4),
            "offset_work": [round(self.offset_work[0], 2), round(self.offset_work[1], 2)],
            "scale": round(self.scale, 3),
            "measured_scale": round(self.measured_scale, 3),
            "size_edge_support": None if self.size_edge_support is None else round(self.size_edge_support, 4),
            "size_geometry": None if self.size_geometry is None else round(self.size_geometry, 4),
            "angle_deg": round(self.angle, 1),
            "largest_gap": round(self.largest_gap, 4),
            "inner_support": None if self.inner_support is None else round(self.inner_support, 4),
            "inner_scale": None if self.inner_scale is None else round(self.inner_scale, 3),
            "hex_support": None if self.hex_support is None else round(self.hex_support, 4),
            "round_support": None if self.round_support is None else round(self.round_support, 4),
            "hexness": None if self.hexness is None else round(self.hexness, 4),
            "hex_scale": None if self.hex_scale is None else round(self.hex_scale, 3),
            "round_scale": None if self.round_scale is None else round(self.round_scale, 3),
            "family_consistency": None if self.family_consistency is None else round(self.family_consistency, 4),
            "n_family_peers": self.n_family_peers,
            "peer_edge_support": None if self.peer_edge_support is None else round(self.peer_edge_support, 4),
            "peer_geometry": None if self.peer_geometry is None else round(self.peer_geometry, 4),
            "in_frame": round(self.in_frame, 3),
            "methods": self.methods,
        }


@dataclass
class Patch:
    """Aligned data around one component (all in CAD-frame work px)."""

    x0: int
    y0: int
    comp_mask: np.ndarray  # bool, the component
    boundary: np.ndarray  # bool, component boundary pixels
    real_edges: np.ndarray  # uint8 0/255 (aligned real photo)
    real_dist: np.ndarray  # float32 distance to nearest real edge
    real_ori: np.ndarray  # float32 gradient orientation (rad, mod pi)
    real_lab: np.ndarray  # uint8 Lab of aligned real photo
    valid: np.ndarray  # bool, pixels that came from inside the photo
    other_parts: np.ndarray  # bool, pixels of *other* labelled components
    # bool, image-frame pixels on the assembly's outer outline: edges there
    # exist whether or not the part is present, so they are not evidence.
    shared: np.ndarray | None = None

    @property
    def comp_mask_border(self) -> np.ndarray:
        er = cv2.erode(self.comp_mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        return self.comp_mask & ~er


def _hist(lab: np.ndarray, mask: np.ndarray, bins: int = 16) -> np.ndarray:
    h = cv2.calcHist([lab], [0, 1, 2], mask.astype(np.uint8), [bins, 8, 8], [0, 256, 0, 256, 0, 256])
    return cv2.normalize(h, h).flatten()


def _shift_mask(m: np.ndarray, dx: int, dy: int) -> np.ndarray:
    out = np.zeros_like(m)
    h, w = m.shape
    xs0, xs1 = max(0, -dx), min(w, w - dx)
    ys0, ys1 = max(0, -dy), min(h, h - dy)
    out[ys0 + dy : ys1 + dy, xs0 + dx : xs1 + dx] = m[ys0:ys1, xs0:xs1]
    return out


def _scale_about_center(
    m: np.ndarray, s: float, center: tuple[float, float], angle: float = 0.0
) -> np.ndarray:
    """Scale (and optionally rotate, degrees) a boolean mask about a point."""
    if abs(s - 1.0) < 1e-6 and abs(angle) < 1e-6:
        return m
    M = cv2.getRotationMatrix2D(center, angle, s)
    return cv2.warpAffine(m.astype(np.uint8), M, (m.shape[1], m.shape[0]), flags=cv2.INTER_NEAREST) > 0


def _bbox(m: np.ndarray, pad: int = 3) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(m)
    return (
        max(0, int(xs.min()) - pad),
        max(0, int(ys.min()) - pad),
        min(m.shape[1], int(xs.max()) + pad + 1),
        min(m.shape[0], int(ys.max()) + pad + 1),
    )


@dataclass
class SearchResult:
    offset: tuple[int, int]
    scale: float
    angle: float  # in-plane rotation (deg) of the best placement
    support: float  # chance-corrected support at the chosen placement
    support_at_expected: float
    moved: bool


def oriented_near_maps(p: Patch, tol: float, n_bins: int) -> np.ndarray:
    """(K, H, W) float32: near_k = 1 where a real edge whose gradient
    orientation is within ±1 bin of bin k lies within ``tol`` px."""
    e = p.real_edges > 0
    bins = (p.real_ori / np.pi * n_bins).astype(int) % n_bins
    out = np.zeros((n_bins,) + e.shape, np.float32)
    for k in range(n_bins):
        sel = e & ((bins == k) | (bins == (k - 1) % n_bins) | (bins == (k + 1) % n_bins))
        d = cv2.distanceTransform((~sel).astype(np.uint8) * 255, cv2.DIST_L2, 3)
        out[k] = ((d <= tol) & p.valid).astype(np.float32)
    return out


def boundary_orientation_bins(mask: np.ndarray, boundary: np.ndarray, n_bins: int) -> np.ndarray:
    """Orientation bin of the CAD boundary normal at every pixel (mod pi)."""
    g = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.5)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    ori = np.mod(np.arctan2(gy, gx), np.pi)
    return (ori / np.pi * n_bins).astype(int) % n_bins


def local_search(
    p: Patch,
    near: np.ndarray,
    cfg: DetectionConfig,
    search_px: int,
    angles: tuple[float, ...] = (0.0,),
    origin: tuple[int, int] = (0, 0),
    scales: tuple[float, ...] | None = None,
) -> SearchResult:
    """Oriented chamfer-support search for the component's real placement.

    For every candidate offset (and scale / in-plane angle) the share of the
    component's CAD boundary pixels that have a real edge of *matching
    orientation* within ``edge_tol_px`` is computed exactly via FFT
    correlation (one per orientation bin), then corrected for the local
    chance level. A quadratic distance prior favours the expected location;
    the search only moves away from it when support improves by
    ``move_margin``. Rotation about the part's own axis is searched for hex
    heads, whose spin angle the CAD does not constrain.

    ``origin`` centres the window (and the distance prior) on an offset other
    than the CAD location; ``scales`` overrides ``cfg.scales`` (used by the
    size measurement, see ``measure_scale``).
    """
    K = near.shape[0]
    region_full = cv2.dilate(p.comp_mask.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    scale_list = tuple(scales or cfg.scales)
    # Margin so that the largest scaled outline is not cropped by the template box.
    ry, rx = np.nonzero(region_full)
    grow = int(np.ceil(max(0.0, max(scale_list) - 1.0) * max(np.ptp(rx), np.ptp(ry)) / 2.0)) + 1
    bx0, by0, bx1, by1 = _bbox(region_full, grow)
    ys, xs = np.nonzero(p.comp_mask)
    center = (float(xs.mean()), float(ys.mean()))
    ox, oy = origin
    sx0, sy0 = max(0, bx0 + ox - search_px), max(0, by0 + oy - search_px)
    sx1, sy1 = min(near.shape[2], bx1 + ox + search_px), min(near.shape[1], by1 + oy + search_px)
    win = near[:, sy0:sy1, sx0:sx1]
    zx, zy = bx0 - sx0, by0 - sy0  # window position of the CAD location
    cx0, cy0 = zx + ox, zy + oy  # window position of the search origin

    best = None
    zero_support = 0.0
    for a in angles:
        for s in scale_list:
            m = _scale_about_center(p.comp_mask, s, center, a)
            bnd_full = _scale_about_center(p.boundary, s, center, a)
            bins_full = boundary_orientation_bins(m, bnd_full, K)
            bnd = bnd_full[by0:by1, bx0:bx1]
            bins = bins_full[by0:by1, bx0:bx1]
            reg = _scale_about_center(region_full, s, center, a)[by0:by1, bx0:bx1].astype(np.float32)
            n_b, n_r = float(bnd.sum()), float(reg.sum())
            if n_b < 10 or n_r < 10 or win.shape[1] < bnd.shape[0] or win.shape[2] < bnd.shape[1]:
                continue
            raw = None
            mix = np.zeros(win.shape[1:], np.float32)
            for k in range(K):
                bk = (bnd & (bins == k)).astype(np.float32)
                nk = float(bk.sum())
                if nk == 0:
                    continue
                r = cv2.matchTemplate(win[k], bk, cv2.TM_CCORR)
                raw = r if raw is None else raw + r
                mix += (nk / n_b) * win[k]
            raw = raw / n_b
            chance = cv2.matchTemplate(mix, reg, cv2.TM_CCORR) / n_r
            corr = np.clip((raw - chance) / np.maximum(1e-6, 1 - chance), -1, 1)
            hh, ww = corr.shape
            yy, xx = np.mgrid[0:hh, 0:ww]
            r2 = ((xx - cx0) ** 2 + (yy - cy0) ** 2) / float(max(search_px, 1) ** 2)
            score = corr - cfg.distance_prior * r2 - cfg.scale_prior * abs(s - 1.0)
            iy, ix = np.unravel_index(int(np.argmax(score)), score.shape)
            cand = (float(score[iy, ix]), float(corr[iy, ix]), (int(ix - zx), int(iy - zy)), float(s), float(a))
            if best is None or cand[0] > best[0]:
                best = cand
            if abs(s - 1.0) < 1e-6 and 0 <= cy0 < hh and 0 <= cx0 < ww:
                zero_support = max(zero_support, float(corr[cy0, cx0]))
    if best is None:
        return SearchResult(origin, 1.0, 0.0, zero_support, zero_support, False)
    _, sup, off, s, a = best
    if sup - zero_support < cfg.move_margin and off != origin:
        # Not enough gain to justify moving: stay at the origin.
        return SearchResult(origin, 1.0, a, zero_support, zero_support, False)
    return SearchResult(off, s, a, sup, zero_support, off != origin)


@dataclass
class Placement:
    """A component's CAD mask moved to a candidate real placement."""

    dx: int
    dy: int
    scale: float
    angle: float
    region: np.ndarray  # bool, placed component mask (inside photo only)
    boundary: np.ndarray  # bool, placed boundary pixels (inside photo only)
    bins: np.ndarray  # int, boundary-normal orientation bin per pixel


def place(p: Patch, dx: int, dy: int, s: float = 1.0, angle: float = 0.0, n_bins: int = 8) -> Placement:
    ys, xs = np.nonzero(p.comp_mask)
    center = (float(xs.mean()), float(ys.mean()))
    m = _scale_about_center(p.comp_mask, s, center, angle)
    b = _scale_about_center(p.boundary, s, center, angle)
    bins = _shift_mask(boundary_orientation_bins(m, b, n_bins).astype(np.int32), dx, dy)
    reg = _shift_mask(m, dx, dy) & p.valid
    bnd = _shift_mask(b, dx, dy) & p.valid
    return Placement(dx, dy, s, angle, reg, bnd, bins)


def shape_ncc(p: Patch, pl: Placement, sigma: float) -> float:
    """Pearson correlation between the blurred CAD boundary map and the blurred
    real edge map at a placement. Returns 0 for textureless windows (a flat,
    painted-over area must not produce a spurious perfect match)."""
    region = cv2.dilate(pl.region.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    region &= p.valid
    if region.sum() < 30:
        return 0.0
    a = cv2.GaussianBlur(pl.boundary.astype(np.float32), (0, 0), sigma)[region]
    b = cv2.GaussianBlur((p.real_edges > 0).astype(np.float32), (0, 0), sigma)[region]
    if a.std() < 1e-4 or b.std() < 1e-4:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def edge_support(p: Patch, pl: Placement, near: np.ndarray) -> tuple[float, float, float, np.ndarray]:
    """Chance-corrected, orientation-aware boundary edge support.

    A boundary pixel is supported when a real edge with matching orientation
    lies within tolerance. ``chance`` is what the same orientation mix would
    score at random positions in the surrounding region.
    Returns (corrected, raw, chance, supported-boundary-mask)."""
    ys, xs = np.nonzero(pl.boundary)
    if len(xs) == 0:
        return 0.0, 0.0, 0.0, pl.boundary
    kb = pl.bins[ys, xs]
    hit = near[kb, ys, xs] > 0
    raw = float(hit.mean())
    region = (cv2.dilate(pl.region.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0) & p.valid
    frac = np.bincount(kb, minlength=near.shape[0]) / len(kb)
    chance = float(sum(frac[k] * near[k][region].mean() for k in range(near.shape[0]) if frac[k] > 0)) \
        if region.any() else 0.0
    corrected = (raw - chance) / (1 - chance) if chance < 1 else 0.0
    supported = np.zeros_like(pl.boundary)
    supported[ys[hit], xs[hit]] = True
    return float(np.clip(corrected, 0, 1)), raw, chance, supported


def ring_of(p: Patch, region: np.ndarray, ring_px: int) -> np.ndarray:
    k = 2 * ring_px + 1
    dil = cv2.dilate(region.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    gap = cv2.dilate(region.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return dil & ~gap & p.valid


def distinctiveness_and_texture(p: Patch, pl: Placement, ring_px: int) -> tuple[float, float]:
    region = pl.region
    ring = ring_of(p, region, ring_px)
    if region.sum() < 20 or ring.sum() < 20:
        return 0.0, 0.0
    h1, h2 = _hist(p.real_lab, region), _hist(p.real_lab, ring)
    bhatt = float(cv2.compareHist(h1, h2, cv2.HISTCMP_BHATTACHARYYA))
    e = p.real_edges > 0
    dens_in = float(e[region].mean())
    dens_ring = float(e[ring].mean())
    texture = dens_in / (dens_in + dens_ring + 1e-6)  # 0.5 = same as surroundings
    return float(np.clip(bhatt, 0, 1)), float(np.clip(texture, 0, 1))


def appearance_signature(p: Patch, pl: Placement, max_px: int = 800) -> np.ndarray | None:
    """Pixel sample of the placed region's Lab chroma (a, b), used for the
    family-consistency test. Chroma is largely independent of shading."""
    ys, xs = np.nonzero(pl.region)
    if len(xs) < 20:
        return None
    if len(xs) > max_px:
        idx = np.random.default_rng(0).choice(len(xs), max_px, replace=False)
        ys, xs = ys[idx], xs[idx]
    return p.real_lab[ys, xs, :].astype(np.float32)


def robust_gaussian(x: np.ndarray, support: float = 0.75, n_steps: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Robust mean/covariance by concentration steps (the C-step of
    Rousseeuw's FAST-MCD), started from the coordinate-wise median.
    Each step keeps the ``support`` share of points closest (Mahalanobis)
    to the current estimate and re-fits; outliers (e.g. a defaced peer)
    therefore do not inflate the reference distribution."""
    x = np.asarray(x, np.float64)
    h = max(x.shape[1] + 1, int(support * len(x)))
    mu = np.median(x, axis=0)
    d = np.sum((x - mu) ** 2, axis=1)
    keep = np.argsort(d)[:h]
    for _ in range(n_steps):
        sub = x[keep]
        mu = sub.mean(0)
        cov = np.cov(sub, rowvar=False) + np.eye(x.shape[1]) * 1e-3
        inv = np.linalg.inv(cov)
        diff = x - mu
        d = np.einsum("ij,jk,ik->i", diff, inv, diff)
        new_keep = np.argsort(d)[:h]
        if np.array_equal(np.sort(new_keep), np.sort(keep)):
            break
        keep = new_keep
    sub = x[keep]
    return sub.mean(0), np.cov(sub, rowvar=False) + np.eye(x.shape[1]) * 1e-3


def chroma_consistency(sample: np.ndarray, peer_pixels: np.ndarray, chi2_99: float = 11.34) -> float:
    """1 - share of the instance's Lab pixels that are outliers w.r.t. a
    robust Gaussian fitted to its peers' pooled pixels.
    11.34 = chi-square 99% quantile with 3 d.o.f."""
    mu, cov = robust_gaussian(peer_pixels)
    # Consistency correction so the trimmed covariance matches a full Gaussian.
    from scipy.stats import chi2

    q = chi2.ppf(0.75, df=peer_pixels.shape[1])
    cov = cov * (chi2.cdf(q, df=peer_pixels.shape[1] + 2) / 0.75) ** -1
    inv = np.linalg.inv(cov)
    diff = np.asarray(sample, np.float64) - mu
    d2 = np.einsum("ij,jk,ik->i", diff, inv, diff)
    return float(1.0 - np.mean(d2 > chi2_99))


def contour_completeness(p: Patch, pl: Placement, supported: np.ndarray, sectors: int,
                         min_sector_support: float = 0.5) -> float:
    """Share of angular sectors (around the component centre) whose *outer*
    contour is substantially supported by real edges of matching orientation.

    A sector counts only when at least ``min_sector_support`` of its outer
    boundary pixels are supported - a stray edge crossing a sector is not
    enough. Pixels on the assembly outline (``p.shared``) are ignored. Present parts are complete; removed, painted-over or partially
    occluded parts leave unsupported sectors."""
    region = pl.region
    outer = region & ~(cv2.erode(region.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    if p.shared is not None:
        # Same pixels that were dropped from the boundary, moved with it.
        moved = _shift_mask(p.shared & p.comp_mask_border, pl.dx, pl.dy)
        outer &= ~(cv2.dilate(moved.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    ys, xs = np.nonzero(outer)
    if len(xs) < sectors:
        return 0.0
    cx, cy = xs.mean(), ys.mean()
    ang = ((np.arctan2(ys - cy, xs - cx) + np.pi) / (2 * np.pi) * sectors).astype(int) % sectors
    sup = cv2.dilate(supported.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    hit = sup[ys, xs].astype(np.float64)
    n = np.bincount(ang, minlength=sectors)
    k = np.bincount(ang, weights=hit, minlength=sectors)
    used = n >= 3
    if not used.any():
        return 0.0
    return float(np.mean(k[used] / n[used] >= min_sector_support))


def largest_gap(p: Patch, pl: Placement, supported: np.ndarray, sectors: int,
                min_sector_support: float = 0.5) -> float:
    """Longest circular run of *unsupported* angular sectors, as a share of
    all sectors (sectors without outer contour, e.g. on the assembly outline,
    neither break nor extend a run). Same sector definition as
    ``contour_completeness``."""
    region = pl.region
    outer = region & ~(cv2.erode(region.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    if p.shared is not None:
        moved = _shift_mask(p.shared & p.comp_mask_border, pl.dx, pl.dy)
        outer &= ~(cv2.dilate(moved.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    ys, xs = np.nonzero(outer)
    if len(xs) < sectors:
        return 1.0
    cx, cy = xs.mean(), ys.mean()
    ang = ((np.arctan2(ys - cy, xs - cx) + np.pi) / (2 * np.pi) * sectors).astype(int) % sectors
    sup = cv2.dilate(supported.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    n = np.bincount(ang, minlength=sectors)
    k = np.bincount(ang, weights=sup[ys, xs].astype(np.float64), minlength=sectors)
    used = n >= 3
    miss = [bool(u and kk / nn < min_sector_support) for u, kk, nn in zip(used, k, np.maximum(n, 1))]
    seq = [m for m, u in zip(miss, used) if u]
    if not seq:
        return 1.0
    if all(seq):
        return 1.0
    best = run = 0
    for m in seq + seq:  # circular
        run = run + 1 if m else 0
        best = max(best, run)
    return min(best, len(seq)) / float(sectors)


def inner_opening_support(p: Patch, near: np.ndarray, cfg: DetectionConfig, sr: "SearchResult",
                          ms: "SearchResult") -> "SearchResult | None":
    """Best oriented support of the part's outline shrunk to clearance-hole
    size (``size_scale_min`` .. ``inner_scale_max`` x CAD), concentric with the
    located part (small re-centring window, no priors). An empty bolt hole -
    with or without a surrounding boss - has a strong round edge there; a
    solid head has at most weak features (marks, highlights)."""
    small = tuple(s for s in cfg.size_scales if s <= cfg.inner_scale_max + 1e-9)
    if not small:
        return None
    mcfg = replace(cfg, distance_prior=0.0, scale_prior=0.0, move_margin=0.0)
    best = None
    for o in dict.fromkeys([tuple(sr.offset), tuple(ms.offset), (0, 0)]):
        r = local_search(p, near, mcfg, cfg.size_recentre_px, (sr.angle,), origin=o, scales=small)
        if best is None or r.support > best.support:
            best = r
    return best


def measure_scale(p: Patch, near: np.ndarray, cfg: DetectionConfig, sr: "SearchResult") -> "SearchResult":
    """Size measurement for the geometric inspection (Problem Statement 2).

    The presence search is limited to +/-10 % scale (wider ranges let the
    outline drift onto unrelated edges). Once the part is located, its size is
    measured separately: oriented support is evaluated over
    ``cfg.size_scales`` with a small re-centring window around the found
    position and around the CAD location, the found spin angle, and no prior
    favouring the CAD size.
    Returns the search result at the measured size."""
    mcfg = replace(cfg, distance_prior=0.0, scale_prior=0.0, move_margin=0.0)
    # A wrong-size part makes the +/-10 % presence fit latch onto one side of
    # it, so the measurement is centred both there and at the CAD location.
    best = None
    for origin in dict.fromkeys([tuple(sr.offset), (0, 0)]):
        r = local_search(p, near, mcfg, cfg.size_recentre_px, (sr.angle,), origin=origin,
                         scales=tuple(cfg.size_scales))
        if best is None or r.support > best.support:
            best = r
    return best


def polygon_vertices(mask: np.ndarray, n_expected: int = 6, eps_frac: float = 0.03) -> np.ndarray | None:
    """Vertices of the outer contour of a filled CAD mask if it is a polygon
    with ``n_expected`` corners (a hexagonal head, possibly in perspective);
    None otherwise (round parts, side views, irregular silhouettes)."""
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    peri = cv2.arcLength(c, True)
    for f in (eps_frac, eps_frac * 0.7, eps_frac * 1.4):
        ap = cv2.approxPolyDP(c, f * peri, True).reshape(-1, 2)
        if len(ap) == n_expected:
            return ap.astype(np.float32)
    return None


def round_alternative(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Ellipse fitted to the outer contour of a CAD mask: the *round* shape
    with the same footprint and perspective (a hole, boss or round face).
    Returns (filled mask, 1-px boundary)."""
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    if len(c) < 5:
        return None
    ell = cv2.fitEllipse(c)
    m = np.zeros(mask.shape, np.uint8)
    cv2.ellipse(m, ell, 1, -1)
    b = np.zeros(mask.shape, np.uint8)
    cv2.ellipse(b, ell, 1, 1)
    return m > 0, (b > 0) & (m > 0)


@dataclass
class ShapeEvidence:
    hex_support: float  # best support of the CAD hexagon (position / size / spin searched)
    round_support: float  # best support of the round alternative of equal footprint
    hex_scale: float
    round_scale: float


def _best_fit(p: Patch, near: np.ndarray, cfg: DetectionConfig, origins, angles, spin_step: float) -> SearchResult:
    mcfg = replace(cfg, distance_prior=0.0, scale_prior=0.0, move_margin=0.0)
    coarse_s = tuple(cfg.size_scales[::2])
    best = None
    for o in origins:
        r = local_search(p, near, mcfg, cfg.size_recentre_px, angles, origin=o, scales=coarse_s)
        if best is None or r.support > best.support:
            best = r
    st = cfg.size_scale_step
    fine_s = tuple(s for s in (best.scale - st, best.scale, best.scale + st)
                   if min(cfg.size_scales) - 1e-6 <= s <= max(cfg.size_scales) + 1e-6)
    fine_a = (best.angle - spin_step / 2, best.angle, best.angle + spin_step / 2) if len(angles) > 1 else angles
    fine = local_search(p, near, mcfg, 2, fine_a, origin=best.offset, scales=fine_s)
    return fine if fine.support >= best.support else best


def hex_shape_evidence(p: Patch, cfg: DetectionConfig, origins, base_angle: float,
                       face_on: bool) -> ShapeEvidence | None:
    """Shape stage: does the local edge structure fit the CAD *hexagon* at
    least as well as a *round* outline of the same footprint?

    Both models are searched independently over position (around the
    located part, the measured size and the CAD location), size 0.70-1.40x
    and, for face-on heads, spin - with a tighter edge tolerance
    (``shape_tol_px``) and finer orientation bins (``shape_orientation_bins``)
    than the presence search, so that a circle cannot explain a hexagon's
    corners (30 deg off its tangent) and vice versa. An empty round hole, an
    exposed boss or a bare round face fits the round model clearly better.
    Real heads can look rounded (chamfer, blur), so the stage only demands
    that the round model is *not clearly better* (calibrated floor / ref).
    Returns None when the CAD outline is not a hexagon."""
    filled = cv2.morphologyEx(p.comp_mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
    if polygon_vertices(filled) is None:
        return None
    alt = round_alternative(filled)
    if alt is None:
        return None
    near = oriented_near_maps(p, cfg.shape_tol_px, cfg.shape_orientation_bins)
    origins = tuple(dict.fromkeys(tuple(int(v) for v in o) for o in origins))
    hex_angles = tuple(np.arange(0.0, 60.0, cfg.hex_spin_step_deg)) if face_on else (base_angle,)
    h = _best_fit(p, near, cfg, origins, hex_angles, cfg.hex_spin_step_deg)
    pr = replace(p, comp_mask=alt[0], boundary=alt[1])
    r = _best_fit(pr, near, cfg, origins, (0.0,) if face_on else (base_angle,), cfg.hex_spin_step_deg)
    return ShapeEvidence(max(0.0, h.support), max(0.0, r.support), h.scale, r.scale)


def search_angles(kind: ComponentKind, aspect_ratio: float | None) -> tuple[float, ...]:
    """Hex heads seen roughly face-on may be spun about their own axis by any
    angle (6-fold symmetry -> 0..50 deg). Other parts keep CAD orientation."""
    if kind is ComponentKind.HEX_FASTENER and aspect_ratio and 0.75 <= aspect_ratio <= 1.33:
        return (0.0, 10.0, 20.0, 30.0, 40.0, 50.0)
    return (0.0,)


def analyze(
    kind: ComponentKind,
    p: Patch,
    cfg: DetectionConfig,
    search_px: int,
    aspect_ratio: float | None = None,
) -> tuple[Evidence, np.ndarray | None]:
    """Run the evidence extractors appropriate to the component kind.

    Returns the evidence and the appearance signature (used afterwards for
    the family-consistency cue, which needs all instances)."""
    ev = Evidence()
    ev.in_frame = float(p.valid[p.comp_mask].mean()) if p.comp_mask.any() else 0.0
    angles = search_angles(kind, aspect_ratio)
    near = oriented_near_maps(p, cfg.edge_tol_px, cfg.orientation_bins)
    sr = local_search(p, near, cfg, search_px, angles)
    (dx, dy), s, a = sr.offset, sr.scale, sr.angle
    rot = f", spin 0-{int(max(angles))} deg" if len(angles) > 1 else ""
    ev.methods.append(f"chamfer-support position search ±{search_px}px, scales {list(cfg.scales)}{rot}")
    pl = place(p, dx, dy, s, a, cfg.orientation_bins)
    pl0 = place(p, 0, 0, 1.0, a, cfg.orientation_bins)
    if kind is ComponentKind.PANEL:
        ev.measured_scale = s  # panels define the registration; no size claim
    else:
        ms = measure_scale(p, near, cfg, sr)
        ev.measured_scale, ev.measured_scale_support = ms.scale, ms.support
        if abs(ms.scale - s) > 1e-6:
            # Evidence at the measured size (used to recognise wrong-size parts).
            pls = place(p, ms.offset[0], ms.offset[1], ms.scale, ms.angle, cfg.orientation_bins)
            es_s, _, _, sup_s = edge_support(p, pls, near)
            ev.size_edge_support = es_s
            ev.size_geometry = contour_completeness(p, pls, sup_s, cfg.angular_sectors, cfg.min_sector_support)
        lo, hi = min(cfg.size_scales), max(cfg.size_scales)
        ev.methods.append(f"size measured over scales {lo:.2f}-{hi:.2f} (step {cfg.size_scale_step:g})")
    ev.shape_ncc = float(np.clip(shape_ncc(p, pl, cfg.edge_blur_sigma), 0, 1))
    ev.shape_ncc_at_expected = float(np.clip(shape_ncc(p, pl0, cfg.edge_blur_sigma), 0, 1))
    ev.methods.append("boundary-map / edge-map correlation (zero-variance guarded)")
    ev.offset_work = (float(dx), float(dy))
    ev.scale = s
    ev.angle = a
    es, raw, chance, supported = edge_support(p, pl, near)
    ev.edge_support, ev.edge_support_raw, ev.edge_chance = es, raw, chance
    ev.methods.append(
        f"oriented chamfer edge support (tol {cfg.edge_tol_px}px, {cfg.orientation_bins} orientation bins, chance-corrected)"
    )
    if kind is ComponentKind.PANEL:
        # Large surfaces: texture relative to the ring is meaningless (the
        # ring is background clutter), so it is reported as neutral.
        d, _ = distinctiveness_and_texture(p, pl, cfg.ring_px * 2)
        ev.distinctiveness, ev.texture = d, 0.5
    else:
        ev.distinctiveness, ev.texture = distinctiveness_and_texture(p, pl, cfg.ring_px)
    ev.methods.append("Lab-histogram Bhattacharyya contrast vs surrounding ring")
    ev.geometry = contour_completeness(p, pl, supported, cfg.angular_sectors, cfg.min_sector_support)
    ev.largest_gap = largest_gap(p, pl, supported, cfg.angular_sectors, cfg.min_sector_support)
    shape_name = {
        ComponentKind.WASHER: "circular",
        ComponentKind.HEX_FASTENER: "hexagonal",
        ComponentKind.PANEL: "silhouette",
    }.get(kind, "outer")
    ev.methods.append(f"{shape_name} contour angular completeness ({cfg.angular_sectors} sectors)")
    if kind is ComponentKind.HEX_FASTENER:
        ir = inner_opening_support(p, near, cfg, sr, ms)
        if ir is not None:
            ev.inner_support, ev.inner_scale = max(0.0, ir.support), ir.scale
            ev.methods.append(f"inner round-outline support at <= {cfg.inner_scale_max:g}x CAD (possible empty hole)")
    if kind is ComponentKind.HEX_FASTENER and cfg.shape_model_comparison:
        se = hex_shape_evidence(p, cfg, (sr.offset, ms.offset, (0, 0)), a, face_on=len(angles) > 1)
        if se is not None:
            ev.hex_support, ev.round_support = se.hex_support, se.round_support
            ev.hex_scale, ev.round_scale = se.hex_scale, se.round_scale
            ev.methods.append(f"hexagon vs round-outline model comparison (tol {cfg.shape_tol_px}px, "
                              f"{cfg.shape_orientation_bins} orientation bins, multi-scale)")
    sig = appearance_signature(p, pl) if kind is not ComponentKind.PANEL else None
    return ev, sig
