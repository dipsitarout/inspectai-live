"""Component detection orchestration (Module D).

For every inspectable CAD component:
1. pick the registration transform for its surface (piecewise registration),
2. warp the real photo into the CAD frame (cached per transform),
3. cut an aligned patch around the component's expected location,
4. run the kind-specific analyser to collect measurable evidence.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes

from .component_analyzers import Evidence, Patch, analyze, chroma_consistency
from .config import DetectionConfig, PreprocessConfig
from .image_preprocessing import PreparedImage, prepare, resize_keep_aspect
from .image_registration import RegistrationResult, warp_points
from .mask_processor import CADComponent, ComponentKind

logger = logging.getLogger(__name__)


@dataclass
class AlignedReal:
    """The real photo warped into the CAD frame (work scale)."""

    H_work: np.ndarray  # CAD work -> real work
    prepared: PreparedImage
    valid: np.ndarray  # bool: pixel originates from inside the photo


@dataclass
class Detection:
    stencil: int
    evidence: Evidence
    search_px: int
    surface: int | None
    H_work: np.ndarray
    # Expected / detected centroids in CAD-frame ORIGINAL px.
    expected_centroid: tuple[float, float]
    detected_centroid_cad: tuple[float, float]
    # Detected centroid mapped into the real photo (original px), for display.
    detected_centroid_real: tuple[float, float]
    expected_size: tuple[float, float]  # (w, h) CAD bbox, original px
    detected_size: tuple[float, float]  # scaled bbox estimate, original px


class AlignedCache:
    def __init__(self, real_color_work: np.ndarray, cad_shape: tuple[int, int], pcfg: PreprocessConfig):
        self._real = real_color_work
        self._shape = cad_shape
        self._pcfg = pcfg
        self._cache: dict[bytes, AlignedReal] = {}

    def get(self, H_work: np.ndarray) -> AlignedReal:
        key = np.round(H_work, 6).tobytes()
        if key not in self._cache:
            h, w = self._shape
            Hinv = np.linalg.inv(H_work)
            warped = cv2.warpPerspective(self._real, Hinv, (w, h), flags=cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_CONSTANT)
            ones = np.full(self._real.shape[:2], 255, np.uint8)
            valid = cv2.warpPerspective(ones, Hinv, (w, h), flags=cv2.INTER_NEAREST) > 0
            valid = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            prep = prepare(warped, self._pcfg, scale=1.0)
            # Suppress artificial edges along the photo border.
            prep.edges[~valid] = 0
            prep.edge_dist = cv2.distanceTransform(255 - prep.edges, cv2.DIST_L2, 3)
            self._cache[key] = AlignedReal(H_work, prep, valid)
        return self._cache[key]


def assembly_outline(panels: list[np.ndarray], shape: tuple[int, int], width_px: float) -> np.ndarray | None:
    """Band of ``width_px`` around the convex outline of all panels (work px).

    A part on the edge of the assembly (a bolt end or nut seen side-on)
    shares that stretch of its outline with the panel edge, which continues
    straight through when the part is missing - so those pixels cannot be
    evidence for the part. The convex hull bridges the notch the part cuts
    into the panel silhouette in the CAD mask."""
    if not panels:
        return None
    union = np.zeros(shape, np.uint8)
    for m in panels:
        union |= m.astype(np.uint8)
    pts = cv2.findNonZero(union)
    if pts is None:
        return None
    line = np.zeros(shape, np.uint8)
    cv2.polylines(line, [cv2.convexHull(pts)], True, 255, 1)
    k = int(2 * np.ceil(width_px) + 1)
    return cv2.dilate(line, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0


def component_surface(comp_mask_work: np.ndarray, surfaces: dict[int, np.ndarray]) -> int | None:
    """Surface (panel stencil) that a component sits on: the panel whose
    dilated mask overlaps the component's surrounding ring the most."""
    if not surfaces:
        return None
    ring = cv2.dilate(comp_mask_work.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    ring &= ~comp_mask_work
    best, best_n = None, 0
    for st, sm in surfaces.items():
        n = int((ring & sm).sum())
        if n > best_n:
            best, best_n = st, n
    return best


def detect_components(
    components: list[CADComponent],
    label_work: np.ndarray,
    real: PreparedImage,
    reg: RegistrationResult,
    dcfg: DetectionConfig,
    pcfg: PreprocessConfig,
) -> dict[int, Detection]:
    scale = real.scale
    cache = AlignedCache(real.color, label_work.shape, pcfg)
    work_masks = {
        c.stencil: resize_keep_aspect(c.clean_mask.astype(np.uint8), scale, nearest=True) > 0
        for c in components
        if c.inspectable and c.mask_crop is not None
    }
    surfaces = {
        c.stencil: work_masks[c.stencil]
        for c in components
        if c.inspectable and c.kind is ComponentKind.PANEL and c.stencil in work_masks
    }
    outline = assembly_outline(list(surfaces.values()), label_work.shape, dcfg.edge_tol_px + 2)
    out: dict[int, Detection] = {}
    signatures: dict[int, np.ndarray] = {}
    for c in components:
        if c.stencil not in work_masks:
            continue
        cm = work_masks[c.stencil]
        if not cm.any():
            continue
        surf = c.stencil if c.kind is ComponentKind.PANEL else component_surface(cm, surfaces)
        H = reg.H_for_surface(surf)
        al = cache.get(H)
        ys, xs = np.nonzero(cm)
        diag = float(np.hypot(xs.max() - xs.min(), ys.max() - ys.min()))
        if c.kind is ComponentKind.PANEL:
            # Panels define the registration itself; a local search would only
            # re-fit the same edges. They are verified in place.
            search = dcfg.search_min_px
        else:
            search = int(np.clip(dcfg.search_frac * diag, dcfg.search_min_px, dcfg.search_max_px))
        pad = search + dcfg.ring_px * 2 + 10
        h, w = cm.shape
        x0, y0 = max(0, xs.min() - pad), max(0, ys.min() - pad)
        x1, y1 = min(w, xs.max() + pad + 1), min(h, ys.max() + pad + 1)
        sl = (slice(y0, y1), slice(x0, x1))
        lab_patch = label_work[sl]
        comp_patch = cm[sl]
        own = lab_patch == c.stencil
        if c.kind is ComponentKind.PANEL:
            # Panels: every label change (silhouette, slots, part outlines)
            # is rigid geometry of the surface.
            er = cv2.erode(own.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            boundary = comp_patch & ~er
        else:
            # Hardware: outer silhouette only. Inner boundaries (e.g. washer
            # vs bolt head) move when a head spins or sits off-centre, which
            # would bias the position estimate.
            filled = binary_fill_holes(comp_patch)
            er = cv2.erode(filled.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            boundary = filled & ~er & comp_patch
        shared = None
        if c.kind is not ComponentKind.PANEL and outline is not None:
            shared = outline[sl]
            own_bnd = boundary & ~shared
            if own_bnd.sum() >= dcfg.min_exclusive_boundary * boundary.sum():
                boundary = own_bnd
            else:
                shared = None  # (almost) all of it lies on the outline: keep it
        patch = Patch(
            x0=x0,
            y0=y0,
            comp_mask=comp_patch,
            boundary=boundary,
            real_edges=al.prepared.edges[sl],
            real_dist=al.prepared.edge_dist[sl],
            real_ori=al.prepared.grad_ori[sl],
            real_lab=cv2.cvtColor(al.prepared.color[sl], cv2.COLOR_BGR2LAB),
            valid=al.valid[sl],
            other_parts=(lab_patch > 0) & ~own,
            shared=shared,
        )
        ev, sig = analyze(c.kind, patch, dcfg, search, c.aspect_ratio)
        if shared is not None and (shared & comp_patch).any():
            ev.methods.append("boundary on the assembly outline excluded (edge exists without the part)")
        if sig is not None:
            signatures[c.stencil] = sig
        dx, dy = ev.offset_work
        exp_c = c.centroid
        det_cad = (exp_c[0] + dx / scale, exp_c[1] + dy / scale)
        det_real_work = warp_points(H, np.array([[det_cad[0] * scale, det_cad[1] * scale]]))[0]
        bw, bh = c.bbox[2], c.bbox[3]
        out[c.stencil] = Detection(
            stencil=c.stencil,
            evidence=ev,
            search_px=search,
            surface=surf,
            H_work=H,
            expected_centroid=exp_c,
            detected_centroid_cad=det_cad,
            detected_centroid_real=(float(det_real_work[0] / scale), float(det_real_work[1] / scale)),
            expected_size=(float(bw), float(bh)),
            detected_size=(float(bw * ev.measured_scale), float(bh * ev.measured_scale)),
        )
    apply_family_consistency(components, out, signatures, dcfg)
    apply_peer_reference(components, out, dcfg)
    return out


def shape_peers(c: CADComponent, others: list[CADComponent], dcfg: DetectionConfig) -> list[CADComponent]:
    """Instances of the same family with comparable projected shape (area and
    aspect ratio), i.e. ones expected to look alike in this view."""
    peers = []
    for o in others:
        if o.stencil == c.stencil or o.family != c.family or not o.inspectable:
            continue
        ar = o.clean_area_px / max(1, c.clean_area_px)
        asp = (o.aspect_ratio or 1) / (c.aspect_ratio or 1)
        if (dcfg.peer_area_ratio[0] <= ar <= dcfg.peer_area_ratio[1]
                and dcfg.peer_aspect_ratio[0] <= asp <= dcfg.peer_aspect_ratio[1]):
            peers.append(o)
    return peers


def apply_family_consistency(
    components: list[CADComponent],
    dets: dict[int, Detection],
    signatures: dict[int, np.ndarray],
    dcfg: DetectionConfig,
) -> None:
    """Family-consistency cue: repeated parts (washers, bolt heads) should look
    alike *in the same photograph*. Each instance's pixel chroma is tested
    against a robust Gaussian of its shape-compatible peers' pooled pixels;
    the robust fit keeps one or two missing/defaced peers from distorting the
    reference. Needs at least ``min_family_peers`` peers, otherwise undefined
    (the cue is then simply not used)."""
    for c in components:
        if c.stencil not in signatures or c.stencil not in dets:
            continue
        peers = [o for o in shape_peers(c, components, dcfg) if o.stencil in signatures]
        ev = dets[c.stencil].evidence
        ev.n_family_peers = len(peers)
        if len(peers) < dcfg.min_family_peers:
            continue
        pooled = np.concatenate([signatures[o.stencil] for o in peers], axis=0)
        if len(pooled) > dcfg.max_family_samples:
            idx = np.random.default_rng(0).choice(len(pooled), dcfg.max_family_samples, replace=False)
            pooled = pooled[idx]
        ev.family_consistency = chroma_consistency(signatures[c.stencil], pooled)
        ev.methods.append(
            f"family chroma consistency vs {len(peers)} peer instances (robust MCD, 99% region)"
        )


def apply_peer_reference(
    components: list[CADComponent],
    dets: dict[int, Detection],
    dcfg: DetectionConfig,
) -> None:
    """Peer reference for geometric evidence: shape-compatible instances of
    the same family, in the same photograph, share lighting, blur and viewing
    angle, so they should show similar edge support and contour completeness.
    The median over the peers (robust to a minority of missing ones) is stored
    so that verification can judge each instance *relative* to its siblings.
    Computed from the values measured before this step only."""
    measured = {k: (d.evidence.edge_support, d.evidence.geometry) for k, d in dets.items()}
    for c in components:
        if c.stencil not in dets or c.kind is ComponentKind.PANEL:
            continue
        peers = [o for o in shape_peers(c, components, dcfg) if o.stencil in measured]
        if len(peers) < dcfg.min_family_peers:
            continue
        ev = dets[c.stencil].evidence
        ev.peer_edge_support = float(np.median([measured[o.stencil][0] for o in peers]))
        ev.peer_geometry = float(np.median([measured[o.stencil][1] for o in peers]))
        ev.methods.append(f"geometric evidence relative to {len(peers)} family peers (median)")
