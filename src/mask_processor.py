"""Stencil-mask decoding and CAD component extraction (Module A).

The encoding is *verified from data* rather than assumed: we look at which
channels carry non-zero values. For the supplied dataset only the R channel
(BGR index 2) is used, but multi-channel encodings are decoded as
``R + 256*G + 65536*B``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum

import cv2
import numpy as np
from scipy.ndimage import find_objects

from .config import MaskConfig
from .data_loader import ComponentSpec


class Visibility(str, Enum):
    VISIBLE = "VISIBLE"  # has a solid region: inspectable in this view
    FRINGE_ONLY = "FRINGE_ONLY"  # only anti-aliasing fragments: occluded
    EMPTY = "EMPTY"  # no pixels at all: CAD-data issue


class ComponentKind(str, Enum):
    WASHER = "washer"
    HEX_FASTENER = "hex_fastener"  # nuts, bolt heads
    PANEL = "panel"  # covers, plates, box surfaces
    GENERIC = "generic"


@dataclass
class StencilEncoding:
    channels_used: list[str]
    mode: str  # "single:R" | "packed"
    unique_values: list[int]
    counts: dict[int, int]


@dataclass
class CADComponent:
    stencil: int
    name: str
    family: str
    kind: ComponentKind
    visibility: Visibility
    area_px: int  # all pixels carrying the stencil
    clean_area_px: int  # pixels in non-fringe regions
    n_regions: int
    n_solid_regions: int
    dominant_area_px: int
    bbox: tuple[int, int, int, int] | None = None  # x, y, w, h of clean mask
    centroid: tuple[float, float] | None = None
    aspect_ratio: float | None = None
    circularity: float | None = None
    solidity: float | None = None
    extent: float | None = None
    hu_moments: list[float] = field(default_factory=list)
    contour: np.ndarray | None = None  # largest external contour (N,1,2)
    # Memory: only the bounding-box crop of the mask is stored (a full-size
    # 4032x3024 bool mask per component would cost ~12 MB each).
    mask_crop: np.ndarray | None = None  # bool, image[y0:y0+h, x0:x0+w] of the clean mask
    mask_origin: tuple[int, int] = (0, 0)  # (x0, y0) of mask_crop
    image_shape: tuple[int, int] | None = None  # (H, W) of the CAD image
    notes: list[str] = field(default_factory=list)

    @property
    def clean_mask(self) -> np.ndarray | None:
        """Full-resolution bool mask, materialised on demand (not cached)."""
        if self.mask_crop is None or self.image_shape is None:
            return None
        full = np.zeros(self.image_shape, bool)
        x0, y0 = self.mask_origin
        hh, ww = self.mask_crop.shape
        full[y0:y0 + hh, x0:x0 + ww] = self.mask_crop
        return full

    def mask_window(self, x: int, y: int, w: int, h: int) -> np.ndarray:
        """Clean mask over an image window, without building the full mask."""
        out = np.zeros((h, w), bool)
        if self.mask_crop is None:
            return out
        x0, y0 = self.mask_origin
        hh, ww = self.mask_crop.shape
        ix0, iy0 = max(x, x0), max(y, y0)
        ix1, iy1 = min(x + w, x0 + ww), min(y + h, y0 + hh)
        if ix1 > ix0 and iy1 > iy0:
            out[iy0 - y:iy1 - y, ix0 - x:ix1 - x] = self.mask_crop[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0]
        return out

    @property
    def inspectable(self) -> bool:
        return self.visibility is Visibility.VISIBLE

    def summary(self) -> dict:
        return {
            "stencil": self.stencil,
            "name": self.name,
            "family": self.family,
            "kind": self.kind.value,
            "visibility": self.visibility.value,
            "area_px": self.area_px,
            "clean_area_px": self.clean_area_px,
            "n_regions": self.n_regions,
            "n_solid_regions": self.n_solid_regions,
            "dominant_area_px": self.dominant_area_px,
            "bbox": list(self.bbox) if self.bbox else None,
            "centroid": [round(c, 2) for c in self.centroid] if self.centroid else None,
            "aspect_ratio": _r(self.aspect_ratio),
            "circularity": _r(self.circularity),
            "solidity": _r(self.solidity),
            "extent": _r(self.extent),
            "notes": "; ".join(self.notes),
        }


def _r(v: float | None, n: int = 4) -> float | None:
    return None if v is None else round(float(v), n)


def analyze_encoding(mask_raw: np.ndarray) -> StencilEncoding:
    if mask_raw.ndim == 2:
        vals = mask_raw.astype(np.int64)
        used = ["GRAY"]
        mode = "single:GRAY"
    else:
        names = ["B", "G", "R", "A"][: mask_raw.shape[2]]
        used = [n for i, n in enumerate(names[:3]) if mask_raw[..., i].any()]
        if len(used) <= 1:
            idx = names.index(used[0]) if used else 2
            vals = mask_raw[..., idx].astype(np.int64)
            mode = f"single:{used[0] if used else 'R'}"
        else:
            b, g, r = (mask_raw[..., i].astype(np.int64) for i in range(3))
            vals = r + 256 * g + 65536 * b
            mode = "packed"
    u, c = np.unique(vals, return_counts=True)
    return StencilEncoding(used, mode, u.tolist(), dict(zip(u.tolist(), c.tolist())))


def decode_stencil(mask_raw: np.ndarray) -> np.ndarray:
    """Return a 2-D int32 label image of stencil values."""
    if mask_raw.ndim == 2:
        return mask_raw.astype(np.int32)
    used = [i for i in range(3) if mask_raw[..., i].any()]
    if len(used) <= 1:
        return mask_raw[..., used[0] if used else 2].astype(np.int32)
    b, g, r = (mask_raw[..., i].astype(np.int32) for i in range(3))
    return r + 256 * g + 65536 * b


_BREP_SUFFIX = re.compile(r"_brep_\d+(\.\d+)?$")
_INSTANCE_SUFFIX = re.compile(r"[\s_\-]+\d+$")


def family_of(name: str) -> str:
    """Normalise an instance name to its repeated-component family.

    Exactly one instance suffix is removed, so 'Nuts_M10_5' -> 'nuts_m10'
    (not 'nuts_m'), and CAD export suffixes like '_BRep_1.019' are dropped.
    """
    s = name.strip().lower()
    stripped = _BREP_SUFFIX.sub("", s)
    if stripped == s:
        stripped = _INSTANCE_SUFFIX.sub("", s)
    s = re.sub(r"[\s\-]+", "_", stripped).strip("_")
    return s or name.lower()


def kind_of(name: str) -> ComponentKind:
    s = name.lower()
    if "washer" in s:
        return ComponentKind.WASHER
    if "nut" in s or "bolt" in s or "hex" in s or "screw" in s:
        return ComponentKind.HEX_FASTENER
    if any(k in s for k in ("cover", "plate", "box", "panel", "frame")):
        return ComponentKind.PANEL
    return ComponentKind.GENERIC


def extract_component(
    labels: np.ndarray,
    spec: ComponentSpec,
    cfg: MaskConfig,
    bbox_slice: tuple[slice, slice] | None = None,
) -> CADComponent:
    h, w = labels.shape
    img_area = h * w
    if bbox_slice is None:
        sl = find_objects(np.where(labels == spec.stencil, 1, 0))
        bbox_slice = sl[0] if sl else None
    area = 0
    if bbox_slice is not None:
        sub_labels = labels[bbox_slice]
        area = int(np.count_nonzero(sub_labels == spec.stencil))
    base = dict(
        stencil=spec.stencil,
        name=spec.name,
        family=family_of(spec.name),
        kind=kind_of(spec.name),
    )
    if area == 0:
        return CADComponent(
            **base,
            visibility=Visibility.EMPTY,
            area_px=0,
            clean_area_px=0,
            n_regions=0,
            n_solid_regions=0,
            dominant_area_px=0,
            notes=["No pixels in the mask for this StencilValue (unresolved CAD-data issue)"],
        )

    # Restrict connected-component analysis to the bounding box for speed.
    y0, x0 = bbox_slice[0].start, bbox_slice[1].start
    y1, x1 = bbox_slice[0].stop, bbox_slice[1].stop
    sub = (labels[y0:y1, x0:x1] == spec.stencil).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(sub, connectivity=8)
    region_areas = stats[1:, cv2.CC_STAT_AREA]
    min_region = max(4, int(cfg.min_region_frac * img_area))
    solid_ids = [i + 1 for i, a in enumerate(region_areas) if a >= min_region]
    dominant = int(region_areas.max())
    clean_sub = np.isin(lab, solid_ids) if solid_ids else np.zeros_like(sub, bool)
    clean_area = int(clean_sub.sum())

    min_visible = cfg.min_visible_frac * img_area
    if dominant >= min_visible and dominant / area >= cfg.min_dominant_share:
        vis = Visibility.VISIBLE
    else:
        vis = Visibility.FRINGE_ONLY

    comp = CADComponent(
        **base,
        visibility=vis,
        area_px=area,
        clean_area_px=clean_area,
        n_regions=int(n - 1),
        n_solid_regions=len(solid_ids),
        dominant_area_px=dominant,
    )
    if vis is Visibility.FRINGE_ONLY:
        comp.notes.append(
            f"Only boundary/anti-aliasing fragments visible ({n - 1} regions, "
            f"largest {dominant} px): occluded in this CAD view"
        )
        # Keep geometry of whatever is there for display purposes.
        clean_sub = sub.astype(bool)

    comp.mask_crop = clean_sub.copy()
    comp.mask_origin = (int(x0), int(y0))
    comp.image_shape = (int(h), int(w))
    cys, cxs = np.nonzero(clean_sub)
    bx0, by0 = int(cxs.min()) + x0, int(cys.min()) + y0
    bw, bh = int(cxs.max() - cxs.min() + 1), int(cys.max() - cys.min() + 1)
    comp.bbox = (bx0, by0, bw, bh)
    comp.centroid = (float(cxs.mean() + x0), float(cys.mean() + y0))
    comp.aspect_ratio = bw / bh if bh else None
    comp.extent = clean_sub.sum() / float(bw * bh)

    u8 = clean_sub.astype(np.uint8)
    contours, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if contours:
        c = max(contours, key=cv2.contourArea)
        ca = cv2.contourArea(c)
        per = cv2.arcLength(c, True)
        hull_a = cv2.contourArea(cv2.convexHull(c))
        comp.circularity = 4 * np.pi * ca / (per * per) if per > 0 else None
        comp.solidity = ca / hull_a if hull_a > 0 else None
        comp.contour = c + np.array([[x0, y0]], dtype=c.dtype)
        hu = cv2.HuMoments(cv2.moments(u8, binaryImage=True)).ravel()
        comp.hu_moments = [float(-np.sign(v) * np.log10(abs(v))) if v != 0 else 0.0 for v in hu]
    if comp.n_solid_regions > 1:
        comp.notes.append(f"{comp.n_solid_regions} disconnected solid regions")
    return comp


def extract_components(
    mask_raw: np.ndarray, specs: list[ComponentSpec], cfg: MaskConfig
) -> tuple[list[CADComponent], StencilEncoding, list[int]]:
    """Extract every JSON component. Also returns stencil values present in the
    mask but absent from the JSON (orphans)."""
    enc = analyze_encoding(mask_raw)
    labels = decode_stencil(mask_raw)
    max_label = int(labels.max())
    # One pass over the image gives the bounding slice of every label value.
    slices = find_objects(labels, max_label=max_label) if max_label > 0 else []
    comps = []
    for s in specs:
        sl = slices[s.stencil - 1] if 0 < s.stencil <= len(slices) else None
        comps.append(extract_component(labels, s, cfg, sl))
    known = {s.stencil for s in specs}
    orphans = [v for v in enc.unique_values if v != 0 and v not in known]
    return comps, enc, orphans


def component_colors(n: int, seed: int = 7) -> np.ndarray:
    """Deterministic, distinct BGR colours for label visualisation."""
    hsv = np.zeros((n, 1, 3), np.uint8)
    rng = np.random.default_rng(seed)
    hsv[:, 0, 0] = (np.arange(n) * 180 / max(n, 1) * 7) % 180
    hsv[:, 0, 1] = rng.integers(150, 255, n)
    hsv[:, 0, 2] = rng.integers(170, 255, n)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[:, 0, :]
