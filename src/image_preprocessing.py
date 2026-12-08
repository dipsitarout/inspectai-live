"""Real/CAD image preprocessing (Module B).

All functions are pure: inputs are never modified, so originals can always be
displayed next to processed results.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import PreprocessConfig


@dataclass
class PreparedImage:
    """An image prepared for analysis at a working scale."""

    original_shape: tuple[int, int]
    scale: float  # work = original * scale
    color: np.ndarray  # resized BGR (aspect ratio preserved)
    gray: np.ndarray  # raw grey
    enhanced: np.ndarray  # CLAHE + illumination-normalised grey (uint8)
    grad_mag: np.ndarray  # float32 gradient magnitude, normalised to [0,1]
    grad_ori: np.ndarray  # float32 gradient orientation (radians, mod pi)
    edges: np.ndarray  # Canny edges (uint8 0/255)
    edge_dist: np.ndarray  # float32 distance (px) to the nearest edge

    def to_work(self, pts: np.ndarray) -> np.ndarray:
        return np.asarray(pts, np.float64) * self.scale

    def to_original(self, pts: np.ndarray) -> np.ndarray:
        return np.asarray(pts, np.float64) / self.scale


def resize_keep_aspect(img: np.ndarray, scale: float, nearest: bool = False) -> np.ndarray:
    if abs(scale - 1.0) < 1e-9:
        return img.copy()
    interp = cv2.INTER_NEAREST if nearest else (cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    h, w = img.shape[:2]
    return cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=interp)


def normalize_illumination(gray: np.ndarray, sigma: float) -> np.ndarray:
    """Flat-field correction: divide by a heavy Gaussian blur of the image."""
    g = gray.astype(np.float32) + 1.0
    bg = cv2.GaussianBlur(g, (0, 0), sigma)
    norm = g / bg
    norm = cv2.normalize(norm, None, 0, 255, cv2.NORM_MINMAX)
    return norm.astype(np.uint8)


def apply_clahe(gray: np.ndarray, clip: float, grid: int) -> np.ndarray:
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(gray)


def gradients(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    g = cv2.GaussianBlur(gray, (0, 0), 1.0).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    p99 = float(np.percentile(mag, 99.5)) or 1.0
    mag = np.clip(mag / p99, 0, 1)
    ori = np.mod(np.arctan2(gy, gx), np.pi).astype(np.float32)
    return mag, ori


def prepare(
    img_bgr: np.ndarray,
    cfg: PreprocessConfig,
    denoise: bool = True,
    scale: float | None = None,
) -> PreparedImage:
    """Build the analysis representation. ``scale`` overrides cfg.work_scale
    (use 1.0 for an image that is already at work resolution)."""
    scale = cfg.work_scale if scale is None else scale
    work = resize_keep_aspect(img_bgr, scale)
    if denoise:
        # Edge-preserving smoothing suppresses sensor noise / JPEG artefacts.
        work_s = cv2.bilateralFilter(work, 5, 30, 5)
    else:
        work_s = work
    gray = cv2.cvtColor(work_s, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(work_s, cv2.COLOR_BGR2LAB)
    l_eq = apply_clahe(lab[..., 0], cfg.clahe_clip, cfg.clahe_grid)
    enhanced = apply_clahe(
        normalize_illumination(l_eq, cfg.illumination_sigma), cfg.clahe_clip, cfg.clahe_grid
    )
    mag, ori = gradients(l_eq)
    edges = cv2.Canny(l_eq, cfg.canny_low, cfg.canny_high, L2gradient=True)
    dist = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 3)
    return PreparedImage(
        original_shape=img_bgr.shape[:2],
        scale=scale,
        color=work,
        gray=gray,
        enhanced=enhanced,
        grad_mag=mag,
        grad_ori=ori,
        edges=edges,
        edge_dist=dist,
    )


def detect_roi(fg_mask: np.ndarray, margin_frac: float = 0.05) -> tuple[int, int, int, int]:
    """Bounding box (x, y, w, h) of the foreground with a relative margin."""
    ys, xs = np.nonzero(fg_mask)
    if len(xs) == 0:
        h, w = fg_mask.shape[:2]
        return 0, 0, w, h
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    mx = int((x1 - x0) * margin_frac)
    my = int((y1 - y0) * margin_frac)
    h, w = fg_mask.shape[:2]
    x0, y0 = max(0, x0 - mx), max(0, y0 - my)
    x1, y1 = min(w - 1, x1 + mx), min(h - 1, y1 + my)
    return int(x0), int(y0), int(x1 - x0 + 1), int(y1 - y0 + 1)
