"""Shared fixtures: small synthetic CAD/photo scenes with known geometry."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DATASET = ROOT / "AI_sample_CAD"

# Stencil values of the synthetic scene
PLATE, WASHER, HEX = 1, 2, 3


def hexagon(cx: float, cy: float, r: float, angle_deg: float = 0.0) -> np.ndarray:
    a = np.deg2rad(angle_deg + np.arange(6) * 60.0)
    return np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1).astype(np.int32)


def draw_scene(h=600, w=800, shift=(0, 0), missing=(), hex_angle=0.0, palette="cad", noise=0):
    """Return (bgr image, label image). A grey plate with a washer + hex bolt
    head and a second washer, on a textured background."""
    rng = np.random.default_rng(1)
    if palette == "cad":
        bg, plate_c, washer_c, hex_c = (20, 20, 20), (120, 90, 40), (90, 90, 90), (60, 60, 60)
        img = np.full((h, w, 3), bg, np.uint8)
    else:  # photo-like: different colours + textured background
        bg, plate_c, washer_c, hex_c = (170, 160, 150), (110, 110, 115), (205, 205, 210), (180, 180, 185)
        img = np.full((h, w, 3), bg, np.uint8)
        for _ in range(250):
            p = tuple(int(v) for v in rng.integers(0, [w, h]))
            cv2.circle(img, p, int(rng.integers(3, 12)), tuple(int(v) for v in rng.integers(80, 220, 3)), -1)
    lab = np.zeros((h, w), np.int32)
    dx, dy = shift
    x0, y0, x1, y1 = 150 + dx, 100 + dy, 650 + dx, 500 + dy
    cv2.rectangle(img, (x0, y0), (x1, y1), plate_c, -1)
    lab[max(0, y0): y1 + 1, max(0, x0): x1 + 1] = PLATE
    parts = [(WASHER, (300, 250), 60), (HEX, (300, 250), 32), (4, (500, 380), 45)]
    for st, (cx, cy), r in parts:
        if st in missing:
            continue
        cx, cy = cx + dx, cy + dy
        if st == HEX:
            poly = hexagon(cx, cy, r, hex_angle)
            cv2.fillPoly(img, [poly], hex_c)
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [poly], 1)
        else:
            cv2.circle(img, (cx, cy), r, washer_c, -1)
            m = np.zeros((h, w), np.uint8)
            cv2.circle(m, (cx, cy), r, 1, -1)
        lab[m > 0] = st
    if noise:
        img = np.clip(img.astype(np.int16) + rng.integers(-noise, noise + 1, img.shape), 0, 255).astype(np.uint8)
    return img, lab


@pytest.fixture
def synthetic_case(tmp_path):
    """A complete on-disk test case built from the synthetic scene."""
    cad, lab = draw_scene(palette="cad")
    real, _ = draw_scene(palette="photo", shift=(6, 4), noise=6)
    mask = np.zeros(lab.shape + (3,), np.uint8)
    mask[..., 2] = lab.astype(np.uint8)
    d = tmp_path / "case"
    d.mkdir()
    cv2.imwrite(str(d / "FG_00.png"), cad)
    cv2.imwrite(str(d / "BG_00.png"), real)
    cv2.imwrite(str(d / "Mask_00_00.bmp"), mask)
    comps = [
        {"NodeId": 0, "Name": "plate", "StencilValue": PLATE},
        {"NodeId": 0, "Name": "washer_1", "StencilValue": WASHER},
        {"NodeId": 0, "Name": "hex bolt_1", "StencilValue": HEX},
        {"NodeId": 0, "Name": "washer_2", "StencilValue": 4},
        {"NodeId": 0, "Name": "ghost_nut_1", "StencilValue": 9},
    ]
    (d / "0000.json").write_text(json.dumps({"0000_00.bmp": comps}), encoding="utf-8")
    return d


def pytest_collection_modifyitems(config, items):
    if not DATASET.exists():
        skip = pytest.mark.skip(reason="AI_sample_CAD dataset not present")
        for it in items:
            if "integration" in it.keywords:
                it.add_marker(skip)
