"""CAD component export utilities (Module A outputs).

Saves an individual binary mask and RGBA crop for every CAD component and a
component table, so each extracted part can be reviewed on its own.
"""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

from .pipeline import CADModel
from .data_loader import load_color


def export_component_crops(model: CADModel, out_dir: Path, pad: int = 12) -> list[Path]:
    cad = load_color(model.test_case.cad_path)
    out_dir = Path(out_dir) / model.test_case.name
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for c in model.components:
        if c.bbox is None or c.mask_crop is None:
            continue
        x, y, w, h = c.bbox
        y0, x0 = max(0, y - pad), max(0, x - pad)
        y1, x1 = min(cad.shape[0], y + h + pad), min(cad.shape[1], x + w + pad)
        m = c.mask_window(x0, y0, x1 - x0, y1 - y0)
        rgba = cv2.cvtColor(cad[y0:y1, x0:x1], cv2.COLOR_BGR2BGRA)
        rgba[..., 3] = np.where(m, 255, 40).astype(np.uint8)
        safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in c.name)
        p = out_dir / f"{c.stencil:02d}_{safe}_{c.visibility.value.lower()}.png"
        cv2.imwrite(str(p), rgba)
        cv2.imwrite(str(p.with_name(p.stem + "_mask.png")), (m * 255).astype(np.uint8))
        written.append(p)
    table = out_dir / "components.csv"
    with table.open("w", newline="", encoding="utf-8") as fh:
        rows = [c.summary() for c in model.components]
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    written.append(table)
    return written
