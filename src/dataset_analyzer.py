"""Dataset inspection report (Phase 1).

Everything reported here is computed from the files; nothing is assumed:
image sizes/channels, mask encoding, unique stencil values, JSON schema,
empty and fringe-only components, disconnected regions, differences between
the real-image variants, and how well CAD and photo perspectives agree.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .config import MaskConfig  # noqa: E402
from .data_loader import discover_dataset, load_color, load_raw  # noqa: E402
from .mask_processor import Visibility, component_colors, extract_components  # noqa: E402


def image_info(path: Path) -> dict:
    raw = load_raw(path)
    ch = 1 if raw.ndim == 2 else raw.shape[2]
    info = {"file": path.name, "width": int(raw.shape[1]), "height": int(raw.shape[0]),
            "channels": int(ch), "dtype": str(raw.dtype), "bytes": path.stat().st_size}
    if ch == 4:
        a = raw[..., 3]
        info["alpha_unique"] = np.unique(a)[:10].tolist()
        info["alpha_note"] = "fully opaque" if a.min() == 255 else "has transparency"
    return info


def variant_differences(base: Path, other: Path, thr: int = 40, min_area: int = 500) -> dict:
    a = load_color(base).astype(np.int16)
    b = load_color(other).astype(np.int16)
    if a.shape != b.shape:
        return {"comparable": False, "reason": f"size {a.shape} vs {b.shape}"}
    diff = np.abs(a - b).max(2)
    m = cv2.morphologyEx((diff > thr).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(m)
    regions = [
        {"x": int(s[0]), "y": int(s[1]), "w": int(s[2]), "h": int(s[3]), "area": int(s[4])}
        for s in st[1:] if s[4] >= min_area
    ]
    union = None
    if regions:
        x0 = min(r["x"] for r in regions)
        y0 = min(r["y"] for r in regions)
        x1 = max(r["x"] + r["w"] for r in regions)
        y1 = max(r["y"] + r["h"] for r in regions)
        union = [x0, y0, x1 - x0, y1 - y0]
    return {"comparable": True, "changed_pixels": int(m.sum()),
            "changed_fraction": float(m.mean()), "regions": regions, "changed_bbox": union}


def perspective_check(cad: np.ndarray, real: np.ndarray, fg: np.ndarray) -> dict:
    """Quick, transform-free check of how well the CAD silhouette sits on real
    edges (chance-corrected); full registration is done by the pipeline."""
    s = 0.25
    g = cv2.cvtColor(cv2.resize(real, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    e = cv2.Canny(cv2.createCLAHE(2.0, (8, 8)).apply(g), 40, 110)
    dist = cv2.distanceTransform(255 - e, cv2.DIST_L2, 3)
    f = cv2.resize(fg.astype(np.uint8), (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST)
    b = f ^ cv2.erode(f, np.ones((3, 3), np.uint8))
    near = dist <= 2
    raw = float(near[b > 0].mean()) if b.any() else 0.0
    chance = float(near.mean())
    return {"same_resolution": cad.shape == real.shape,
            "silhouette_edge_support_identity": round(raw, 4),
            "chance_level": round(chance, 4),
            "interpretation": "CAD silhouette aligns with photo edges without any transform"
            if raw > 2 * chance else "CAD and photo are not aligned; registration required"}


def analyze_dataset(dataset_root: Path, cfg: MaskConfig | None = None) -> dict:
    cfg = cfg or MaskConfig()
    report = {"dataset_root": str(dataset_root), "test_cases": {}}
    for name, tc in discover_dataset(dataset_root).items():
        raw = load_raw(tc.mask_path)
        comps, enc, orphans = extract_components(raw, tc.components, cfg)
        fg = raw[..., 2] > 0 if raw.ndim == 3 else raw > 0
        cad = load_color(tc.cad_path)
        tcr = {
            "files": {
                "cad": image_info(tc.cad_path),
                "mask": image_info(tc.mask_path),
                "json": tc.json_path.name,
                "real": [image_info(p) for p in tc.real_paths],
            },
            "json_schema": {
                "root_key": tc.json_mask_key,
                "root_key_matches_mask_filename": tc.json_mask_key == tc.mask_path.name,
                "entries": len(tc.components),
                "fields": ["NodeId", "Name", "StencilValue"],
                "node_ids": sorted({c.node_id for c in tc.components}),
            },
            "mask_encoding": {
                "channels_with_data": enc.channels_used,
                "mode": enc.mode,
                "unique_values": enc.unique_values,
                "pixel_counts": {str(k): v for k, v in enc.counts.items()},
                "stencils_in_mask_not_in_json": orphans,
                "stencils_in_json_not_in_mask": [c.stencil for c in comps if c.visibility is Visibility.EMPTY],
            },
            "components": [c.summary() for c in comps],
            "visibility_counts": {
                v.value: sum(c.visibility is v for c in comps) for v in Visibility
            },
            "warnings": tc.warnings,
            "perspective": perspective_check(cad, load_color(tc.baseline_real), fg),
            "variants": {
                p.name: variant_differences(tc.baseline_real, p)
                for p in tc.real_paths if p != tc.baseline_real
            },
        }
        report["test_cases"][name] = tcr
    return report


def _component_gallery(ax_list, cad, comps):
    vis = [c for c in comps if c.inspectable]
    for ax, c in zip(ax_list, vis):
        x, y, w, h = c.bbox
        pad = max(10, int(0.15 * max(w, h)))
        crop = cad[max(0, y - pad): y + h + pad, max(0, x - pad): x + w + pad].copy()
        m = c.mask_window(max(0, x - pad), max(0, y - pad), crop.shape[1], crop.shape[0])
        tint = crop.copy()
        tint[m] = (0.5 * tint[m] + 0.5 * np.array([230, 140, 30])).astype(np.uint8)
        ax.imshow(cv2.cvtColor(tint, cv2.COLOR_BGR2RGB))
        ax.set_title(f"[{c.stencil}] {c.name[:22]}", fontsize=7)
        ax.axis("off")
    for ax in ax_list[len(vis):]:
        ax.axis("off")


def dataset_figure(dataset_root: Path, out_path: Path) -> Path:
    cases = discover_dataset(dataset_root)
    fig = plt.figure(figsize=(18, 6.5 * len(cases)), facecolor="white")
    rows = len(cases) * 2
    gs = fig.add_gridspec(rows, 8, height_ratios=[3, 1.4] * len(cases), hspace=0.35, wspace=0.08)
    for i, (name, tc) in enumerate(cases.items()):
        raw = load_raw(tc.mask_path)
        comps, _, _ = extract_components(raw, tc.components, MaskConfig())
        labels = raw[..., 2].astype(np.int32)
        cad = load_color(tc.cad_path)
        real = load_color(tc.baseline_real)
        cols = component_colors(max(int(labels.max()) + 1, 2))
        col = cols[labels % len(cols)]
        col[labels == 0] = 0
        panels = [(real, f"{name}: physical photo ({tc.baseline_real.name})"),
                  (cad, f"CAD rendering ({tc.cad_path.name})"),
                  (col, f"Segmentation mask ({tc.mask_path.name}), stencil in R channel")]
        for j, (im, title) in enumerate(panels):
            ax = fig.add_subplot(gs[2 * i, j * 8 // 3: (j + 1) * 8 // 3 if j < 2 else 8])
            ax.imshow(cv2.cvtColor(cv2.resize(im, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_NEAREST),
                                   cv2.COLOR_BGR2RGB))
            ax.set_title(title, fontsize=10)
            ax.axis("off")
        _component_gallery([fig.add_subplot(gs[2 * i + 1, k]) for k in range(8)], cad, comps)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return out_path


def report_markdown(rep: dict) -> str:
    L = ["# Dataset Inspection Report", "", f"Dataset root: `{rep['dataset_root']}`", ""]
    for name, t in rep["test_cases"].items():
        f = t["files"]
        L += [f"## {name}", "", "### Files", "", "| Role | File | Size (WxH) | Channels |", "|---|---|---|---|"]
        L.append(f"| CAD | {f['cad']['file']} | {f['cad']['width']}x{f['cad']['height']} | {f['cad']['channels']} |")
        L.append(f"| Mask | {f['mask']['file']} | {f['mask']['width']}x{f['mask']['height']} | {f['mask']['channels']} |")
        for r in f["real"]:
            L.append(f"| Real | {r['file']} | {r['width']}x{r['height']} | {r['channels']} ({r.get('alpha_note', '')}) |")
        js = t["json_schema"]
        L += ["", "### JSON", "",
              f"- Root key: `{js['root_key']}` - matches mask filename: **{js['root_key_matches_mask_filename']}**",
              f"- Entries: {js['entries']}; fields: {', '.join(js['fields'])}; NodeIds: {js['node_ids']}"]
        me = t["mask_encoding"]
        L += ["", "### Mask encoding", "",
              f"- Channels carrying data: {me['channels_with_data']} -> mode `{me['mode']}`",
              f"- Unique stencil values: {me['unique_values']}",
              f"- In mask but not in JSON: {me['stencils_in_mask_not_in_json'] or 'none'}",
              f"- In JSON but absent from mask (CAD-data issue): {me['stencils_in_json_not_in_mask'] or 'none'}",
              f"- Visibility classes: {t['visibility_counts']}"]
        L += ["", "### Components", "",
              "| ID | Name | Family | Visibility | Pixels | Regions | Largest region | BBox |",
              "|---|---|---|---|---|---|---|---|"]
        for c in t["components"]:
            L.append(f"| {c['stencil']} | {c['name']} | {c['family']} | {c['visibility']} | {c['area_px']} | "
                     f"{c['n_regions']} | {c['dominant_area_px']} | {c['bbox']} |")
        p = t["perspective"]
        L += ["", "### CAD vs photo perspective", "",
              f"- Same resolution: {p['same_resolution']}",
              f"- CAD silhouette edge support with no transform: {p['silhouette_edge_support_identity']} "
              f"(chance {p['chance_level']}) -> {p['interpretation']}"]
        if t["variants"]:
            L += ["", "### Real-image variants vs baseline", ""]
            for v, d in t["variants"].items():
                if not d.get("comparable"):
                    L.append(f"- {v}: not comparable ({d.get('reason')})")
                    continue
                L.append(f"- **{v}**: {d['changed_pixels']} changed px ({100 * d['changed_fraction']:.3f}%), "
                         f"{len(d['regions'])} region(s), bounding box {d['changed_bbox']}")
        if t["warnings"]:
            L += ["", "### Warnings", ""] + [f"- {w}" for w in t["warnings"]]
        L.append("")
    return "\n".join(L)


def write_dataset_report(dataset_root: Path, out_root: Path) -> dict[str, Path]:
    rep = analyze_dataset(dataset_root)
    d = out_root / "reports"
    d.mkdir(parents=True, exist_ok=True)
    pj = d / "dataset_inspection.json"
    pj.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    pm = d / "dataset_inspection.md"
    pm.write_text(report_markdown(rep), encoding="utf-8")
    pf = dataset_figure(dataset_root, out_root / "overlays" / "dataset_overview.png")
    return {"json": pj, "markdown": pm, "figure": pf}
