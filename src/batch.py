"""Batch inspection: many photographs of one assembly type in one run.

Every photo is inspected independently (parallel worker processes). A photo
that fails (unreadable file, registration error, ...) is reported as an
error row with its message; it never stops the batch and is never dropped
from the summary. Results can be recorded in the inspection history and
exported (summary CSV / JSON / Markdown, one certificate per photo, recurring
defect heatmap).
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
MAX_BATCH = 100

_W: dict = {}


def _init(dataset_root: str, work_scale):
    logging.basicConfig(level=logging.WARNING)
    _W["root"], _W["ws"] = Path(dataset_root), work_scale


def _inspect(case: str, path: str):
    """Worker: inspect one photo. Returns (path, result or None, error or None, seconds)."""
    from .config import InspectAIConfig
    from .data_loader import discover_dataset, load_color
    from .pipeline import InspectionPipeline

    t0 = time.perf_counter()
    try:
        if "pipe" not in _W:
            cfg = InspectAIConfig()
            if _W.get("ws"):
                cfg.preprocess.work_scale = _W["ws"]
            _W["pipe"], _W["cases"] = InspectionPipeline(cfg), discover_dataset(_W["root"])
        tc = _W["cases"][case]
        img = load_color(Path(path))
        res = _W["pipe"].run(tc, tc.baseline_real, real_image=img, real_name=Path(path).name)
        return path, res, None, time.perf_counter() - t0
    except Exception as e:  # reported per photo, never hidden
        log.exception("batch item %s failed", path)
        return path, None, f"{type(e).__name__}: {e}", time.perf_counter() - t0


@dataclass
class BatchItem:
    path: str
    name: str
    result: object | None = None
    error: str | None = None
    seconds: float = 0.0
    inspection_id: str | None = None

    def summary(self) -> dict:
        if self.result is None:
            return {"photo": self.name, "status": "ERROR", "error": self.error, "aqi": None, "grade": "ERROR",
                    "missing": None, "review": None, "present": None, "inspectable": None, "geometric_warnings": None,
                    "registration": None, "seconds": round(self.seconds, 1), "inspection_id": self.inspection_id,
                    "missing_ids": "", "review_ids": ""}
        from .quality_index import assembly_quality

        r = self.result
        q = assembly_quality(r)
        c = r.counts()
        miss = [cr.component.stencil for cr in r.components if cr.component.inspectable
                and cr.verdict.status.value == "ABSENT"]
        rev = [cr.component.stencil for cr in r.components if cr.component.inspectable
               and cr.verdict.status.value == "UNCERTAIN"]
        return {"photo": self.name, "status": r.overall_status, "error": None, "aqi": q.aqi, "grade": q.grade,
                "missing": c["absent"], "review": c["uncertain"], "present": c["present"],
                "inspectable": c["expected_visible"], "geometric_warnings": c["geometric_warnings"],
                "registration": r.registration.status.value, "seconds": round(self.seconds, 1),
                "inspection_id": self.inspection_id,
                "missing_ids": " ".join(map(str, miss)), "review_ids": " ".join(map(str, rev))}


@dataclass
class Batch:
    batch_id: str
    test_case: str
    items: list[BatchItem] = field(default_factory=list)
    started_utc: str = ""
    wall_s: float = 0.0
    workers: int = 1

    def rows(self) -> list[dict]:
        return [it.summary() for it in self.items]

    def aggregate(self) -> dict:
        rows = self.rows()
        ok = [r for r in rows if r["status"] != "ERROR"]
        grades: dict[str, int] = {}
        for r in rows:
            grades[r["grade"]] = grades.get(r["grade"], 0) + 1
        return {
            "photos": len(rows), "inspected": len(ok), "errors": len(rows) - len(ok),
            "grades": grades,
            "assemblies_with_missing_parts": sum(1 for r in ok if r["missing"]),
            "assemblies_needing_review": sum(1 for r in ok if r["grade"] in ("REVIEW", "REJECT", "NOT ASSESSABLE")),
            "mean_aqi": round(float(np.mean([r["aqi"] for r in ok if r["aqi"] is not None])), 1)
            if any(r["aqi"] is not None for r in ok) else None,
            "wall_time_s": round(self.wall_s, 1), "workers": self.workers,
            "throughput_photos_per_min": round(60.0 * len(rows) / self.wall_s, 2) if self.wall_s else None,
            "mean_seconds_per_photo": round(float(np.mean([r["seconds"] for r in rows])), 1) if rows else None,
        }

    def component_frequency(self) -> list[dict]:
        """Per component: in how many photos it was missing / in review."""
        acc: dict[int, dict] = {}
        for it in self.items:
            if it.result is None:
                continue
            for cr in it.result.components:
                if not cr.component.inspectable:
                    continue
                a = acc.setdefault(cr.component.stencil, {"stencil": cr.component.stencil, "name": cr.component.name,
                                                          "inspected": 0, "missing": 0, "review": 0})
                a["inspected"] += 1
                a["missing"] += cr.verdict.status.value == "ABSENT"
                a["review"] += cr.verdict.status.value == "UNCERTAIN"
        out = sorted(acc.values(), key=lambda a: (-a["missing"], -a["review"], a["stencil"]))
        for a in out:
            a["missing_rate"] = round(a["missing"] / a["inspected"], 4)
            a["review_rate"] = round(a["review"] / a["inspected"], 4)
        return out


def collect_images(paths: list[str | Path]) -> list[Path]:
    out = []
    for p in map(Path, paths):
        if p.is_dir():
            out += sorted(q for q in p.iterdir() if q.suffix.lower() in IMAGE_EXT)
        elif p.suffix.lower() in IMAGE_EXT:
            out.append(p)
        else:
            raise ValueError(f"not an image or folder: {p}")
    if not out:
        raise ValueError("no images found")
    if len(out) > MAX_BATCH:
        raise ValueError(f"{len(out)} images; the batch limit is {MAX_BATCH}")
    return out


def run_batch(dataset_root: Path, test_case: str, images: list[Path], workers: int | None = None,
              work_scale: float | None = None, progress=None, pipeline=None) -> Batch:
    """Inspect every image against ``test_case``'s CAD. ``progress(done, total, item)`` is
    called after each photo. ``pipeline``: an existing engine to reuse (forces in-process mode;
    its own work_scale is used), so a memory-limited host does not hold two engines."""
    if pipeline is not None:
        workers, work_scale = 1, pipeline.cfg.preprocess.work_scale
    workers = max(1, min(workers or max(1, (os.cpu_count() or 2) // 3), len(images)))
    b = Batch(f"BATCH-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4].upper()}", test_case,
              started_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), workers=workers)
    t0 = time.perf_counter()
    order = {str(p): i for i, p in enumerate(images)}
    items: list[BatchItem | None] = [None] * len(images)
    if workers == 1:
        # In-process: build a fresh engine for this batch and drop it afterwards, so a later batch
        # at another work_scale never reuses a stale engine and the memory is returned.
        _W.clear()
        _init(str(dataset_root), work_scale)
        if pipeline is not None:
            from .data_loader import discover_dataset

            _W["pipe"], _W["cases"] = pipeline, discover_dataset(Path(dataset_root))
        try:
            for k, p in enumerate(images):
                path, res, err, s = _inspect(test_case, str(p))
                items[k] = BatchItem(path, Path(path).name, res, err, s)
                if progress:
                    progress(k + 1, len(images), items[k])
        finally:
            _W.clear()
    else:
        with ProcessPoolExecutor(workers, initializer=_init, initargs=(str(dataset_root), work_scale)) as ex:
            futs = [ex.submit(_inspect, test_case, str(p)) for p in images]
            done = 0
            for f in as_completed(futs):
                path, res, err, s = f.result()
                it = BatchItem(path, Path(path).name, res, err, s)
                items[order[path]] = it
                done += 1
                if progress:
                    progress(done, len(images), it)
    b.items = [it for it in items if it is not None]
    b.wall_s = time.perf_counter() - t0
    return b


def record_batch(b: Batch, store, operator: str, station: str | None = None) -> None:
    from .data_loader import load_color

    for it in b.items:
        if it.result is not None and it.inspection_id is None:
            it.inspection_id = store.record(it.result, operator=operator, station=station,
                                            source=f"batch:{b.batch_id}", image=load_color(Path(it.path)))


def batch_markdown(b: Batch) -> str:
    a = b.aggregate()
    L = [f"# Batch inspection {b.batch_id}", "", f"Assembly type (CAD): {b.test_case} · started {b.started_utc} · "
         f"{a['photos']} photos · {a['workers']} worker(s) · {a['wall_time_s']} s "
         f"({a['throughput_photos_per_min']} photos/min)", "",
         f"Grades: {a['grades']} · with missing parts: {a['assemblies_with_missing_parts']} · needing a decision: "
         f"{a['assemblies_needing_review']} · errors: {a['errors']} · mean AQI {a['mean_aqi']}", "",
         "| Photo | Grade | AQI | Missing (IDs) | Review (IDs) | Registration | Time (s) | Error |",
         "|---|---|---|---|---|---|---|---|"]
    L += [f"| {r['photo']} | {r['grade']} | {r['aqi']} | {r['missing']} ({r['missing_ids']}) | {r['review']} "
          f"({r['review_ids']}) | {r['registration']} | {r['seconds']} | {r['error'] or ''} |" for r in b.rows()]
    L += ["", "## Components most often missing or in review", "", "| ID | Component | Inspected | Missing | Review |",
          "|---|---|---|---|---|"]
    L += [f"| {c['stencil']} | {c['name']} | {c['inspected']} | {c['missing']} | {c['review']} |"
          for c in b.component_frequency() if c["missing"] or c["review"]] or ["| - | none | | | |"]
    return "\n".join(L)


def save_batch(b: Batch, out_root: Path, dataset_root: Path, certificates: bool = True) -> Path:
    """Write summary.{csv,json,md}, per-photo certificates (HTML) and the
    recurring-defect heatmap to outputs/batch/<batch_id>/."""
    import cv2

    from .certificate import certificate_data, certificate_html
    from .data_loader import discover_dataset
    from .history import HistoryStore
    from .pipeline import InspectionPipeline
    from .visualization import annotate_real, cad_frequency_heatmap

    d = Path(out_root) / "batch" / b.batch_id
    d.mkdir(parents=True, exist_ok=True)
    rows = b.rows()
    import csv

    with open(d / "summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (d / "summary.json").write_text(json.dumps({"batch_id": b.batch_id, "test_case": b.test_case,
                                                "started_utc": b.started_utc, "aggregate": b.aggregate(),
                                                "photos": rows, "component_frequency": b.component_frequency()},
                                               indent=2), encoding="utf-8")
    (d / "summary.md").write_text(batch_markdown(b), encoding="utf-8")
    freq = b.component_frequency()
    tc = discover_dataset(Path(dataset_root))[b.test_case]
    model = InspectionPipeline().load_cad(tc)
    from .data_loader import load_color

    heat = cad_frequency_heatmap(load_color(tc.cad_path), model.labels,
                                 {c["stencil"]: c["missing_rate"] + 0.5 * c["review_rate"] for c in freq},
                                 {c["stencil"]: c["name"] for c in freq})
    cv2.imwrite(str(d / "recurring_defects_heatmap.png"), heat)
    if certificates:
        cd = d / "certificates"
        cd.mkdir(exist_ok=True)
        store = None
        for it in b.items:
            if it.result is None:
                continue
            rec = ev = None
            if it.inspection_id:
                store = store or HistoryStore()
                rec, ev = store.get(it.inspection_id), store.events(it.inspection_id)
            ann = annotate_real(load_color(Path(it.path)), it.result, it.result.registration.work_scale)
            data = certificate_data(it.result, it.inspection_id or f"{b.batch_id}-{Path(it.name).stem}",
                                    record=rec, events=ev)
            (cd / f"{Path(it.name).stem}_certificate.html").write_text(certificate_html(data, ann), encoding="utf-8")
    return d
