"""Extended evaluation suite: synthetic-defect and stress tracks.

Four evaluation tracks exist in InspectAI. They are produced and reported
separately and are **never pooled**:

1. ``calibration``      - TestCase1 ``BG_00.png`` plus synthetic removals and
                          openings made from it. Thresholds are fitted here
                          (``calibration.py``); reported for transparency only.
2. ``real_held_out``    - the supplied photographs other than the calibration
                          photo, scored against ``evaluation/ground_truth.json``
                          (``evaluation.run_evaluation``).
3. ``synthetic_defects``- known defects synthesised on the real held-out photos
                          (never on the calibration photo): single and multiple
                          missing stacks, empty openings, wrong-size parts,
                          defaced heads, slightly shifted parts.
4. ``stress``           - defect-free variants of the real held-out photos:
                          lighting, colour cast, blur, noise / compression,
                          camera viewpoint, camera roll / zoom, shifted
                          assembly, different background, partial occlusion.

Labels in tracks 3 and 4 are known by construction. Parts that are already
missing in a base photograph are scored once, in track 2, and are excluded
here. Synthetic edits are approximations: they are *not* equivalent to new,
independently photographed assemblies, and results must not be read as such.

Independence note: the TestCase1 held-out photographs are edited copies of
the calibration exposure (same camera position, lighting and pixels outside
the edits). Only TestCase2 is an independent photograph of another assembly,
so every table is also broken down per test case.
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

# Ground-truth classes of the synthetic tracks.
PRESENT, ABSENT, WRONG_SIZE, DEFACED, OCCLUDED, SHIFTED = (
    "PRESENT", "ABSENT", "WRONG_SIZE", "DEFACED", "OCCLUDED", "SHIFTED")

STRESS_CONDITIONS = (
    "lighting_dark", "lighting_bright", "lighting_uneven", "colour_cast",
    "blur_gaussian", "blur_motion", "noise_jpeg",
    "viewpoint_left", "viewpoint_down", "camera_roll_zoom", "assembly_shift",
    "background_swap", "occlusion_partial",
)
# Defect type -> max number of instances per base photograph.
DEFECT_PLAN = (
    ("missing_single", 3), ("missing_multiple", 2), ("opening_clearance", 2), ("opening_boss", 2),
    ("opening_large", 2),
    ("wrong_size_small", 2), ("wrong_size_large", 2), ("defaced", 3), ("shifted_part", 2),
)


@dataclass
class Job:
    track: str
    case: str
    base: str
    condition: str
    params: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        tail = "_".join(f"{k}{'-'.join(map(str, v)) if isinstance(v, (list, tuple)) else v}"
                        for k, v in sorted(self.params.items()) if k != "seed")
        return f"{Path(self.base).stem}__{self.condition}{('_' + tail) if tail else ''}"


# ---------------------------------------------------------------- transforms

def _gradient(shape, lo, hi, axis=1):
    n = shape[axis]
    g = np.linspace(lo, hi, n, dtype=np.float32)
    return g[None, :, None] if axis == 1 else g[:, None, None]


def stress_image(img: np.ndarray, cond: str, res, seed: int = 0) -> tuple[np.ndarray, dict[int, str]]:
    """Return the transformed image and label overrides {stencil: class}."""
    h, w = img.shape[:2]
    f = img.astype(np.float32)
    over: dict[int, str] = {}
    if cond == "lighting_dark":
        out = 255.0 * (f / 255.0) ** 1.5 * 0.7
    elif cond == "lighting_bright":
        out = f * 1.35 + 20
    elif cond == "lighting_uneven":
        out = f * _gradient(f.shape, 0.45, 1.25, 1) * _gradient(f.shape, 1.15, 0.8, 0)
    elif cond == "colour_cast":
        out = f * np.array([0.78, 1.0, 1.22], np.float32)
    elif cond == "blur_gaussian":
        out = cv2.GaussianBlur(f, (0, 0), 4.0)
    elif cond == "blur_motion":
        k = np.zeros((25, 25), np.float32)
        k[12, :] = 1.0 / 25
        k = cv2.warpAffine(k, cv2.getRotationMatrix2D((12, 12), 20, 1.0), (25, 25))
        out = cv2.filter2D(f, -1, k / k.sum())
    elif cond == "noise_jpeg":
        rng = np.random.default_rng(seed)
        noisy = np.clip(f + rng.normal(0, 10, f.shape), 0, 255).astype(np.uint8)
        ok, buf = cv2.imencode(".jpg", noisy, [cv2.IMWRITE_JPEG_QUALITY, 30])
        out = cv2.imdecode(buf, cv2.IMREAD_COLOR).astype(np.float32)
    elif cond in ("viewpoint_left", "viewpoint_down"):
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        d = 0.06
        if cond == "viewpoint_left":  # camera moved left: right edge recedes
            dst = np.float32([[0, 0], [w * (1 - d), h * d], [w * (1 - d), h * (1 - d)], [0, h]])
        else:  # camera moved down: top edge recedes
            dst = np.float32([[w * d, h * d], [w * (1 - d), h * d], [w, h], [0, h]])
        out = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (w, h),
                                  borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    elif cond == "camera_roll_zoom":
        M = cv2.getRotationMatrix2D((w / 2, h / 2), 6.0, 0.92)
        out = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    elif cond == "assembly_shift":
        M = np.float32([[1, 0, 0.03 * w], [0, 1, -0.025 * h]])
        out = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    elif cond == "background_swap":
        out = _background_swap(img, res, seed).astype(np.float32)
    elif cond == "occlusion_partial":
        out, over = _occlude(img, res, seed)
        out = out.astype(np.float32)
    else:
        raise ValueError(f"unknown stress condition {cond!r}")
    return np.clip(out, 0, 255).astype(np.uint8), over


def _assembly_mask(res, shape) -> np.ndarray:
    from .visualization import placed_mask

    scale = res.registration.work_scale
    m = np.zeros(shape, np.uint8)
    for cr in res.components:
        if cr.component.inspectable and cr.detection is not None:
            m |= placed_mask(cr, scale, shape)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((41, 41), np.uint8))
    return cv2.dilate(m, np.ones((31, 31), np.uint8))


def _background_swap(img, res, seed):
    """Everything outside the (dilated) assembly is replaced by a different,
    textured background (random blobs on a new base colour)."""
    h, w = img.shape[:2]
    rng = np.random.default_rng(seed)
    bg = np.full((h, w, 3), (95, 120, 140), np.uint8)
    for _ in range(900):
        c = tuple(int(v) for v in rng.integers(40, 230, 3))
        cv2.circle(bg, (int(rng.integers(0, w)), int(rng.integers(0, h))), int(rng.integers(8, 60)), c, -1)
    bg = cv2.GaussianBlur(bg, (0, 0), 2.0)
    a = cv2.GaussianBlur(_assembly_mask(res, (h, w)).astype(np.float32), (0, 0), 3.0)[..., None]
    return img.astype(np.float32) * a + bg.astype(np.float32) * (1 - a)


def _occlude(img, res, seed):
    """A flat occluder (e.g. a tool or cable) covers about half of one or two
    fastener stacks. Parts with >= 25 % of their area covered are OCCLUDED."""
    from .evaluation import removable_stacks
    from .visualization import placed_mask

    shape = img.shape[:2]
    scale = res.registration.work_scale
    stacks, _ = removable_stacks(res)
    stacks = sorted(stacks, key=lambda g: min(g))
    rng = np.random.default_rng(seed)
    occ = np.zeros(shape, np.uint8)
    n = len(stacks)
    chosen = [stacks[seed % n], stacks[(seed + n // 2) % n]] if n >= 2 else stacks
    for g in chosen:
        m = np.zeros(shape, np.uint8)
        for cr in res.components:
            if cr.component.stencil in g:
                m |= placed_mask(cr, scale, shape)
        x, y, bw, bh = cv2.boundingRect(m)
        side = int(rng.integers(0, 4))
        if side == 0:
            occ[y:y + bh, x:x + bw // 2] = 1
        elif side == 1:
            occ[y:y + bh, x + bw // 2:x + bw] = 1
        elif side == 2:
            occ[y:y + bh // 2, x:x + bw] = 1
        else:
            occ[y + bh // 2:y + bh, x:x + bw] = 1
    occ = cv2.dilate(occ, np.ones((9, 9), np.uint8))
    out = img.copy()
    colour = np.array([70, 72, 78], np.uint8)
    out[occ > 0] = colour
    over = {}
    for cr in res.components:
        c = cr.component
        if not c.inspectable or cr.detection is None:
            continue
        m = placed_mask(cr, scale, shape) > 0
        if m.any() and (occ[m] > 0).mean() >= 0.25:
            over[c.stencil] = OCCLUDED
    return out, over


def scribble(img: np.ndarray, res, target: int, seed: int = 0) -> np.ndarray:
    """Deface a part: dense marker strokes (random dark colour, width ~12 %
    of the part size) over its face, as with paint marker or graffiti."""
    from .visualization import placed_mask

    m = placed_mask(next(c for c in res.components if c.component.stencil == target),
                    res.registration.work_scale, img.shape[:2])
    x, y, w, h = cv2.boundingRect(m)
    rng = np.random.default_rng(seed)
    colour = tuple(int(v) for v in rng.integers(20, 90, 3))
    width = max(3, int(0.12 * min(w, h)))
    out = img.copy()
    pts = rng.uniform([x, y], [x + w, y + h], (18, 2)).astype(np.int32)
    cv2.polylines(out, [pts], False, colour, width, cv2.LINE_AA)
    return out


# ------------------------------------------------------------------- planning

def plan_jobs(base_info: dict[tuple[str, str], dict]) -> list[Job]:
    jobs: list[Job] = []
    for (case, img), info in sorted(base_info.items()):
        stacks = [sorted(g) for g in info["stacks"]]
        heads = info["face_on_heads"]  # (stack, target)
        for i, cond in enumerate(STRESS_CONDITIONS):
            jobs.append(Job("stress", case, img, cond, {"seed": i}))
        for dtype, k in DEFECT_PLAN:
            if dtype == "missing_multiple":
                cand = [stacks[i] + stacks[i + 1] for i in range(0, len(stacks) - 1, 2)]
                if len(stacks) >= 3:
                    cand.append(stacks[0] + stacks[1] + stacks[2])
                cand = cand[:k] if len(stacks) >= 2 else []
            elif dtype.startswith("opening") or dtype == "defaced":
                cand = heads[:k]
            else:
                cand = stacks[:k] if dtype != "wrong_size_large" else stacks[::-1][:k]
            for j, g in enumerate(cand):
                if dtype.startswith("opening") or dtype == "defaced":
                    st, tgt = g
                    p = {"stack": st, "target": tgt, "seed": j}
                else:
                    p = {"stack": g, "seed": j}
                jobs.append(Job("synthetic_defects", case, img, dtype, p))
    return jobs


# ------------------------------------------------------------------ execution

_CACHE: dict = {}


def _worker_init(dataset_root: str, cache_dir: str, work_scale):
    logging.basicConfig(level=logging.WARNING)
    _CACHE["dataset_root"] = Path(dataset_root)
    _CACHE["cache_dir"] = Path(cache_dir)
    _CACHE["work_scale"] = work_scale


def _pipe():
    if "pipe" not in _CACHE:
        from .config import InspectAIConfig
        from .pipeline import InspectionPipeline

        cfg = InspectAIConfig()
        if _CACHE.get("work_scale"):
            cfg.preprocess.work_scale = _CACHE["work_scale"]
        _CACHE["pipe"] = InspectionPipeline(cfg)
        from .data_loader import discover_dataset

        _CACHE["cases"] = discover_dataset(_CACHE["dataset_root"])
    return _CACHE["pipe"], _CACHE["cases"]


def _base(case: str, img: str):
    key = ("base", case, img)
    if key not in _CACHE:
        from .data_loader import load_color

        with open(_CACHE["cache_dir"] / f"{case}__{img}.pkl", "rb") as fh:
            res = pickle.load(fh)
        tc = _pipe()[1][case]
        _CACHE[key] = (res, load_color(next(p for p in tc.real_paths if p.name == img)))
    return _CACHE[key]


def _labels(res, base_absent: set[int], job: Job, over: dict[int, str]) -> dict[int, str]:
    lab = {}
    stack = set(job.params.get("stack", ()))
    for cr in res.components:
        s = cr.component.stencil
        if not cr.component.inspectable or s in base_absent:
            continue
        cls = PRESENT
        if (job.condition in ("missing_single", "missing_multiple") or job.condition.startswith("opening"))                 and s in stack:
            cls = ABSENT
        elif job.condition.startswith("wrong_size") and s in stack:
            cls = WRONG_SIZE
        elif job.condition == "defaced" and s == job.params.get("target"):
            cls = DEFACED
        elif job.condition == "shifted_part" and s in stack:
            cls = SHIFTED
        lab[s] = over.get(s, cls)
    return lab


def run_job(job: Job, base_absent: list[int]) -> dict:
    from .evaluation import perturb_component, remove_component, synthesize_opening

    pipe, cases = _pipe()
    base_res, base_img = _base(job.case, job.base)
    t0 = time.perf_counter()
    over: dict[int, str] = {}
    p = job.params
    if job.track == "stress":
        img, over = stress_image(base_img, job.condition, base_res, p.get("seed", 0))
    elif job.condition in ("missing_single", "missing_multiple"):
        img = remove_component(base_img, base_res, set(p["stack"]), seed=p["seed"])
    elif job.condition.startswith("opening"):
        from .evaluation import LARGE_OPENING, OPENING_VARIANTS

        v = {"opening_clearance": OPENING_VARIANTS[1], "opening_boss": OPENING_VARIANTS[2],
             "opening_large": LARGE_OPENING}[job.condition]
        img = synthesize_opening(base_img, base_res, set(p["stack"]), p["target"], v[1], seed=p["seed"],
                                 boss_frac=v[2])
    elif job.condition == "wrong_size_small":
        img = perturb_component(base_img, base_res, set(p["stack"]), scale=0.80, seed=p["seed"])
    elif job.condition == "wrong_size_large":
        img = perturb_component(base_img, base_res, set(p["stack"]), scale=1.25, seed=p["seed"])
    elif job.condition == "defaced":
        img = scribble(base_img, base_res, p["target"], seed=p["seed"])
    elif job.condition == "shifted_part":
        img = perturb_component(base_img, base_res, set(p["stack"]), dx=18.0, dy=-12.0, seed=p["seed"])
    else:
        raise ValueError(job.condition)
    res = pipe.run(cases[job.case], next(x for x in cases[job.case].real_paths if x.name == job.base),
                   real_image=img, real_name=job.name)
    labels = _labels(res, set(base_absent), job, over)
    rows = []
    for cr in res.components:
        s = cr.component.stencil
        if s not in labels:
            continue
        v = cr.verdict
        rows.append({"track": job.track, "test_case": job.case, "base": job.base, "condition": job.condition,
                     "image": job.name, "stencil": s, "name": cr.component.name, "kind": cr.component.kind.value,
                     "gt": labels[s], "pred": v.status.value, "reason": v.reason.name,
                     "score": None if v.score is None else round(v.score, 4),
                     "confidence": None if v.confidence is None else round(v.confidence, 4),
                     "measured_scale": None if cr.detection is None else round(cr.detection.evidence.measured_scale, 3)})
    from .quality_index import assembly_quality

    q = assembly_quality(res)
    defective = any(v in (ABSENT, WRONG_SIZE, DEFACED) for v in labels.values())
    return {"job": asdict(job), "name": job.name, "rows": rows, "registration": res.registration.status.value,
            "overall_status": res.overall_status, "aqi": q.aqi, "aqi_grade": q.grade, "defective": defective,
            "time_s": round(time.perf_counter() - t0, 1)}


# -------------------------------------------------------------------- metrics

def class_metrics(rows: list[dict]) -> dict:
    """Outcome counts per ground-truth class. Defect classes (ABSENT,
    WRONG_SIZE, DEFACED) should never be PRESENT; PRESENT / SHIFTED /
    OCCLUDED parts should never be ABSENT."""
    out = {}
    for cls in (PRESENT, SHIFTED, OCCLUDED, ABSENT, WRONG_SIZE, DEFACED):
        sel = [r for r in rows if r["gt"] == cls]
        if not sel:
            continue
        n = len(sel)
        c = {k: sum(r["pred"] == k for r in sel) for k in ("PRESENT", "ABSENT", "UNCERTAIN")}
        m = {"n": n, "pred_present": c["PRESENT"], "pred_absent": c["ABSENT"], "pred_review": c["UNCERTAIN"]}
        if cls in (PRESENT, SHIFTED, OCCLUDED):
            m["false_absent"] = c["ABSENT"]
            m["present_rate"] = round(c["PRESENT"] / n, 4)
        else:
            m["passed_as_present"] = c["PRESENT"]
            m["caught_rate"] = round((n - c["PRESENT"]) / n, 4)  # ABSENT or REVIEW
            if cls == ABSENT:
                m["absent_rate"] = round(c["ABSENT"] / n, 4)
        out[cls] = m
    return out


def summarise(results: list[dict]) -> dict:
    rows = [r for x in results for r in x["rows"]]
    tracks = {}
    for tr in ("synthetic_defects", "stress"):
        tr_rows = [r for r in rows if r["track"] == tr]
        tr_res = [x for x in results if x["job"]["track"] == tr]
        if not tr_rows:
            continue
        tracks[tr] = {
            "n_images": len(tr_res),
            "n_parts": len(tr_rows),
            "overall": class_metrics(tr_rows),
            "by_test_case": {c: class_metrics([r for r in tr_rows if r["test_case"] == c])
                             for c in sorted({r["test_case"] for r in tr_rows})},
            "by_condition": {c: class_metrics([r for r in tr_rows if r["condition"] == c])
                             for c in sorted({r["condition"] for r in tr_rows})},
            "registration": {s: sum(x["registration"] == s for x in tr_res)
                             for s in sorted({x["registration"] for x in tr_res})},
            "aqi_grades": {g: sum(x["aqi_grade"] == g for x in tr_res) for g in sorted({x["aqi_grade"] for x in tr_res})},
            # Image-level: a defective image must never be graded ACCEPT.
            "defective_images_accepted": sum(x["defective"] and x["aqi_grade"].startswith("ACCEPT") for x in tr_res),
            "defective_images": sum(x["defective"] for x in tr_res),
        }
    return tracks


# ------------------------------------------------------------------- driver

def run_suite(dataset_root: Path, out_root: Path, workers: int | None = None,
              work_scale: float | None = None, only: set[str] | None = None,
              bases: set[tuple[str, str]] | None = None) -> dict:
    """``only`` / ``bases`` restrict the conditions / base photos (smoke runs);
    a restricted run is labelled as such in the report."""
    from .config import InspectAIConfig
    from .data_loader import discover_dataset
    from .evaluation import CALIBRATION_IMAGES, load_ground_truth, opening_targets, removable_stacks
    from .pipeline import InspectionPipeline

    gt = load_ground_truth()
    cases = discover_dataset(dataset_root)
    cfg = InspectAIConfig()
    if work_scale:
        cfg.preprocess.work_scale = work_scale
    pipe = InspectionPipeline(cfg)
    cache = Path(out_root) / "cache" / "suite_bases"
    cache.mkdir(parents=True, exist_ok=True)
    base_info, base_absent = {}, {}
    for case, images in gt.items():
        if case.startswith("_") or case not in cases:
            continue
        for img, lab in images.items():
            if (case, img) in CALIBRATION_IMAGES:
                continue  # never build test data from the calibration photograph
            if bases is not None and (case, img) not in bases:
                continue
            tc = cases[case]
            rp = next(p for p in tc.real_paths if p.name == img)
            res = pipe.run(tc, rp)
            with open(cache / f"{case}__{img}.pkl", "wb") as fh:
                pickle.dump(res, fh, protocol=pickle.HIGHEST_PROTOCOL)
            absent = set(lab["absent"])
            stacks, _ = removable_stacks(res)
            stacks = [g for g in sorted(stacks, key=min) if not g & absent]
            base_info[(case, img)] = {
                "stacks": stacks,
                "face_on_heads": [(sorted(g), t) for g in stacks for t in opening_targets(res, g)],
            }
            base_absent[(case, img)] = sorted(absent)
            log.info("suite base %s/%s: %d stacks", case, img, len(stacks))
            del res
    jobs = plan_jobs(base_info)
    if only is not None:
        jobs = [j for j in jobs if j.condition in only]
    log.info("suite: %d jobs", len(jobs))
    workers = workers or max(1, min(4, (os.cpu_count() or 2) // 3))
    results, failures = [], []
    t0 = time.perf_counter()
    with ProcessPoolExecutor(workers, initializer=_worker_init,
                             initargs=(str(dataset_root), str(cache), work_scale)) as ex:
        futs = {ex.submit(run_job, j, base_absent[(j.case, j.base)]): j for j in jobs}
        for f in as_completed(futs):
            j = futs[f]
            try:
                results.append(f.result())
            except Exception as e:  # recorded and reported, never hidden
                log.exception("suite job %s failed", j.name)
                failures.append({"job": asdict(j), "name": j.name, "error": f"{type(e).__name__}: {e}"})
    results.sort(key=lambda x: x["name"])
    report = {
        "tracks": summarise(results),
        "failures": failures,
        "plan": {"stress_conditions": list(STRESS_CONDITIONS), "defects": dict(DEFECT_PLAN),
                 "bases": [f"{c}/{i}" for c, i in sorted(base_info)]},
        "images": [{k: x[k] for k in ("name", "registration", "overall_status", "aqi", "aqi_grade", "defective",
                                       "time_s")} | {
            "track": x["job"]["track"], "condition": x["job"]["condition"], "test_case": x["job"]["case"]}
            for x in results],
        "wall_time_s": round(time.perf_counter() - t0, 1),
        "restricted": None if only is None and bases is None else {
            "conditions": sorted(only) if only else None,
            "bases": sorted(f"{c}/{i}" for c, i in bases) if bases else None},
        "notes": [
            "Tracks are reported separately and never pooled with each other or with the calibration or "
            "real held-out tracks (evaluation.json).",
            "Bases are the real held-out photographs only; the calibration photograph is never used.",
            "Labels are known by construction. Synthetic edits approximate real defects and conditions; they are "
            "not equivalent to independently photographed defective assemblies.",
            "TestCase1 held-out photos are edited copies of the calibration exposure; TestCase2 is the only "
            "independent assembly. See by_test_case.",
            "Defect classes (ABSENT, WRONG_SIZE, DEFACED) should never be PRESENT (passed_as_present); "
            "PRESENT / SHIFTED / OCCLUDED parts should never be ABSENT (false_absent). REVIEW is a safe outcome "
            "for defects and an unnecessary manual check for good parts.",
            "opening_large (a flat round opening at 0.90 x the head) is a known undetectable class: no calibrated cue "
            "separates it from a present head on these photos. It is evaluated to show that limit, not hidden.",
            "Not covered: real camera re-positioning (viewpoints are planar warps of one photo), real lighting "
            "changes (pixel-level transforms), physically damaged parts (only surface defacement).",
        ],
    }
    import shutil

    shutil.rmtree(cache, ignore_errors=True)  # pickled base results are only an intermediate
    rows = [r for x in results for r in x["rows"]]
    d = Path(out_root) / "reports"
    d.mkdir(parents=True, exist_ok=True)
    (d / "evaluation_suite.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (d / "evaluation_suite.md").write_text(suite_markdown(report), encoding="utf-8")
    from .evaluation import _write_csv

    _write_csv(d / "evaluation_suite_components.csv", rows)
    return report


def _class_table(title: str, m: dict) -> list[str]:
    L = [f"#### {title}", "", "| GT class | n | → PRESENT | → REVIEW | → ABSENT | key rate |", "|---|---|---|---|---|---|"]
    for cls, v in m.items():
        key = (f"false ABSENT {v['false_absent']}" if "false_absent" in v
               else f"caught {v['caught_rate']:.0%}, passed {v['passed_as_present']}")
        L.append(f"| {cls} | {v['n']} | {v['pred_present']} | {v['pred_review']} | {v['pred_absent']} | {key} |")
    return L + [""]


def suite_markdown(rep: dict) -> str:
    L = ["# InspectAI Evaluation Suite (synthetic-defect and stress tracks)", "",
         "Real held-out and calibration results are in `evaluation.md`. Tracks are never pooled.", ""]
    for tr, t in rep["tracks"].items():
        L += [f"## Track: {tr}", "", f"{t['n_images']} images, {t['n_parts']} scored parts. "
              f"Registration: {t['registration']}. AQI grades: {t['aqi_grades']}. Defective images graded "
              f"ACCEPT: {t['defective_images_accepted']} of {t['defective_images']}.", ""]
        L += _class_table("All", t["overall"])
        for c, m in t["by_test_case"].items():
            L += _class_table(f"Test case {c}", m)
        for c, m in t["by_condition"].items():
            L += _class_table(f"Condition {c}", m)
    L += ["## Failed jobs", ""] + ([f"- {f['name']}: {f['error']}" for f in rep["failures"]] or ["- none"])
    L += ["", "## Notes", ""] + [f"- {n}" for n in rep["notes"]]
    return "\n".join(L)
