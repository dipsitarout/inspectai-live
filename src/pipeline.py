"""End-to-end inspection pipeline.

    CAD stage (cached per test case):  mask decode -> component extraction ->
                                       CAD preprocessing
    Per photograph:                    preprocessing -> registration ->
                                       detection -> verification ->
                                       geometric inspection -> counting
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .component_detector import Detection, detect_components
from .config import InspectAIConfig
from .data_loader import TestCase, load_color, load_raw, validate_pair
from .metrology import PhysicalResult, PlaneMapper, load_calibration, measure_physical, metrology_summary
from .geometric_inspection import GeometricResult, GeoStatus, inspect_geometry
from .image_preprocessing import PreparedImage, prepare, resize_keep_aspect
from .image_registration import RegistrationResult, RegStatus, register
from .mask_processor import CADComponent, ComponentKind, StencilEncoding, Visibility, decode_stencil, extract_components
from .verification_engine import Status, Verdict, verify

logger = logging.getLogger(__name__)


@dataclass
class CADModel:
    """Everything derived from the CAD side of a test case (reusable)."""

    test_case: TestCase
    components: list[CADComponent]
    encoding: StencilEncoding
    orphans: list[int]
    labels: np.ndarray  # full-resolution stencil labels
    label_work: np.ndarray  # labels at work scale
    cad_prepared: PreparedImage
    work_scale: float
    timings: dict[str, float]

    def component(self, stencil: int) -> CADComponent:
        return next(c for c in self.components if c.stencil == stencil)


@dataclass
class ComponentResult:
    component: CADComponent
    verdict: Verdict
    detection: Detection | None
    geometry: GeometricResult
    physical: "PhysicalResult | None" = None

    def row(self) -> dict:
        c, v, d, g = self.component, self.verdict, self.detection, self.geometry
        ev = d.evidence if d else None
        return {
            "component_id": c.stencil,
            "component_name": c.name,
            "family": c.family,
            "kind": c.kind.value,
            "cad_visibility": c.visibility.value,
            "expected_status": "EXPECTED_VISIBLE" if c.inspectable else (
                "NOT_INSPECTABLE_IN_VIEW" if c.visibility is Visibility.FRINGE_ONLY else "CAD_DATA_ISSUE"
            ),
            "detection_status": v.status.value,
            "reason": v.reason.value,
            "evidence_score": None if v.score is None else round(v.score, 4),
            "confidence": None if v.confidence is None else round(v.confidence, 4),
            "expected_x": None if c.centroid is None else round(c.centroid[0], 1),
            "expected_y": None if c.centroid is None else round(c.centroid[1], 1),
            "detected_x": None if g.detected_centroid is None else round(g.detected_centroid[0], 1),
            "detected_y": None if g.detected_centroid is None else round(g.detected_centroid[1], 1),
            "position_dev_px": _r(g.position_dev_px, 2),
            "width_dev_pct": _r(g.width_dev_pct, 2),
            "height_dev_pct": _r(g.height_dev_pct, 2),
            "dimension_dev_pct": _r(g.diag_dev_pct, 2),
            "geometric_status": g.status.value,
            "physical_status": None if self.physical is None else self.physical.status,
            "position_dev_mm": None if self.physical is None else _r(self.physical.position_dev_mm, 3),
            "position_U_mm": None if self.physical is None else _r(self.physical.position_U_mm, 3),
            "dimension_dev_mm": None if self.physical is None else _r(self.physical.dimension_dev_mm, 3),
            "dimension_U_mm": None if self.physical is None else _r(self.physical.dimension_U_mm, 3),
            "position_decision": None if self.physical is None else self.physical.position_decision,
            "dimension_decision": None if self.physical is None else self.physical.dimension_decision,
            "final_result": final_result(v, g),
            "edge_support": None if ev is None else round(ev.edge_support, 4),
            "shape_ncc": None if ev is None else round(ev.shape_ncc, 4),
            "distinctiveness": None if ev is None else round(ev.distinctiveness, 4),
            "texture": None if ev is None else round(ev.texture, 4),
            "geometry_completeness": None if ev is None else round(ev.geometry, 4),
            "family_consistency": None if ev is None or ev.family_consistency is None else round(ev.family_consistency, 4),
            "cad_area_px": c.area_px,
            "cad_regions": c.n_regions,
            "notes": "; ".join(c.notes),
        }


def _r(v, n):
    return None if v is None else round(float(v), n)


def final_result(v: Verdict, g: GeometricResult) -> str:
    if v.status is Status.PRESENT:
        if g.status in (GeoStatus.WITHIN_TOLERANCE, GeoStatus.NOT_MEASURED):
            return "PASS"
        return "PASS_WITH_WARNING"
    if v.status is Status.ABSENT:
        return "FAIL_MISSING"
    if v.reason.name in ("NOT_VISIBLE_IN_VIEW", "CAD_DATA_ISSUE"):
        return "NOT_INSPECTABLE"
    return "REVIEW"


@dataclass
class FamilySummary:
    family: str
    total_in_json: int
    expected_visible: int
    detected: int
    missing: int
    uncertain: int
    not_inspectable: int


@dataclass
class InspectionResult:
    test_case: str
    cad_file: str
    mask_file: str
    json_file: str
    real_file: str
    timestamp: str
    registration: RegistrationResult
    components: list[ComponentResult]
    timings: dict[str, float]
    config: dict
    warnings: list[str] = field(default_factory=list)
    metrology: dict = field(default_factory=dict)

    @property
    def rows(self) -> list[dict]:
        return [c.row() for c in self.components]

    def counts(self) -> dict[str, int]:
        inspectable = [c for c in self.components if c.component.inspectable]
        return {
            "total_in_json": len(self.components),
            "expected_visible": len(inspectable),
            "present": sum(c.verdict.status is Status.PRESENT for c in inspectable),
            "absent": sum(c.verdict.status is Status.ABSENT for c in inspectable),
            "uncertain": sum(c.verdict.status is Status.UNCERTAIN for c in inspectable),
            "not_inspectable": sum(not c.component.inspectable for c in self.components),
            "cad_data_issues": sum(c.component.visibility is Visibility.EMPTY for c in self.components),
            "geometric_warnings": sum(
                c.geometry.status not in (GeoStatus.WITHIN_TOLERANCE, GeoStatus.NOT_MEASURED)
                for c in self.components
            ),
        }

    @property
    def completion_pct(self) -> float:
        c = self.counts()
        return 100.0 * c["present"] / c["expected_visible"] if c["expected_visible"] else 0.0

    @property
    def overall_status(self) -> str:
        c = self.counts()
        if self.registration.status is RegStatus.FAILED:
            return "INCONCLUSIVE - REGISTRATION FAILED"
        if c["absent"] > 0:
            return "FAIL - MISSING COMPONENTS"
        if c["uncertain"] > 0:
            return "REVIEW REQUIRED"
        if c["geometric_warnings"] > 0:
            return "PASS WITH GEOMETRIC WARNINGS"
        return "PASS"

    def family_summary(self) -> list[FamilySummary]:
        fams: dict[str, list[ComponentResult]] = {}
        for c in self.components:
            fams.setdefault(c.component.family, []).append(c)
        out = []
        for f, items in fams.items():
            vis = [i for i in items if i.component.inspectable]
            out.append(FamilySummary(
                family=f,
                total_in_json=len(items),
                expected_visible=len(vis),
                detected=sum(i.verdict.status is Status.PRESENT for i in vis),
                missing=sum(i.verdict.status is Status.ABSENT for i in vis),
                uncertain=sum(i.verdict.status is Status.UNCERTAIN for i in vis),
                not_inspectable=len(items) - len(vis),
            ))
        return out


class InspectionPipeline:
    def __init__(self, config: InspectAIConfig | None = None):
        self.cfg = config or InspectAIConfig()
        self._cad_cache: dict[tuple, CADModel] = {}

    def load_cad(self, tc: TestCase) -> CADModel:
        key = (str(tc.mask_path), str(tc.cad_path), self.cfg.preprocess.work_scale,
               repr(self.cfg.mask))
        if key in self._cad_cache:
            return self._cad_cache[key]
        t = {}
        t0 = time.perf_counter()
        raw = load_raw(tc.mask_path)
        comps, enc, orphans = extract_components(raw, tc.components, self.cfg.mask)
        t["cad_extraction"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        labels = decode_stencil(raw)
        s = self.cfg.preprocess.work_scale
        label_work = resize_keep_aspect(labels.astype(np.uint16), s, nearest=True).astype(np.int32)
        cad_prep = prepare(load_color(tc.cad_path), self.cfg.preprocess)
        t["cad_preprocessing"] = time.perf_counter() - t0
        model = CADModel(tc, comps, enc, orphans, labels, label_work, cad_prep, s, t)
        self._cad_cache[key] = model
        return model

    def run(
        self,
        tc: TestCase,
        real_path: Path | None = None,
        manual_H_original: np.ndarray | None = None,
        real_image: np.ndarray | None = None,
        real_name: str | None = None,
    ) -> InspectionResult:
        """Inspect one photograph (a file of the test case, or an in-memory
        BGR image passed as ``real_image`` with a ``real_name``)."""
        real_path = Path(real_path) if real_path else tc.baseline_real
        t_all = time.perf_counter()
        cad = self.load_cad(tc)
        timings = dict(cad.timings)
        warnings = list(tc.warnings)
        if cad.orphans:
            warnings.append(f"Mask stencil values without JSON entry: {cad.orphans}")

        t0 = time.perf_counter()
        real_img = real_image if real_image is not None else load_color(real_path)
        warnings += validate_pair(load_color(tc.cad_path), real_img, cad.labels)
        real = prepare(real_img, self.cfg.preprocess)
        timings["real_preprocessing"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        surfaces = [
            (c.stencil, c.name, resize_keep_aspect(c.clean_mask.astype(np.uint8), cad.work_scale, True) > 0)
            for c in cad.components
            if c.inspectable and c.kind is ComponentKind.PANEL
        ]
        reg = register(cad.cad_prepared, real, cad.label_work, self.cfg.registration, surfaces,
                       manual_H_original=manual_H_original)
        timings["registration"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        dets = detect_components(cad.components, cad.label_work, real, reg,
                                 self.cfg.detection, self.cfg.preprocess)
        timings["detection"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        step = self.cfg.detection.size_scale_step  # resolution of the size measurement
        cal = load_calibration(tc.name, real_name or real_path.name)
        mapper = PlaneMapper(cal) if cal is not None else None
        results = []
        for c in cad.components:
            d = dets.get(c.stencil)
            v = verify(c, d.evidence if d else None, reg, self.cfg.verification)
            g = inspect_geometry(d, v, self.cfg.tolerance, cad.work_scale, float(step),
                                 reg.status is not RegStatus.FAILED)
            ph = measure_physical(c.stencil, d, g, mapper, cad.work_scale, float(step),
                                  self.cfg.tolerance.position_tol_mm, self.cfg.tolerance.dimension_tol_mm)
            results.append(ComponentResult(c, v, d, g, ph))
        timings["verification_geometry"] = time.perf_counter() - t0
        timings["total"] = time.perf_counter() - t_all

        return InspectionResult(
            test_case=tc.name,
            cad_file=tc.cad_path.name,
            mask_file=tc.mask_path.name,
            json_file=tc.json_path.name,
            real_file=real_name or real_path.name,
            timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            registration=reg,
            components=results,
            timings={k: round(v, 3) for k, v in timings.items()},
            config=self.cfg.to_dict(),
            warnings=warnings,
            metrology=metrology_summary(cal, mapper),
        )
