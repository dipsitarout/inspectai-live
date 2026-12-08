"""2-D positional and dimensional inspection (Module G).

All quantities are measured **after registration, in the CAD image frame, in
original-resolution pixels**. They are NOT millimetres: no camera calibration,
reference scale or CAD physical dimensions are supplied with the dataset.

    Position deviation   E_p = sqrt((x_real - x_CAD)^2 + (y_real - y_CAD)^2)
    Dimensional deviation E_d = |D_real - D_CAD| / D_CAD * 100   [%]

``D`` is the bounding-box width / height / diagonal. The detected size comes
from a dedicated size measurement (``component_analyzers.measure_scale``,
scales 0.70-1.40), so its resolution equals that step (default 2.5 %) and
deviations beyond +/-40 % are not measurable. Position resolution is one work-scale pixel
(1 / work_scale original px, i.e. 2 px at the default 0.5).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from .component_detector import Detection
from .config import ToleranceConfig
from .verification_engine import Reason, Status, Verdict


class GeoStatus(str, Enum):
    WITHIN_TOLERANCE = "WITHIN_TOLERANCE"
    POSITION_WARNING = "POSITION_WARNING"
    DIMENSION_WARNING = "DIMENSION_WARNING"
    POSITION_AND_DIMENSION_WARNING = "POSITION_AND_DIMENSION_WARNING"
    NOT_MEASURED = "NOT_MEASURED"


@dataclass
class GeometricResult:
    stencil: int
    status: GeoStatus
    expected_centroid: tuple[float, float] | None = None
    detected_centroid: tuple[float, float] | None = None
    dx: float | None = None
    dy: float | None = None
    position_dev_px: float | None = None
    expected_w: float | None = None
    expected_h: float | None = None
    detected_w: float | None = None
    detected_h: float | None = None
    width_dev_pct: float | None = None
    height_dev_pct: float | None = None
    diag_dev_pct: float | None = None
    position_resolution_px: float | None = None
    dimension_resolution_pct: float | None = None
    note: str = ""


def position_deviation(p_real: tuple[float, float], p_cad: tuple[float, float]) -> float:
    return math.hypot(p_real[0] - p_cad[0], p_real[1] - p_cad[1])


def relative_deviation(d_real: float, d_cad: float) -> float:
    if d_cad <= 0:
        raise ValueError("CAD dimension must be positive")
    return abs(d_real - d_cad) / d_cad * 100.0


def classify(pos_dev: float, dim_dev: float, tol: ToleranceConfig) -> GeoStatus:
    pw = pos_dev > tol.position_tol_px
    dw = dim_dev > tol.dimension_tol_pct
    if pw and dw:
        return GeoStatus.POSITION_AND_DIMENSION_WARNING
    if pw:
        return GeoStatus.POSITION_WARNING
    if dw:
        return GeoStatus.DIMENSION_WARNING
    return GeoStatus.WITHIN_TOLERANCE


def inspect_geometry(
    det: Detection | None,
    verdict: Verdict,
    tol: ToleranceConfig,
    work_scale: float,
    scale_step: float,
    registration_ok: bool,
) -> GeometricResult:
    wrong_size = verdict.reason is Reason.WRONG_SIZE_CANDIDATE
    if det is None or (verdict.status is not Status.PRESENT and not wrong_size):
        return GeometricResult(verdict.stencil, GeoStatus.NOT_MEASURED,
                               note="measured only for components verified PRESENT (or wrong-size candidates)")
    if not registration_ok:
        return GeometricResult(verdict.stencil, GeoStatus.NOT_MEASURED,
                               note="registration not reliable; deviations would be meaningless")
    ex, ey = det.expected_centroid
    rx, ry = det.detected_centroid_cad
    ew, eh = det.expected_size
    rw, rh = det.detected_size
    pos = position_deviation((rx, ry), (ex, ey))
    wd, hd = relative_deviation(rw, ew), relative_deviation(rh, eh)
    dd = relative_deviation(math.hypot(rw, rh), math.hypot(ew, eh))
    return GeometricResult(
        stencil=verdict.stencil,
        status=classify(pos, dd, tol),
        expected_centroid=(ex, ey),
        detected_centroid=(rx, ry),
        dx=rx - ex,
        dy=ry - ey,
        position_dev_px=pos,
        expected_w=ew,
        expected_h=eh,
        detected_w=rw,
        detected_h=rh,
        width_dev_pct=wd,
        height_dev_pct=hd,
        diag_dev_pct=dd,
        position_resolution_px=1.0 / work_scale,
        dimension_resolution_pct=scale_step * 100.0,
        note=("wrong-size candidate (presence unconfirmed); " if wrong_size else "")
        + "registered image pixels (uncalibrated) - not millimetres",
    )
