import numpy as np
import pytest

from src.component_analyzers import Evidence
from src.component_detector import Detection
from src.config import ToleranceConfig
from src.geometric_inspection import GeoStatus, classify, inspect_geometry, position_deviation, relative_deviation
from src.verification_engine import Reason, Status, Verdict

TOL = ToleranceConfig(position_tol_px=10, dimension_tol_pct=5)


def test_equations():
    assert position_deviation((3, 4), (0, 0)) == pytest.approx(5.0)
    assert relative_deviation(110, 100) == pytest.approx(10.0)
    assert relative_deviation(90, 100) == pytest.approx(10.0)
    with pytest.raises(ValueError):
        relative_deviation(1, 0)


def test_classify():
    assert classify(5, 2, TOL) is GeoStatus.WITHIN_TOLERANCE
    assert classify(15, 2, TOL) is GeoStatus.POSITION_WARNING
    assert classify(5, 8, TOL) is GeoStatus.DIMENSION_WARNING
    assert classify(15, 8, TOL) is GeoStatus.POSITION_AND_DIMENSION_WARNING


def _det(dx, dy, s):
    ev = Evidence(offset_work=(dx, dy), scale=s)
    return Detection(stencil=1, evidence=ev, search_px=20, surface=None, H_work=np.eye(3),
                     expected_centroid=(100.0, 200.0), detected_centroid_cad=(100.0 + dx * 2, 200.0 + dy * 2),
                     detected_centroid_real=(0, 0), expected_size=(50.0, 40.0), detected_size=(50.0 * s, 40.0 * s))


def test_inspect_geometry_present():
    v = Verdict(1, Status.PRESENT, Reason.EVIDENCE_STRONG, 0.9, 0.9)
    g = inspect_geometry(_det(3, 4, 1.1), v, TOL, work_scale=0.5, scale_step=0.05, registration_ok=True)
    assert g.position_dev_px == pytest.approx(10.0)
    assert g.diag_dev_pct == pytest.approx(10.0)
    assert g.status is GeoStatus.DIMENSION_WARNING
    assert g.position_resolution_px == pytest.approx(2.0)
    assert "not millimetres" in g.note


def test_not_measured_when_absent_or_unregistered():
    v = Verdict(1, Status.ABSENT, Reason.EVIDENCE_WEAK, 0.1, 0.9)
    assert inspect_geometry(_det(0, 0, 1), v, TOL, 0.5, 0.05, True).status is GeoStatus.NOT_MEASURED
    v = Verdict(1, Status.PRESENT, Reason.EVIDENCE_STRONG, 0.9, 0.9)
    assert inspect_geometry(_det(0, 0, 1), v, TOL, 0.5, 0.05, False).status is GeoStatus.NOT_MEASURED
