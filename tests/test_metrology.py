"""Metrology: synthetic scenes with a known image <-> plane (mm) mapping."""

import json
from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest

from src.metrology import (MetrologyCalibration, MetrologyError, PlaneMapper, decide, load_calibration,
                           measure_physical)

# Ground truth: plane (mm) -> image (px) with perspective (camera tilted).
PLANE = np.float32([[0, 0], [400, 0], [400, 300], [0, 300]])
IMAGE = np.float32([[1000, 800], [3000, 860], [2900, 2300], [1080, 2200]])
H_MM2IMG = cv2.getPerspectiveTransform(PLANE, IMAGE)


def to_img(mm):
    return cv2.perspectiveTransform(np.array(mm, np.float64).reshape(-1, 1, 2), H_MM2IMG).reshape(-1, 2)


def cal(points_mm=None, method="plane_homography", pick=0.5, ref=0.02, source="unit test"):
    mm = np.array(points_mm if points_mm is not None else
                  [[0, 0], [400, 0], [400, 300], [0, 300], [200, 150], [100, 250]], np.float64)
    return MetrologyCalibration.from_dict({
        "test_case": "T", "images": ["a.png"], "method": method, "source": source,
        "points": [{"image_px": list(map(float, i)), "plane_mm": list(map(float, m))} for i, m in zip(to_img(mm), mm)],
        "pick_sigma_px": pick, "reference_sigma_mm": ref})


def part(exp_mm, det_mm, size_mm=(20, 20), det_size_mm=None):
    """A detection whose CAD frame equals the photo (identity registration)."""
    e, d = to_img([exp_mm])[0], to_img([det_mm])[0]
    J = np.linalg.inv(PlaneMapper(cal()).jacobian(e))  # mm -> px locally
    wh = np.abs(J @ np.array(size_mm, float))
    dwh = np.abs(J @ np.array(det_size_mm or size_mm, float))
    det = NS(H_work=np.eye(3), expected_centroid=tuple(e), detected_centroid_cad=tuple(d),
             expected_size=tuple(wh), detected_size=tuple(dwh))
    geo = NS(position_dev_px=float(np.linalg.norm(d - e)), note="")
    return det, geo


def test_homography_recovers_plane_coordinates():
    m = PlaneMapper(cal())
    assert m.rms_mm < 1e-4  # exact up to float32 rounding of the synthetic ground truth
    np.testing.assert_allclose(m.to_mm(to_img([[123, 45]])), [[123, 45]], atol=1e-4)


def test_position_deviation_in_mm_with_perspective_correction():
    det, geo = part((200, 150), (203, 154))  # 5 mm true deviation
    r = measure_physical(1, det, geo, PlaneMapper(cal()), work_scale=1.0, size_step=0.025,
                         tol_pos_mm=10.0, tol_dim_mm=None)
    assert r.status == "MEASURED"
    assert r.position_dev_mm == pytest.approx(5.0, abs=0.05)
    assert 0 < r.position_U_mm < 2.0
    assert r.position_decision == "CONFORMS" and r.dimension_decision == "NO_TOLERANCE"


def test_size_deviation_in_mm():
    det, geo = part((200, 150), (200, 150), size_mm=(20, 20), det_size_mm=(24, 24))
    r = measure_physical(1, det, geo, PlaneMapper(cal()), 1.0, 0.025, None, 2.0)
    assert r.expected_diag_mm == pytest.approx(np.hypot(20, 20), rel=0.02)
    assert r.dimension_dev_mm == pytest.approx(np.hypot(24, 24) - np.hypot(20, 20), abs=0.2)
    assert r.dimension_decision == "DOES_NOT_CONFORM"


def test_uncertainty_grows_with_picking_error():
    det, geo = part((200, 150), (203, 154))
    lo = measure_physical(1, det, geo, PlaneMapper(cal(pick=0.2)), 1.0, 0.025, None, None)
    hi = measure_physical(1, det, geo, PlaneMapper(cal(pick=5.0)), 1.0, 0.025, None, None)
    assert hi.position_U_mm > lo.position_U_mm


def test_no_extrapolation_outside_reference_area():
    det, geo = part((200, 150), (203, 154))
    small = cal(points_mm=[[150, 100], [250, 100], [250, 200], [150, 200]])
    assert measure_physical(1, det, geo, PlaneMapper(small), 1.0, 0.025, None, None).status == "MEASURED"
    det, geo = part((390, 290), (392, 291))
    r = measure_physical(1, det, geo, PlaneMapper(small), 1.0, 0.025, None, None)
    assert r.status == "OUTSIDE_REFERENCE_AREA" and r.position_dev_mm is None


def test_not_calibrated_reports_no_millimetres():
    det, geo = part((200, 150), (203, 154))
    r = measure_physical(1, det, geo, None, 1.0, 0.025, 10.0, 10.0)
    assert r.status == "NOT_CALIBRATED" and r.position_dev_mm is None


@pytest.mark.parametrize("d,U,T,expected", [(1.0, 0.5, 2.0, "CONFORMS"), (3.0, 0.5, 2.0, "DOES_NOT_CONFORM"),
                                            (1.8, 0.5, 2.0, "INCONCLUSIVE"), (2.3, 0.5, 2.0, "INCONCLUSIVE"),
                                            (1.0, 0.5, None, "NO_TOLERANCE")])
def test_iso14253_decision_rule(d, U, T, expected):
    assert decide(d, U, T) == expected


def test_invalid_calibrations_are_rejected():
    with pytest.raises(MetrologyError):
        cal(points_mm=[[0, 0], [1, 0], [1, 1]])  # 3 points for a homography
    with pytest.raises(MetrologyError):
        cal(source="")  # no stated source
    with pytest.raises(MetrologyError):
        cal(method="guess")


def test_loader_matches_case_and_image(tmp_path):
    c = cal()
    d = {"test_case": "T", "images": ["a.png"], "method": "plane_homography", "source": "unit test",
         "points": [{"image_px": i.tolist(), "plane_mm": m.tolist()} for i, m in zip(c.image_px, c.plane_mm)]}
    (tmp_path / "T.json").write_text(json.dumps(d), encoding="utf-8")
    assert load_calibration("T", "a.png", tmp_path) is not None
    assert load_calibration("T", "b.png", tmp_path) is None  # other camera pose
    assert load_calibration("U", "a.png", tmp_path) is None


def test_supplied_dataset_has_no_metrology_calibration():
    """No reference measurement ships with the dataset: no mm values may appear."""
    assert load_calibration("TestCase1", "BG_00.png") is None
    assert load_calibration("TestCase2", "BG_00.png") is None
