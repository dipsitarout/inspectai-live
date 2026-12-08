import cv2
import numpy as np
import pytest

from src.config import PreprocessConfig, RegistrationConfig
from src.image_preprocessing import prepare
from src.image_registration import (
    RegStatus,
    boundary_mask,
    edge_alignment_score,
    homography_from_points,
    original_to_work,
    register,
    warp_points,
    work_to_original,
)
from tests.conftest import draw_scene

PCFG = PreprocessConfig(work_scale=1.0)


def _boundary_pts(lab):
    b = boundary_mask(lab, lab >= 0)
    ys, xs = np.nonzero(b)
    return np.stack([xs, ys], 1).astype(float)


def test_work_original_roundtrip():
    H = np.array([[1.02, 0.01, 5.0], [-0.01, 0.98, -3.0], [1e-6, 0, 1]])
    assert np.allclose(original_to_work(work_to_original(H, 0.5), 0.5), H)


def test_edge_alignment_prefers_correct_transform():
    cad, lab = draw_scene(palette="cad")
    real, _ = draw_scene(palette="photo", shift=(10, -6))
    rp = prepare(real, PCFG)
    pts = _boundary_pts(lab)
    T = np.array([[1, 0, 10], [0, 1, -6], [0, 0, 1.0]])
    good, _ = edge_alignment_score(T, pts, rp, 3.0)
    bad, _ = edge_alignment_score(np.eye(3), pts, rp, 3.0)
    assert good > 0.5 and good > bad + 0.3


def test_chamfer_registration_recovers_cross_domain_transform():
    """CAD and photo use different colours (render vs photo); registration
    must recover the known shift + rotation from geometry alone."""
    cad, lab = draw_scene(palette="cad")
    real, _ = draw_scene(palette="photo", noise=5)
    h, w = real.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), 3.0, 1.04)
    M[:, 2] += [18, -12]
    real_t = cv2.warpAffine(real, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    res = register(prepare(cad, PCFG), prepare(real_t, PCFG), lab, RegistrationConfig())
    assert res.status is RegStatus.RELIABLE
    probe = np.array([[300.0, 250.0], [500.0, 380.0], [200.0, 150.0]])
    err = np.linalg.norm(warp_points(res.H_work, probe) - warp_points(np.vstack([M, [0, 0, 1]]), probe), axis=1)
    assert err.max() < 4.0, err


def test_registration_reports_failure_on_unrelated_image():
    cad, lab = draw_scene(palette="cad")
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 255, cad.shape, dtype=np.uint8)
    res = register(prepare(cad, PCFG), prepare(noise, PCFG), lab, RegistrationConfig())
    assert res.status is not RegStatus.RELIABLE


def test_manual_homography_and_degenerate_points():
    src = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], float)
    dst = src + [5, 7]
    H = homography_from_points(src, dst)
    assert np.allclose(warp_points(H, src), dst, atol=1e-6)
    with pytest.raises(ValueError):
        homography_from_points(src[:3], dst[:3])
