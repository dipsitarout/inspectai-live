import numpy as np
import pytest

from src.component_analyzers import chroma_consistency, robust_gaussian, search_angles
from src.component_detector import detect_components
from src.config import DetectionConfig, MaskConfig, PreprocessConfig, RegistrationConfig, VerificationConfig
from src.data_loader import ComponentSpec
from src.image_preprocessing import prepare
from src.image_registration import register
from src.mask_processor import ComponentKind, extract_components
from src.verification_engine import Status, verify
from tests.conftest import HEX, PLATE, WASHER, draw_scene

PCFG = PreprocessConfig(work_scale=1.0)
SPECS = [ComponentSpec(PLATE, "plate", 0), ComponentSpec(WASHER, "washer_1", 0),
         ComponentSpec(HEX, "hex bolt_1", 0), ComponentSpec(4, "washer_2", 0)]


def _run(real, lab, cad):
    mask = np.zeros(lab.shape + (3,), np.uint8)
    mask[..., 2] = lab.astype(np.uint8)
    comps, _, _ = extract_components(mask, SPECS, MaskConfig(min_visible_frac=1e-3))
    cp, rp = prepare(cad, PCFG), prepare(real, PCFG)
    reg = register(cp, rp, lab, RegistrationConfig())
    dets = detect_components(comps, lab, rp, reg, DetectionConfig(), PCFG)
    verdicts = {c.stencil: verify(c, dets[c.stencil].evidence, reg, VerificationConfig()) for c in comps}
    return comps, dets, verdicts, reg


@pytest.fixture(scope="module")
def cad_scene():
    return draw_scene(palette="cad")


def test_all_present_detected(cad_scene):
    cad, lab = cad_scene
    real, _ = draw_scene(palette="photo", noise=5, hex_angle=17)
    _, dets, verdicts, _ = _run(real, lab, cad)
    for st in (WASHER, HEX, 4):
        assert verdicts[st].status is Status.PRESENT, (st, dets[st].evidence.as_dict())


def test_missing_component_detected(cad_scene):
    cad, lab = cad_scene
    real, _ = draw_scene(palette="photo", noise=5, missing=(4,))
    _, dets, verdicts, _ = _run(real, lab, cad)
    assert verdicts[4].status is Status.ABSENT, dets[4].evidence.as_dict()
    assert verdicts[WASHER].status is Status.PRESENT


def test_displaced_component_offset_measured(cad_scene):
    """Move only washer_2 by (+14, -9) px in the photo: it must be found at
    the new location (positional deviation), not reported missing."""
    cad, lab = cad_scene
    real, _ = draw_scene(palette="photo", noise=4, missing=(4,))
    import cv2

    cv2.circle(real, (500 + 14, 380 - 9), 45, (205, 205, 210), -1)
    _, dets, verdicts, _ = _run(real, lab, cad)
    assert verdicts[4].status is Status.PRESENT
    dx, dy = dets[4].evidence.offset_work
    assert abs(dx - 14) <= 3 and abs(dy + 9) <= 3


def test_hex_spin_search_only_for_face_on_hex():
    assert len(search_angles(ComponentKind.HEX_FASTENER, 1.0)) > 1
    assert search_angles(ComponentKind.HEX_FASTENER, 0.3) == (0.0,)
    assert search_angles(ComponentKind.WASHER, 1.0) == (0.0,)


def test_robust_gaussian_ignores_outliers():
    rng = np.random.default_rng(0)
    inl = rng.normal([100, 120, 130], 2.0, (900, 3))
    out = rng.normal([30, 160, 170], 2.0, (150, 3))
    mu, _ = robust_gaussian(np.vstack([inl, out]))
    assert np.allclose(mu, [100, 120, 130], atol=1.0)
    assert chroma_consistency(inl[:100], inl) > 0.95
    assert chroma_consistency(out[:100], np.vstack([inl, out])) < 0.1


# --- Problem Statement 2: size measurement and edge cases -------------------

def _resized(cad_scene, factor):
    import cv2

    cad, lab = cad_scene
    real, _ = draw_scene(palette="photo", noise=4, missing=(4,))
    cv2.circle(real, (500, 380), int(round(45 * factor)), (205, 205, 210), -1)
    return _run(real, lab, cad)


@pytest.mark.parametrize("factor", [0.8, 1.2, 1.3])
def test_wrong_size_part_measured_and_flagged_not_absent(cad_scene, factor):
    """A part of the wrong size is not 'missing': its size is measured
    (within 2 measurement steps) and it is sent to review."""
    from src.verification_engine import Reason

    _, dets, verdicts, _ = _resized(cad_scene, factor)
    v, ev = verdicts[4], dets[4].evidence
    assert v.status is Status.UNCERTAIN and v.reason is Reason.WRONG_SIZE_CANDIDATE, (v, ev.as_dict())
    assert abs(ev.measured_scale - factor) <= 2 * DetectionConfig().size_scale_step + 0.01


def test_correct_size_measured_close_to_one(cad_scene):
    _, dets, verdicts, _ = _resized(cad_scene, 1.0)
    assert verdicts[4].status is Status.PRESENT
    assert abs(dets[4].evidence.measured_scale - 1.0) <= DetectionConfig().size_scale_step + 1e-6


def test_extra_object_does_not_change_verdicts(cad_scene):
    """An object that is not in the CAD (extra washer on the plate) is not
    reported (out of scope: inspection is CAD-driven) and must not disturb
    the verdicts of expected parts."""
    import cv2

    cad, lab = cad_scene
    real, _ = draw_scene(palette="photo", noise=4)
    cv2.circle(real, (220, 420), 40, (205, 205, 210), -1)
    _, _, verdicts, _ = _run(real, lab, cad)
    assert all(verdicts[s].status is Status.PRESENT for s in (WASHER, HEX, 4))


def test_scribbles_do_not_create_a_missing_part(cad_scene):
    import cv2

    cad, lab = cad_scene
    real, _ = draw_scene(palette="photo", noise=4, missing=(4,))
    rng = np.random.default_rng(3)
    for _ in range(12):
        p = rng.integers([455, 335], [545, 425], (2, 2))
        cv2.line(real, tuple(map(int, p[0])), tuple(map(int, p[1])), (60, 40, 30), 3)
    _, _, verdicts, _ = _run(real, lab, cad)
    assert verdicts[4].status is Status.ABSENT


def test_scribbles_over_present_part_keep_it_present(cad_scene):
    import cv2

    cad, lab = cad_scene
    real, _ = draw_scene(palette="photo", noise=4)
    rng = np.random.default_rng(3)
    for _ in range(12):
        p = rng.integers([455, 335], [545, 425], (2, 2))
        cv2.line(real, tuple(map(int, p[0])), tuple(map(int, p[1])), (60, 40, 30), 3)
    _, _, verdicts, _ = _run(real, lab, cad)
    assert verdicts[4].status is Status.PRESENT


def test_half_occluded_part_is_uncertain_not_absent(cad_scene):
    """Strong support on half the contour is mixed evidence: review, not ABSENT."""
    import cv2

    cad, lab = cad_scene
    real, _ = draw_scene(palette="photo", noise=4)
    cv2.rectangle(real, (500, 320), (560, 440), (110, 110, 115), -1)
    _, dets, verdicts, _ = _run(real, lab, cad)
    assert verdicts[4].status is Status.UNCERTAIN
    assert dets[4].evidence.largest_gap >= 0.3  # the unsupported sectors form one arc


KNOWN_UNDETECTABLE = pytest.mark.xfail(
    strict=True, reason="known limitation: a flat round opening close to head size fits the CAD hexagon within the "
                        "edge tolerance; the hexagon-vs-round, size-consistency and inner-opening stages that could "
                        "catch it did not separate on the calibration photo and are disabled (docs/limitations.md)")


def _hole_scene(frac: float, boss: float | None = None):
    """Bolt removed, washer kept: a dark round hole (optionally inside a
    raised boss) where the hexagonal head should be."""
    import cv2

    real, _ = draw_scene(palette="photo", noise=4, missing=(HEX,))
    if boss:
        rb = int(round(boss * 32))
        cv2.circle(real, (300, 250), rb, (196, 196, 202), -1)  # boss face
        cv2.circle(real, (300, 250), rb, (120, 120, 125), 2)  # boss edge (shadow)
    r = int(round(frac * 32))  # 32 = CAD hexagon circumradius
    cv2.circle(real, (300, 250), r + 3, (225, 225, 230), -1)  # light rim
    cv2.circle(real, (300, 250), r, (55, 55, 60), -1)  # dark opening
    return real


@pytest.mark.parametrize("frac,boss", [
    (0.62, None), (0.70, None), (0.66, 0.92),
    pytest.param(0.78, None, marks=KNOWN_UNDETECTABLE), pytest.param(0.85, None, marks=KNOWN_UNDETECTABLE)])
def test_empty_round_hole_where_hex_head_expected_is_not_present(cad_scene, frac, boss):
    """Its round edge (or the boss edge) partly coincides with the CAD
    hexagon, but an empty opening must never be reported PRESENT."""
    cad, lab = cad_scene
    _, dets, verdicts, _ = _run(_hole_scene(frac, boss), lab, cad)
    assert verdicts[HEX].status is not Status.PRESENT, (frac, boss, verdicts[HEX], dets[HEX].evidence.as_dict())
    assert verdicts[WASHER].status is Status.PRESENT and verdicts[4].status is Status.PRESENT


@pytest.mark.parametrize("angle", [0.0, 17.0, 41.0])
def test_real_hex_head_stays_present_under_enabled_optional_stages(cad_scene, angle):
    """A real hex head must pass every optional stage that calibration enabled
    (stages calibration disabled are not scored and must not appear)."""
    cad, lab = cad_scene
    real, _ = draw_scene(palette="photo", noise=5, hex_angle=angle)
    _, dets, verdicts, _ = _run(real, lab, cad)
    assert verdicts[HEX].status is Status.PRESENT, dets[HEX].evidence.as_dict()
    vc = VerificationConfig()
    optional = {"size_consistency": vc.size_gain_ref, "inner_opening": vc.inner_ref, "shape_hex_vs_round": vc.shape_ref}
    for stage, ref in optional.items():
        if ref is None:
            assert stage not in verdicts[HEX].contributions
        else:
            assert verdicts[HEX].contributions[stage] >= 0.6


def test_heavy_noise_keeps_parts_present(cad_scene):
    cad, lab = cad_scene
    real, _ = draw_scene(palette="photo", noise=25)
    _, _, verdicts, reg = _run(real, lab, cad)
    assert all(verdicts[s].status is Status.PRESENT for s in (WASHER, HEX, 4))
