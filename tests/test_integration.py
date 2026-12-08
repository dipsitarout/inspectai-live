"""Integration tests on the supplied dataset (slow: ~20-30 s per photograph).

Run only these with:  pytest -m integration
Skip them with:       pytest -m "not integration"
"""

import csv
import io
import json

import pytest

from src.config import InspectAIConfig
from src.data_loader import discover_dataset
from src.image_registration import RegStatus
from src.pipeline import InspectionPipeline
from src.report_generator import render_images, to_csv, to_json
from tests.conftest import DATASET

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def pipe():
    return InspectionPipeline(InspectAIConfig())


@pytest.fixture(scope="module")
def cases():
    return discover_dataset(DATASET)


def _status(res):
    return {c.component.stencil: c.verdict.status.value for c in res.components if c.component.inspectable}


def test_both_test_cases_load(cases):
    assert {"TestCase1", "TestCase2"} <= set(cases)
    assert len(cases["TestCase1"].real_paths) == 4
    assert all(len(tc.components) == 32 for tc in cases.values())
    assert any("does not match" in w for w in cases["TestCase2"].warnings)


@pytest.fixture(scope="module")
def tc1_baseline(pipe, cases):
    return pipe.run(cases["TestCase1"])


def test_tc1_baseline_all_present(tc1_baseline):
    res = tc1_baseline
    assert res.registration.status is RegStatus.RELIABLE
    st = _status(res)
    assert len(st) == 14
    assert all(v == "PRESENT" for v in st.values()), st
    c = res.counts()
    assert c["cad_data_issues"] == 3 and c["not_inspectable"] == 18


def test_tc1_testimage_missing_parts(pipe, cases):
    tc = cases["TestCase1"]
    res = pipe.run(tc, next(p for p in tc.real_paths if p.name == "BG_00_TestImage.png"))
    st = _status(res)
    assert st[10] == "ABSENT" and st[24] == "ABSENT"
    assert sum(v == "ABSENT" for v in st.values()) == 2
    assert res.overall_status.startswith("FAIL")


def test_tc1_testimage2_runs(pipe, cases):
    tc = cases["TestCase1"]
    res = pipe.run(tc, next(p for p in tc.real_paths if p.name == "BG_00_TestImage2.png"))
    assert res.registration.status is RegStatus.RELIABLE
    assert _status(res)[10] in ("PRESENT", "UNCERTAIN")  # re-pasted, not removed


def test_tc1_testimage3_defaced_head_not_passed(pipe, cases):
    tc = cases["TestCase1"]
    res = pipe.run(tc, next(p for p in tc.real_paths if p.name == "BG_00_TestImage3.png"))
    assert res.registration.status is RegStatus.RELIABLE
    st = _status(res)
    assert len(st) == 14
    assert st[25] != "PRESENT"  # face covered by scribbles: must at least go to review
    assert all(v != "ABSENT" for k, v in st.items() if k != 25), st


def test_tc2_missing_bolts_flagged(pipe, cases):
    """TestCase2: the two upper M8 bolts (30, 31) are empty holes in the photo
    (see evaluation/ground_truth.json); every other visible part is present."""
    res = pipe.run(cases["TestCase2"])
    assert res.registration.status is RegStatus.RELIABLE
    st = _status(res)
    assert len(st) == 8
    assert st[30] != "PRESENT" and st[31] != "PRESENT", st
    assert all(v != "ABSENT" for k, v in st.items() if k not in (30, 31)), st
    assert not res.overall_status.startswith("PASS")


def test_reports_and_images(pipe, cases, tc1_baseline):
    res = tc1_baseline
    rows = list(csv.DictReader(io.StringIO("\n".join(
        l for l in to_csv(res).splitlines() if not l.startswith("#")))))
    assert len(rows) == 32 and "position_dev_px" in rows[0]
    d = json.loads(to_json(res))
    assert d["inputs"]["real_image"] == "BG_00.png"
    assert d["counts"]["total_in_json"] == 32
    imgs = render_images(pipe.load_cad(cases["TestCase1"]), res)
    assert {"cad_annotated", "real_annotated", "missing", "deviation", "side_by_side"} <= set(imgs)
    assert imgs["real_annotated"].shape[:2] == (3024, 4032)


def test_dashboard_data_loading():
    from dashboard.app_core import list_cases, load_case_preview

    cases = list_cases(str(DATASET))
    assert "TestCase1" in cases
    prev = load_case_preview(str(DATASET), "TestCase2")
    assert prev["n_components"] == 32


# --- Problem Statement 2 and robustness on the real photographs -----------------

def _stack_with(res, stencil):
    from src.evaluation import removable_stacks

    return next(g for g in removable_stacks(res)[0] if stencil in g)


def test_ps2_displaced_part_position_warning(pipe, cases, tc1_baseline):
    """Washer 9 + head 23 moved 60 px: still found, displacement measured
    within 12 px, position warning raised; unmoved parts unaffected."""
    from src.data_loader import load_color
    from src.evaluation import perturb_component
    from src.geometric_inspection import GeoStatus

    tc = cases["TestCase1"]
    g = _stack_with(tc1_baseline, 9)
    img = perturb_component(load_color(tc.baseline_real), tc1_baseline, g, dx=-60.0, dy=0.0)
    res = pipe.run(tc, tc.baseline_real, real_image=img, real_name="shift60")
    by = {c.component.stencil: c for c in res.components}
    base = {c.component.stencil: c for c in tc1_baseline.components}
    w = by[9]
    assert w.verdict.status.value == "PRESENT"
    mdx = w.geometry.detected_centroid[0] - base[9].geometry.detected_centroid[0]
    assert abs(mdx - (-60.0)) <= 12, mdx
    assert w.geometry.status in (GeoStatus.POSITION_WARNING, GeoStatus.POSITION_AND_DIMENSION_WARNING)
    assert by[6].verdict.status.value == "PRESENT"


def test_ps2_resized_part_size_measured(pipe, cases, tc1_baseline):
    """Stack 9 + 23 enlarged by 25 %: never reported ABSENT; its measured size
    grows by 25 % +/- 10 % and a dimension warning (or wrong-size review) is raised."""
    from src.data_loader import load_color
    from src.evaluation import perturb_component
    from src.verification_engine import Reason

    tc = cases["TestCase1"]
    g = _stack_with(tc1_baseline, 9)
    img = perturb_component(load_color(tc.baseline_real), tc1_baseline, g, scale=1.25)
    res = pipe.run(tc, tc.baseline_real, real_image=img, real_name="scale125")
    w = next(c for c in res.components if c.component.stencil == 9)
    b = next(c for c in tc1_baseline.components if c.component.stencil == 9)
    assert w.verdict.status.value != "ABSENT"
    ratio = w.detection.evidence.measured_scale / b.detection.evidence.measured_scale
    assert abs(ratio - 1.25) <= 0.10, ratio
    assert "DIMENSION" in w.geometry.status.value or w.verdict.reason is Reason.WRONG_SIZE_CANDIDATE


def test_global_photo_misalignment_is_registered(pipe, cases):
    """Whole photograph shifted 40 px and rotated 2 deg: registration recovers
    it and no part is reported missing."""
    import cv2

    from src.data_loader import load_color

    tc = cases["TestCase1"]
    img = load_color(tc.baseline_real)
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), 2.0, 1.0)
    M[:, 2] += (40, -25)
    moved = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    res = pipe.run(tc, tc.baseline_real, real_image=moved, real_name="misaligned")
    assert res.registration.status is RegStatus.RELIABLE
    st = _status(res)
    assert not any(v == "ABSENT" for v in st.values()), st
    assert sum(v == "PRESENT" for v in st.values()) >= 12


def test_calibration_reproduces_config(cases):
    """Re-running the calibration rule on the calibration set must give the
    values stored in VerificationConfig (no hand-tuned thresholds)."""
    from src.calibration import collect, derive
    from src.config import VerificationConfig

    params = derive(collect(InspectionPipeline(), cases["TestCase1"]))["parameters"]
    cfg = VerificationConfig()
    for k, v in params.items():
        assert getattr(cfg, k) == pytest.approx(v, abs=0.002), (k, v, getattr(cfg, k))
