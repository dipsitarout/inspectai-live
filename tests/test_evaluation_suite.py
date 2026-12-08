import numpy as np
import pytest

from src.evaluation_suite import (ABSENT, DEFACED, OCCLUDED, PRESENT, STRESS_CONDITIONS, WRONG_SIZE, Job,
                                  class_metrics, plan_jobs, stress_image)


def r(gt, pred, track="stress", case="TestCase2", cond="blur_gaussian"):
    return {"gt": gt, "pred": pred, "track": track, "test_case": case, "condition": cond}


def test_class_metrics_counts_the_two_critical_errors_separately():
    rows = [r(PRESENT, "PRESENT"), r(PRESENT, "ABSENT"), r(PRESENT, "UNCERTAIN"),
            r(ABSENT, "ABSENT"), r(ABSENT, "PRESENT"), r(WRONG_SIZE, "UNCERTAIN"), r(DEFACED, "PRESENT"),
            r(OCCLUDED, "UNCERTAIN")]
    m = class_metrics(rows)
    assert m[PRESENT]["false_absent"] == 1 and m[PRESENT]["present_rate"] == pytest.approx(1 / 3, abs=1e-3)
    assert m[ABSENT]["passed_as_present"] == 1 and m[ABSENT]["absent_rate"] == 0.5
    assert m[WRONG_SIZE]["caught_rate"] == 1.0 and m[DEFACED]["passed_as_present"] == 1
    assert m[OCCLUDED]["false_absent"] == 0


def test_plan_covers_every_stress_condition_and_defect_type_per_base():
    info = {("TestCase2", "BG_00.png"): {"stacks": [{28}, {29}, {15, 3}], "face_on_heads": [([28], 28), ([29], 29)]}}
    jobs = plan_jobs(info)
    conds = {j.condition for j in jobs}
    assert set(STRESS_CONDITIONS) <= conds
    assert {"missing_single", "missing_multiple", "opening_clearance", "opening_boss", "opening_large",
            "wrong_size_small", "wrong_size_large", "defaced", "shifted_part"} <= conds
    assert all(j.base == "BG_00.png" and j.case == "TestCase2" for j in jobs)
    assert len({j.name for j in jobs}) == len(jobs)  # unique output names


@pytest.mark.parametrize("cond", [c for c in STRESS_CONDITIONS if c not in ("background_swap", "occlusion_partial")])
def test_photometric_and_viewpoint_stress_keep_shape_and_change_pixels(cond):
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)
    out, over = stress_image(img, cond, res=None)
    assert out.shape == img.shape and out.dtype == np.uint8 and over == {}
    assert np.abs(out.astype(int) - img.astype(int)).mean() > 1.0


def test_job_names_are_stable():
    j = Job("synthetic_defects", "TestCase2", "BG_00.png", "opening_boss", {"stack": [28], "target": 28, "seed": 0})
    assert j.name == "BG_00__opening_boss_stack28_target28"
