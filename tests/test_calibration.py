import pytest

from src.calibration import CalibrationError, derive
from src.config import VerificationConfig


def row(label, es, geo, r_es=None, r_geo=None, gain=0.0, source="BG_00.png", target=False, hexness=None):
    return {"label": label, "edge_support": es, "completeness": geo,
            "ratio_edge": r_es, "ratio_completeness": r_geo, "size_gain": gain,
            "source": source, "opening_target": target, "hexness": hexness}


def openings():
    return [row("OPENING", 0.6, 0.7, gain=0.30 + 0.05 * i, source="synthetic_opening_25_62", target=True,
                hexness=-0.3 - 0.05 * i) for i in range(3)]


def rows():
    present = [row("PRESENT", 0.5 + 0.02 * i, 0.7 + 0.02 * i, 0.9 + 0.01 * i, 0.95, gain=0.01 * i,
                   hexness=-0.1 + 0.02 * i) for i in range(10)]
    absent = [row("ABSENT", 0.1, 0.2, 0.15, 0.2), row("ABSENT", 0.3, 0.45, 0.4, 0.35)]
    return present + absent + openings()


def test_rule_floor_is_max_absent_ref_is_p10_present():
    p = derive(rows())["parameters"]
    assert p["edge_floor"] == 0.3 and p["completeness_floor"] == 0.45
    assert p["edge_ref"] == pytest.approx(0.518, abs=1e-3)
    assert p["completeness_ref"] == pytest.approx(0.718, abs=1e-3)
    # Peer ratios: stricter of the two (higher floor, lower ref).
    assert p["peer_floor"] == 0.4
    assert p["peer_ref"] == pytest.approx(min(0.909, 0.95), abs=1e-3)


def test_size_stage_rule_and_openings_do_not_move_edge_floors():
    p = derive(rows())["parameters"]
    assert p["size_gain_floor"] == 0.30  # min over opening targets
    assert p["size_gain_ref"] == pytest.approx(0.081, abs=1e-3)  # 90th percentile of present gains
    # Openings (edge 0.6 > every ABSENT value) are excluded from the edge / contour floors.
    assert p["edge_floor"] == 0.3 and p["completeness_floor"] == 0.45


def test_size_floor_uses_only_openings_that_pass_the_earlier_stages():
    # An opening the edge / contour stages already reject (weak outline) has a
    # tiny gain; it must not drag the size floor down.
    weak = row("OPENING", 0.1, 0.2, gain=0.01, source="synthetic_opening_23_hole62", target=True)
    p = derive(rows() + [weak])["parameters"]
    assert p["size_gain_floor"] == 0.30


def test_shape_diagnostics_are_recorded_not_used():
    st = derive(rows())["statistics"]
    assert st["hexness"]["separates"] is True  # synthetic rows: openings clearly rounder
    assert "shape_floor" not in derive(rows())["parameters"]


def test_optional_stage_without_opening_negatives_is_disabled_not_guessed():
    r = derive([x for x in rows() if x["label"] != "OPENING"])
    assert r["parameters"]["size_gain_ref"] is None and r["parameters"]["size_gain_floor"] is None
    assert "size_gain" in r["disabled_stages"]


def test_inseparable_optional_stage_is_disabled_and_recorded():
    bad = rows() + [row("OPENING", 0.6, 0.7, gain=0.02, source="synthetic_opening_22_boss", target=True)]
    r = derive(bad)
    assert r["parameters"]["size_gain_floor"] is None
    assert "does not separate" in r["disabled_stages"]["size_gain"]


def test_inner_opening_stage_rule():
    rs = [dict(x, inner_support=(0.05 + 0.01 * i if x["label"] == "PRESENT" else 0.9)) for i, x in enumerate(rows())]
    p = derive(rs)["parameters"]
    assert p["inner_floor"] == 0.9 and p["inner_ref"] < p["inner_floor"]


def test_inseparable_cue_is_an_error_not_a_silent_threshold():
    bad = rows() + [row("ABSENT", 0.9, 0.95, 0.99, 0.99)]
    with pytest.raises(CalibrationError):
        derive(bad)


def test_too_little_data_is_an_error():
    with pytest.raises(CalibrationError):
        derive([row("PRESENT", 0.6, 0.8, 1.0, 1.0)])


def test_config_defaults_are_ordered():
    c = VerificationConfig()
    assert c.edge_floor < c.edge_ref and c.completeness_floor < c.completeness_ref and c.peer_floor < c.peer_ref
    assert c.absent_threshold < c.present_threshold
    for ref, floor in ((c.size_gain_ref, c.size_gain_floor), (c.inner_ref, c.inner_floor)):
        assert (ref is None) == (floor is None) and (ref is None or ref < floor)
    assert c.shape_ref is None and c.shape_floor is None  # shape stage disabled (failed calibration)
