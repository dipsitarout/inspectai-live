import numpy as np
import pytest

from src.component_analyzers import Evidence
from src.config import VerificationConfig
from src.image_registration import RegistrationResult, RegStatus
from src.mask_processor import CADComponent, ComponentKind, Visibility
from src.verification_engine import Reason, Status, evidence_score, verify

CFG = VerificationConfig()


def comp(vis=Visibility.VISIBLE):
    return CADComponent(stencil=1, name="w", family="w", kind=ComponentKind.WASHER, visibility=vis,
                        area_px=100, clean_area_px=100, n_regions=1, n_solid_regions=1, dominant_area_px=100)


def reg(status=RegStatus.RELIABLE, rel=1.0):
    return RegistrationResult(status, "test", np.eye(3), 0.5, rel, 0.7, 0, 0, None, None)


def ev(es, geo, peer=None):
    e = Evidence(edge_support=es, geometry=geo, in_frame=1.0)
    if peer is not None:
        e.peer_edge_support, e.peer_geometry = peer
    return e


def test_strong_evidence_present_with_confidence():
    v = verify(comp(), ev(0.7, 0.9), reg(), CFG)
    assert v.status is Status.PRESENT and v.confidence is not None and 0 < v.confidence <= 1


def test_weak_evidence_absent_only_with_reliable_registration():
    assert verify(comp(), ev(0.0, 0.0), reg(), CFG).status is Status.ABSENT
    v = verify(comp(), ev(0.0, 0.0), reg(RegStatus.DEGRADED, 0.5), CFG)
    assert v.status is Status.UNCERTAIN and v.reason is Reason.REGISTRATION_DEGRADED


def test_failed_registration_never_absent():
    v = verify(comp(), ev(0.0, 0.0), reg(RegStatus.FAILED, 0.1), CFG)
    assert v.status is Status.UNCERTAIN and v.reason is Reason.REGISTRATION_FAILED


def test_non_compensatory_one_weak_cue_blocks_presence():
    # Perfect edge support cannot make up for a contour supported on one side only ...
    s, parts = evidence_score(ev(1.0, CFG.completeness_floor), CFG)
    assert s == 0.0 and parts["edge_support"] == 1.0
    # ... but one strong cue also blocks ABSENT: mixed evidence goes to review.
    v = verify(comp(), ev(1.0, CFG.completeness_floor), reg(), CFG)
    assert v.status is Status.UNCERTAIN and v.reason is Reason.EVIDENCE_AMBIGUOUS


def test_absent_requires_every_cue_weak():
    weak_es = CFG.edge_floor + 0.2 * (CFG.edge_ref - CFG.edge_floor)
    weak_geo = CFG.completeness_floor + 0.2 * (CFG.completeness_ref - CFG.completeness_floor)
    v = verify(comp(), ev(weak_es, weak_geo), reg(), CFG)
    assert v.status is Status.ABSENT and v.reason is Reason.EVIDENCE_WEAK
    assert v.confidence == pytest.approx(1 - 0.2, abs=1e-6)


def test_ambiguous_evidence_uncertain():
    es = CFG.edge_floor + 0.5 * (CFG.edge_ref - CFG.edge_floor)
    geo = CFG.completeness_floor + 0.5 * (CFG.completeness_ref - CFG.completeness_floor)
    s, _ = evidence_score(ev(es, geo), CFG)
    assert CFG.absent_threshold < s < CFG.present_threshold
    assert verify(comp(), ev(es, geo), reg(), CFG).status is Status.UNCERTAIN


def test_peer_reference_flags_part_far_below_siblings():
    alone = verify(comp(), ev(0.6, 0.72), reg(), CFG)
    assert alone.status is Status.PRESENT
    with_peers = verify(comp(), ev(0.6, 0.72, peer=(0.9, 1.0)), reg(), CFG)
    assert with_peers.status is not Status.PRESENT
    assert with_peers.status is Status.UNCERTAIN and with_peers.reason is Reason.BELOW_PEERS
    # Siblings at the same level do not penalise.
    s_alone, _ = evidence_score(ev(0.6, 0.85), CFG)
    s_peers, _ = evidence_score(ev(0.6, 0.85, peer=(0.62, 0.86)), CFG)
    assert s_peers == s_alone


def test_not_inspectable_and_cad_issue():
    assert verify(comp(Visibility.FRINGE_ONLY), None, reg(), CFG).reason is Reason.NOT_VISIBLE_IN_VIEW
    v = verify(comp(Visibility.EMPTY), None, reg(), CFG)
    assert v.status is Status.UNCERTAIN and v.reason is Reason.CAD_DATA_ISSUE and v.score is None


def test_out_of_frame_uncertain():
    e = ev(0.0, 0.0)
    e.in_frame = 0.2
    assert verify(comp(), e, reg(), CFG).reason is Reason.OUT_OF_FRAME


def test_score_monotonic_in_each_cue():
    xs = np.linspace(0, 1, 11)
    s_es = [evidence_score(ev(x, 0.9), CFG)[0] for x in xs]
    s_geo = [evidence_score(ev(0.7, x), CFG)[0] for x in xs]
    assert all(b >= a for a, b in zip(s_es, s_es[1:]))
    assert all(b >= a for a, b in zip(s_geo, s_geo[1:]))


def test_wrong_size_candidate_only_outside_presence_range():
    e = ev(0.0, 0.0)
    e.measured_scale, e.size_edge_support, e.size_geometry = 1.25, 0.8, 0.95
    v = verify(comp(), e, reg(), CFG)
    assert v.status is Status.UNCERTAIN and v.reason is Reason.WRONG_SIZE_CANDIDATE
    e.measured_scale = 1.05  # inside the presence range: no special case
    assert verify(comp(), e, reg(), CFG).status is Status.ABSENT
    e.measured_scale, e.size_edge_support, e.size_geometry = 1.25, 0.1, 0.2  # weak at that size too
    assert verify(comp(), e, reg(), CFG).status is Status.ABSENT


# --- Hierarchical stages (size consistency, non-compensatory minimum, occlusion) ---
# Optional stages are enabled by calibration; their decision logic is tested
# with explicit illustrative parameters, independent of the calibrated values.
from dataclasses import replace as _replace

SCFG = _replace(CFG, size_gain_ref=0.06, size_gain_floor=0.30, inner_ref=0.25, inner_floor=0.70)

def strong(es_extra=0.05):
    """Evidence that passes the edge and contour stages comfortably."""
    return ev(CFG.edge_ref + es_extra, CFG.completeness_ref)


def test_round_opening_is_not_present_even_if_cad_outline_partly_fits():
    # An empty hole: the CAD outline is partly supported at CAD size (would
    # pass edge + contour), but a much better outline exists at 0.72x.
    e = strong()
    e.measured_scale, e.size_edge_support, e.size_geometry = 0.725, e.edge_support + SCFG.size_gain_floor, 1.0
    v = verify(comp(), e, reg(), SCFG)
    assert v.status is not Status.PRESENT
    assert v.status is Status.UNCERTAIN and v.reason is Reason.WRONG_SIZE_CANDIDATE
    assert v.contributions["size_consistency"] == 0.0
    assert v.contributions["limiting_stage"] == "size_consistency"


def test_small_size_gain_of_a_present_part_does_not_block():
    e = strong()
    e.measured_scale, e.size_edge_support, e.size_geometry = 0.875, e.edge_support + SCFG.size_gain_ref, 0.9
    v = verify(comp(), e, reg(), SCFG)
    assert v.status is Status.PRESENT and v.contributions["size_consistency"] == 1.0


def test_size_inconsistency_inside_presence_range_goes_to_review():
    e = strong()
    gain = 0.5 * (SCFG.size_gain_ref + SCFG.size_gain_floor)  # halfway: stage score 0.5 < present threshold
    e.measured_scale, e.size_edge_support, e.size_geometry = 1.075, e.edge_support + gain, 1.0
    v = verify(comp(), e, reg(), SCFG)
    assert v.status is Status.UNCERTAIN and v.reason is Reason.SIZE_INCONSISTENT


def test_size_stage_monotonic_in_gain():
    scores = []
    for g in np.linspace(0, SCFG.size_gain_floor + 0.1, 12):
        e = strong()
        e.measured_scale, e.size_edge_support, e.size_geometry = 0.75, e.edge_support + g, 1.0
        scores.append(evidence_score(e, SCFG)[0])
    assert all(b <= a for a, b in zip(scores, scores[1:]))


def test_one_weak_stage_is_not_outvoted_by_strong_ones():
    # Edge support at 0.5 of its normalised range, contour perfect: a
    # geometric mean would give 0.71 (PRESENT); the minimum gives 0.5.
    es = CFG.edge_floor + 0.5 * (CFG.edge_ref - CFG.edge_floor)
    s, parts = evidence_score(ev(es, 1.0), CFG)
    assert s == pytest.approx(0.5, abs=1e-3) and parts["completeness"] == 1.0
    assert verify(comp(), ev(es, 1.0), reg(), CFG).status is Status.UNCERTAIN


def test_one_sided_gap_is_reported_as_occlusion_and_never_absent():
    e = ev(0.9, 0.5)
    e.largest_gap = 0.45  # unsupported sectors (50 %) form one arc of 45 %
    v = verify(comp(), e, reg(), CFG)
    assert v.status is Status.UNCERTAIN and v.reason is Reason.OCCLUDED
    e.largest_gap = 0.1  # scattered gaps: not called occlusion
    assert verify(comp(), e, reg(), CFG).reason is Reason.EVIDENCE_AMBIGUOUS


def test_shape_stage_logic_when_enabled():
    # Disabled in the shipped configuration (it failed calibration); the logic
    # is tested with explicit, illustrative parameters.
    from dataclasses import replace

    cfg = replace(CFG, shape_ref=-0.1, shape_floor=-0.3)
    e = strong()
    e.hex_support, e.round_support = 0.6, 0.95  # hexness -0.35: clearly round
    v = verify(comp(), e, reg(), cfg)
    assert v.status is Status.UNCERTAIN and v.reason is Reason.ROUND_NOT_HEX
    e.hex_support, e.round_support = 0.6, 0.65  # hexness -0.05: rounded-looking real head
    assert verify(comp(), e, reg(), cfg).status is Status.PRESENT
    # Shipped config: hexness is ignored.
    e.hex_support, e.round_support = 0.6, 0.95
    assert "shape_hex_vs_round" not in evidence_score(e, CFG)[1]


def test_inner_opening_stage_flags_a_hole_inside_the_expected_head():
    e = strong()
    e.inner_support = 0.95  # strong round edge at clearance-hole size
    v = verify(comp(), e, reg(), SCFG)
    assert v.status is Status.UNCERTAIN and v.reason is Reason.INNER_OPENING
    e.inner_support = 0.2  # weak inner features of a solid head
    assert verify(comp(), e, reg(), SCFG).status is Status.PRESENT
    assert "inner_opening" not in evidence_score(e, _replace(CFG, inner_ref=None, inner_floor=None))[1]
