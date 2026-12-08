"""Central verification engine (Module E).

Turns measured evidence into PRESENT / ABSENT / UNCERTAIN (UNCERTAIN is shown
as REVIEW in the dashboard).

Hierarchical decision
---------------------
For every CAD component::

    CAD component expected
      -> expected position, shape and size (CAD frame, Module A)
      -> registration (Module C) and local search (Module D): position,
         +/-10 % scale, spin for hex heads
      -> evidence at the located placement (oriented edge support, contour
         completeness, occlusion gaps) and the multi-scale size measurement
      -> consistency stages, each normalised to [0, 1]:
           1 edge      n(edge_support)
           2 contour   n(completeness)
           3 peers     n(edge / peer median), n(completeness / peer median)
           4 size      n_size(gain), gain = edge support at the measured size
                       minus edge support at CAD size (larger is worse)
           4b inner    (hexagonal fasteners) n_inner(support of the outline
                       shrunk to clearance-hole size, <= 0.78x; larger is worse)
           5 shape     (hexagonal outlines; DISABLED by default - it failed
                       calibration) n(hexness), hexness = support of the CAD
                       hexagon minus support of a round outline of the same
                       footprint, both searched over size/spin
      -> classification

Each cue is mapped linearly between a floor (0) and a reference (1)::

    n(v) = clip((v - floor) / (ref - floor), 0, 1)

and the score is the **minimum** over the stages that apply,
``S = min(stage scores)``. The rule is non-compensatory: a weak stage cannot
be outvoted by strong ones (a defaced head whose outline is still mostly
complete, but whose edge support is far below its identical siblings, is not
verified). Floors and references are derived from the calibration set only
(``calibration.py``).

The **size stage** is meant to separate "the CAD outline is there" from "a
round edge that only partly fits the CAD outline is there" (an empty hole fits
better at another size); the **inner stage** looks for a strong round edge at
clearance-hole size inside a hexagonal part; the **shape stage** compares a
hexagon with a round outline. All three are implemented and unit-tested, but
**all three are disabled in the shipped configuration**: on the calibration
photo none of them separated present heads from synthetic empty openings that
pass stages 1-3 (calibration.json, ``disabled_stages``). Openings close to head
size are therefore a known undetectable class (docs/limitations.md).

Appearance cues (NCC, colour distinctiveness, texture, family colour
consistency) are measured and reported but do not enter ``S``: their
present/absent distributions overlapped on the labelled data.

Decision
--------
* part not inspectable (no / fringe-only CAD pixels)  -> UNCERTAIN
* registration FAILED or part mostly outside photo    -> UNCERTAIN
* S >= present_threshold                              -> PRESENT
Stages 4, 4b and 5 are *optional*: calibration enables a stage only if it
separates the classes on the calibration data, otherwise its parameters stay
None and it is not used (recorded in calibration.json).

* clear outline at a size outside the presence range
  and not verified at CAD size                        -> UNCERTAIN, WRONG_SIZE_OR_OPENING
* every geometric cue weak: max(n_edge, n_completeness) <= absent_threshold,
  and registration RELIABLE (reliability >= min_reliability_for_absent)
                                                      -> ABSENT (missing)
* otherwise UNCERTAIN with the limiting stage as reason: OCCLUDED (one
  contiguous unsupported arc), BELOW_PEERS, or EVIDENCE_AMBIGUOUS.

PRESENT needs every stage to be strong, ABSENT needs every geometric cue to
be weak. A half-occluded part is therefore UNCERTAIN, not ABSENT; a
wrong-size part or an empty opening is UNCERTAIN, not PRESENT.

Confidence (reported, never invented)
-------------------------------------
* PRESENT : S x registration reliability
* ABSENT  : (1 - strongest normalised cue) x registration reliability
* UNCERTAIN: no confidence in a verdict; the evidence score S is reported.
The evaluation reports how often each confidence bin is correct
(``evaluation.confidence_reliability``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from .component_analyzers import Evidence
from .config import VerificationConfig
from .image_registration import RegistrationResult, RegStatus
from .mask_processor import CADComponent, Visibility


class Status(str, Enum):
    PRESENT = "PRESENT"
    ABSENT = "ABSENT"
    UNCERTAIN = "UNCERTAIN"


class Reason(str, Enum):
    EVIDENCE_STRONG = "sufficient visual evidence at the expected location"
    EVIDENCE_WEAK = "expected location reliably inspected; evidence indicates the part is missing"
    EVIDENCE_AMBIGUOUS = "outline only partly supported (possible occlusion, damage, defacement or reflection)"
    NOT_VISIBLE_IN_VIEW = "only anti-aliasing fragments in the CAD mask: occluded in this view"
    CAD_DATA_ISSUE = "JSON component has no pixels in the mask (unresolved CAD-data issue)"
    REGISTRATION_FAILED = "CAD-to-real registration unreliable; no absence verdict possible"
    OUT_OF_FRAME = "expected location mostly outside the photograph"
    REGISTRATION_DEGRADED = "evidence weak but registration not reliable enough to declare ABSENT"
    BELOW_PEERS = "outline evidence clearly weaker than identical parts in the same photo"
    WRONG_SIZE_CANDIDATE = ("not verified at CAD size, but a clear outline at a different size "
                            "(wrong-size part, or an empty hole / opening where the part should be)")
    INNER_OPENING = ("strong round edge at clearance-hole size inside the expected part "
                     "(possible empty bolt hole)")
    ROUND_NOT_HEX = ("a round outline explains the edges clearly better than the expected hexagon "
                     "(possible empty hole or opening)")
    SIZE_INCONSISTENT = ("outline fits clearly better at another size than at CAD size "
                         "(possible empty hole, opening or wrong-size part)")
    OCCLUDED = "outline supported except on one contiguous arc (probable partial occlusion or damage)"


@dataclass
class Verdict:
    stencil: int
    status: Status
    reason: Reason
    score: float | None
    confidence: float | None
    contributions: dict[str, float] = field(default_factory=dict)

    @property
    def inspected(self) -> bool:
        return self.score is not None


def _lin(v: float, floor: float, ref: float) -> float:
    return max(0.0, min(1.0, (v - floor) / max(1e-9, ref - floor)))


def _lin_down(v: float, floor: float, ref: float) -> float:
    """Decreasing map for cues where larger is worse (ref < floor)."""
    return max(0.0, min(1.0, (floor - v) / max(1e-9, floor - ref)))


def size_gain(ev: Evidence) -> float:
    """Edge-support gain of the best size (0.70-1.40x) over the presence
    placement; 0 when the measured size lies within the presence range."""
    if ev.size_edge_support is None:
        return 0.0
    return max(0.0, ev.size_edge_support - ev.edge_support)


def evidence_score(ev: Evidence, cfg: VerificationConfig) -> tuple[float, dict[str, float]]:
    """Return S = min over the consistency stages and every stage's score."""
    n_es = _lin(ev.edge_support, cfg.edge_floor, cfg.edge_ref)
    n_geo = _lin(ev.geometry, cfg.completeness_floor, cfg.completeness_ref)
    parts = {"edge_support": n_es, "completeness": n_geo}
    if ev.peer_edge_support is not None and ev.peer_geometry is not None:
        r_es = ev.edge_support / max(ev.peer_edge_support, 1e-3)
        r_geo = ev.geometry / max(ev.peer_geometry, 1e-3)
        parts["edge_vs_peers"] = _lin(r_es, cfg.peer_floor, cfg.peer_ref)
        parts["completeness_vs_peers"] = _lin(r_geo, cfg.peer_floor, cfg.peer_ref)
    if cfg.size_gain_ref is not None and cfg.size_gain_floor is not None:
        parts["size_consistency"] = _lin_down(size_gain(ev), cfg.size_gain_floor, cfg.size_gain_ref)
    if ev.inner_support is not None and cfg.inner_ref is not None and cfg.inner_floor is not None:
        parts["inner_opening"] = _lin_down(ev.inner_support, cfg.inner_floor, cfg.inner_ref)
    if ev.hexness is not None and cfg.shape_ref is not None and cfg.shape_floor is not None:
        parts["shape_hex_vs_round"] = _lin(ev.hexness, cfg.shape_floor, cfg.shape_ref)
    score = min(parts.values())
    return score, {k: round(v, 4) for k, v in parts.items()}


def limiting_stage(contrib: dict[str, float]) -> str:
    stages = {k: v for k, v in contrib.items()
              if k in ("edge_support", "completeness", "edge_vs_peers", "completeness_vs_peers", "size_consistency",
                        "inner_opening", "shape_hex_vs_round")}
    return min(stages, key=stages.get)


def verify(
    comp: CADComponent,
    ev: Evidence | None,
    reg: RegistrationResult,
    cfg: VerificationConfig,
) -> Verdict:
    if comp.visibility is Visibility.EMPTY:
        return Verdict(comp.stencil, Status.UNCERTAIN, Reason.CAD_DATA_ISSUE, None, None)
    if comp.visibility is Visibility.FRINGE_ONLY or ev is None:
        return Verdict(comp.stencil, Status.UNCERTAIN, Reason.NOT_VISIBLE_IN_VIEW, None, None)
    score, contrib = evidence_score(ev, cfg)
    # Strongest single geometric cue: ABSENT requires *every* cue to be weak.
    strongest = max(contrib["edge_support"], contrib["completeness"])
    contrib["strongest_cue"] = round(strongest, 4)
    if reg.status is RegStatus.FAILED:
        return Verdict(comp.stencil, Status.UNCERTAIN, Reason.REGISTRATION_FAILED, score, None, contrib)
    if ev.in_frame < cfg.min_in_frame:
        return Verdict(comp.stencil, Status.UNCERTAIN, Reason.OUT_OF_FRAME, score, None, contrib)
    rel = reg.reliability
    contrib_out = dict(contrib)
    if score >= cfg.present_threshold:
        return Verdict(comp.stencil, Status.PRESENT, Reason.EVIDENCE_STRONG, score, score * rel, contrib_out)
    stage = limiting_stage(contrib)
    contrib_out["limiting_stage"] = stage
    # Not verified at CAD size: was a clear outline found at another size?
    off_nominal = ev.measured_scale < cfg.nominal_scale_range[0] or ev.measured_scale > cfg.nominal_scale_range[1]
    if ev.size_edge_support is not None and ev.size_geometry is not None and off_nominal:
        g_size = min(_lin(ev.size_edge_support, cfg.edge_floor, cfg.edge_ref),
                     _lin(ev.size_geometry, cfg.completeness_floor, cfg.completeness_ref))
        contrib_out["at_measured_size"] = round(g_size, 4)
        if g_size >= cfg.present_threshold:
            return Verdict(comp.stencil, Status.UNCERTAIN, Reason.WRONG_SIZE_CANDIDATE, score, None, contrib_out)
    if strongest <= cfg.absent_threshold:
        if rel >= cfg.min_reliability_for_absent and reg.status is RegStatus.RELIABLE:
            return Verdict(comp.stencil, Status.ABSENT, Reason.EVIDENCE_WEAK, score, (1 - strongest) * rel, contrib_out)
        return Verdict(comp.stencil, Status.UNCERTAIN, Reason.REGISTRATION_DEGRADED, score, None, contrib_out)
    if stage == "inner_opening":
        reason = Reason.INNER_OPENING
    elif stage == "shape_hex_vs_round":
        reason = Reason.ROUND_NOT_HEX
    elif stage == "size_consistency":
        reason = Reason.SIZE_INCONSISTENT
    elif stage in ("edge_vs_peers", "completeness_vs_peers"):
        reason = Reason.BELOW_PEERS
    else:
        unsupported = 1.0 - ev.geometry
        one_arc = unsupported >= cfg.occlusion_min_unsupported and ev.largest_gap >= cfg.occlusion_arc_share * unsupported
        reason = Reason.OCCLUDED if one_arc else Reason.EVIDENCE_AMBIGUOUS
    return Verdict(comp.stencil, Status.UNCERTAIN, reason, score, None, contrib_out)
