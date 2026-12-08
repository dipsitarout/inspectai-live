"""Assembly Quality Index (AQI).

An aggregate 0-100 score for one inspected photograph that summarises the
component-level findings without replacing them. **Decision first, score
second:** the grade is set by hard gates, and the numeric AQI is capped so
that it can never look better than the grade allows. A missing component
always means REJECT, however many other parts are fine.

Sub-indices (each 0-1, computed over the inspectable parts)::

    presence     P   = 1 - absent / n            (n = inspectable parts)
    certainty    C   = 1 - uncertain / n         (parts that need review)
    position     Pos = mean_i g(E_p,i / position_tol)   over measured parts
    dimension    Dim = mean_i g(E_d,i / dimension_tol)  over measured parts
    registration R   = registration reliability (0 if FAILED)

    g(r) = 1 for r <= 1 (within tolerance), falling linearly to 0 at r = 2
    (twice the tolerance) - a deviation just over tolerance costs little, one
    at twice the tolerance costs the part's full share.

    AQI_raw = 100 * P * C * Pos * Dim * R     (multiplicative: no compensation)

Grade gates (first that applies) and caps::

    registration FAILED            -> NOT ASSESSABLE   (AQI = None)
    any ABSENT part                -> REJECT           (AQI <= 40)
    any UNCERTAIN part, or
      registration not RELIABLE    -> REVIEW           (AQI <= 75)
    any geometric warning          -> ACCEPT WITH DEVIATIONS (AQI <= 90)
    otherwise                      -> ACCEPT

The caps and g() are a **policy choice**, not fitted: there is no labelled
quality data to calibrate an aggregate against. They are configurable in
``QualityConfig``. The index does not cover parts that cannot be inspected
in this view (they are counted and listed separately), and like every value
here it is in image units, not millimetres.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .config import ToleranceConfig
from .geometric_inspection import GeoStatus
from .image_registration import RegStatus
from .verification_engine import Status


@dataclass
class QualityConfig:
    reject_cap: float = 40.0
    review_cap: float = 75.0
    deviation_cap: float = 90.0
    zero_at_tolerance_multiple: float = 2.0  # g(r) reaches 0 at this multiple of the tolerance


@dataclass
class Finding:
    severity: str  # CRITICAL | MAJOR | MINOR
    stencil: int
    name: str
    finding: str


@dataclass
class QualityIndex:
    aqi: float | None
    aqi_raw: float | None
    grade: str
    gate: str  # why the grade was set
    sub_indices: dict[str, float | None]
    counts: dict[str, int]
    findings: list[Finding] = field(default_factory=list)

    @property
    def critical(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "CRITICAL"]

    def as_dict(self) -> dict:
        d = asdict(self)
        d["n_critical"] = len(self.critical)
        return d


def _g(r: float, zero_at: float) -> float:
    if r <= 1.0:
        return 1.0
    return max(0.0, 1.0 - (r - 1.0) / max(1e-9, zero_at - 1.0))


def assembly_quality(result, tol: ToleranceConfig | None = None,
                     qcfg: QualityConfig | None = None) -> QualityIndex:
    tol = tol or ToleranceConfig()
    qcfg = qcfg or QualityConfig()
    insp = [c for c in result.components if c.component.inspectable]
    n = len(insp)
    absent = [c for c in insp if c.verdict.status is Status.ABSENT]
    uncertain = [c for c in insp if c.verdict.status is Status.UNCERTAIN]
    measured = [c for c in insp if c.geometry.status is not GeoStatus.NOT_MEASURED]
    warned = [c for c in measured if c.geometry.status is not GeoStatus.WITHIN_TOLERANCE]

    findings: list[Finding] = []
    for c in absent:
        findings.append(Finding("CRITICAL", c.component.stencil, c.component.name,
                                f"missing: {c.verdict.reason.value}"))
    for c in uncertain:
        findings.append(Finding("MAJOR", c.component.stencil, c.component.name,
                                f"needs review: {c.verdict.reason.value}"))
    for c in warned:
        g = c.geometry
        parts = []
        if g.position_dev_px is not None and g.position_dev_px > tol.position_tol_px:
            parts.append(f"position off by {g.position_dev_px:.0f} px (tol {tol.position_tol_px:g})")
        if g.diag_dev_pct is not None and abs(g.diag_dev_pct) > tol.dimension_tol_pct:
            parts.append(f"size off by {g.diag_dev_pct:+.1f} % (tol {tol.dimension_tol_pct:g} %)")
        findings.append(Finding("MINOR", c.component.stencil, c.component.name,
                                "; ".join(parts) or g.status.value))

    counts = {"inspectable": n, "present": sum(c.verdict.status is Status.PRESENT for c in insp),
              "absent": len(absent), "uncertain": len(uncertain), "measured": len(measured),
              "geometric_warnings": len(warned),
              "not_inspectable": sum(not c.component.inspectable for c in result.components)}

    reg = result.registration
    if reg.status is RegStatus.FAILED or n == 0:
        return QualityIndex(None, None, "NOT ASSESSABLE",
                            "registration failed" if n else "no inspectable component",
                            {"presence": None, "certainty": None, "position": None, "dimension": None,
                             "registration": 0.0}, counts, findings)

    z = qcfg.zero_at_tolerance_multiple
    P = 1.0 - len(absent) / n
    C = 1.0 - len(uncertain) / n
    pos = [_g((c.geometry.position_dev_px or 0.0) / tol.position_tol_px, z) for c in measured
           if c.geometry.position_dev_px is not None]
    dim = [_g(abs(c.geometry.diag_dev_pct or 0.0) / tol.dimension_tol_pct, z) for c in measured
           if c.geometry.diag_dev_pct is not None]
    Pos = sum(pos) / len(pos) if pos else 1.0
    Dim = sum(dim) / len(dim) if dim else 1.0
    R = float(reg.reliability)
    raw = 100.0 * P * C * Pos * Dim * R

    if absent:
        grade, gate, cap = "REJECT", f"{len(absent)} component(s) missing", qcfg.reject_cap
    elif uncertain or reg.status is not RegStatus.RELIABLE:
        why = [f"{len(uncertain)} component(s) need review"] if uncertain else []
        if reg.status is not RegStatus.RELIABLE:
            why.append(f"registration {reg.status.value}")
        grade, gate, cap = "REVIEW", "; ".join(why), qcfg.review_cap
    elif warned:
        grade, gate, cap = "ACCEPT WITH DEVIATIONS", f"{len(warned)} geometric warning(s)", qcfg.deviation_cap
    else:
        grade, gate, cap = "ACCEPT", "all inspectable components verified within tolerance", 100.0
    return QualityIndex(round(min(raw, cap), 1), round(raw, 1), grade, gate,
                        {"presence": round(P, 4), "certainty": round(C, 4), "position": round(Pos, 4),
                         "dimension": round(Dim, 4), "registration": round(R, 4)},
                        counts, findings)
