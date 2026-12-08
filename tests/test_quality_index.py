from types import SimpleNamespace as NS

import pytest

from src.config import ToleranceConfig
from src.geometric_inspection import GeoStatus
from src.image_registration import RegStatus
from src.quality_index import QualityConfig, assembly_quality
from src.verification_engine import Reason, Status

TOL = ToleranceConfig(position_tol_px=40.0, dimension_tol_pct=10.0)


def part(i, status=Status.PRESENT, pos=5.0, dim=2.0, inspectable=True, reason=Reason.EVIDENCE_STRONG):
    measured = status is Status.PRESENT
    warn = measured and (pos > TOL.position_tol_px or dim > TOL.dimension_tol_pct)
    geo = NS(status=(GeoStatus.NOT_MEASURED if not measured else
                     GeoStatus.POSITION_WARNING if warn else GeoStatus.WITHIN_TOLERANCE),
             position_dev_px=pos if measured else None, diag_dev_pct=dim if measured else None)
    return NS(component=NS(stencil=i, name=f"part{i}", inspectable=inspectable),
              verdict=NS(status=status, reason=reason), geometry=geo)


def result(parts, reg=RegStatus.RELIABLE, rel=1.0):
    return NS(components=parts, registration=NS(status=reg, reliability=rel))


def test_all_good_is_accept_100():
    q = assembly_quality(result([part(i) for i in range(10)]), TOL)
    assert q.grade == "ACCEPT" and q.aqi == 100.0 and not q.findings


def test_one_missing_part_among_many_is_always_reject_and_listed_first():
    parts = [part(i) for i in range(40)] + [part(99, Status.ABSENT, reason=Reason.EVIDENCE_WEAK)]
    q = assembly_quality(result(parts), TOL)
    assert q.aqi_raw > 95  # the raw aggregate alone would hide it ...
    assert q.grade == "REJECT" and q.aqi <= QualityConfig().reject_cap  # ... the gate does not
    assert q.critical and q.critical[0].stencil == 99 and q.findings[0].severity == "CRITICAL"


def test_uncertain_or_degraded_registration_is_review():
    q = assembly_quality(result([part(1), part(2, Status.UNCERTAIN, reason=Reason.BELOW_PEERS)]), TOL)
    assert q.grade == "REVIEW" and q.aqi <= QualityConfig().review_cap
    assert q.findings[0].severity == "MAJOR"
    q = assembly_quality(result([part(1)], RegStatus.DEGRADED, 0.5), TOL)
    assert q.grade == "REVIEW" and q.sub_indices["registration"] == 0.5


def test_failed_registration_is_not_assessable():
    q = assembly_quality(result([part(1)], RegStatus.FAILED, 0.1), TOL)
    assert q.grade == "NOT ASSESSABLE" and q.aqi is None


def test_geometric_deviation_lowers_score_gradually():
    base = assembly_quality(result([part(1), part(2)]), TOL)
    slight = assembly_quality(result([part(1), part(2, pos=44.0)]), TOL)  # 1.1x tolerance
    large = assembly_quality(result([part(1), part(2, pos=80.0)]), TOL)  # 2x tolerance
    assert base.aqi > slight.aqi > large.aqi
    assert slight.grade == large.grade == "ACCEPT WITH DEVIATIONS"
    assert large.sub_indices["position"] == pytest.approx(0.5)
    assert any(f.severity == "MINOR" and "position" in f.finding for f in large.findings)


def test_not_inspectable_parts_are_counted_not_scored():
    q = assembly_quality(result([part(1), part(2, Status.UNCERTAIN, inspectable=False)]), TOL)
    assert q.grade == "ACCEPT" and q.counts["not_inspectable"] == 1
