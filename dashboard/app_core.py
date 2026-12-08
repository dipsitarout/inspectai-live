"""Dashboard logic that does not depend on Streamlit (importable in tests)."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import InspectAIConfig, ToleranceConfig, VerificationConfig  # noqa: E402
from src.data_loader import discover_dataset  # noqa: E402
from src.geometric_inspection import inspect_geometry  # noqa: E402
from src.image_registration import RegStatus  # noqa: E402
from src.pipeline import ComponentResult, InspectionResult  # noqa: E402
from src.verification_engine import verify  # noqa: E402


def list_cases(dataset_root: str) -> dict[str, list[str]]:
    return {k: [p.name for p in tc.real_paths] for k, tc in discover_dataset(Path(dataset_root)).items()}


def load_case_preview(dataset_root: str, case: str) -> dict:
    tc = discover_dataset(Path(dataset_root))[case]
    return {
        "n_components": len(tc.components),
        "cad": tc.cad_path.name,
        "mask": tc.mask_path.name,
        "json": tc.json_path.name,
        "json_key": tc.json_mask_key,
        "reals": [p.name for p in tc.real_paths],
        "warnings": tc.warnings,
    }


def reverify(result: InspectionResult, vcfg: VerificationConfig, tcfg: ToleranceConfig,
             cfg: InspectAIConfig) -> InspectionResult:
    """Re-apply verification thresholds and tolerances to existing detections
    (no image processing is repeated), so threshold sliders respond instantly."""
    out = copy.copy(result)
    from src.metrology import PlaneMapper, load_calibration, measure_physical

    step = cfg.detection.size_scale_step  # resolution of the size measurement
    cal = load_calibration(result.test_case, result.real_file) if result.metrology.get("calibrated") else None
    mapper = PlaneMapper(cal) if cal is not None else None
    comps = []
    for cr in result.components:
        d = cr.detection
        v = verify(cr.component, d.evidence if d else None, result.registration, vcfg)
        g = inspect_geometry(d, v, tcfg, result.registration.work_scale, step,
                             result.registration.status is not RegStatus.FAILED)
        ph = measure_physical(cr.component.stencil, d, g, mapper, result.registration.work_scale, float(step),
                              tcfg.position_tol_mm, tcfg.dimension_tol_mm)
        comps.append(ComponentResult(cr.component, v, d, g, ph))
    out.components = comps
    c = copy.deepcopy(result.config)
    c["verification"] = vars(vcfg).copy()
    c["tolerance"] = vars(tcfg).copy()
    out.config = c
    return out


def load_json_report(path: Path) -> dict | None:
    """A generated report (evaluation / calibration) or None if not generated yet."""
    import json

    p = Path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def metrics_table(metrics: dict) -> "list[dict]":
    """{group: {metric: value}} -> rows for display (one row per group)."""
    return [{"group": g, **m} for g, m in metrics.items() if m]


def load_test_results(path: Path) -> dict | None:
    """Summarise a pytest JUnit XML file (``pytest --junitxml=...``).

    Returns None if the file does not exist. Counts are taken from the
    individual <testcase> elements, not re-typed anywhere.
    """
    import xml.etree.ElementTree as ET

    p = Path(path)
    if not p.exists():
        return None
    root = ET.parse(p).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    cases, failures = [], []
    for s in suites:
        for tc in s.iter("testcase"):
            outcome = "passed"
            for tag in ("failure", "error", "skipped"):
                el = tc.find(tag)
                if el is not None:
                    outcome = {"failure": "failed", "error": "error", "skipped": "skipped"}[tag]
                    msg = (el.get("message") or el.text or "").strip().splitlines()
                    failures.append({"test": f"{tc.get('classname')}::{tc.get('name')}", "outcome": outcome,
                                     "message": msg[0][:240] if msg else ""})
                    break
            cases.append(outcome)
    return {
        "total": len(cases),
        "passed": cases.count("passed"),
        "failed": cases.count("failed"),
        "skipped": cases.count("skipped"),
        "errors": cases.count("error"),
        "time_s": round(sum(float(s.get("time", 0) or 0) for s in suites), 1),
        "timestamp": suites[0].get("timestamp", "") if suites else "",
        "not_passed": failures,
        "file_mtime": p.stat().st_mtime,
    }
