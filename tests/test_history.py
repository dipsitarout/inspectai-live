"""Inspection history: append-only records, approvals, audit chain, analytics."""

import json

import cv2
import pytest

from src.config import InspectAIConfig
from src.data_loader import discover_test_case
from src.history import HistoryError, HistoryStore
from src.pipeline import InspectionPipeline
from tests.conftest import HEX, draw_scene


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Two real pipeline results on the synthetic case: all parts present, and washer_2 missing."""
    d = tmp_path_factory.mktemp("case")
    cad, lab = draw_scene(palette="cad")
    import numpy as np

    mask = np.zeros(lab.shape + (3,), np.uint8)
    mask[..., 2] = lab.astype(np.uint8)
    good, _ = draw_scene(palette="photo", shift=(6, 4), noise=6)
    bad, _ = draw_scene(palette="photo", shift=(6, 4), noise=6, missing=(4,))
    cv2.imwrite(str(d / "FG_00.png"), cad)
    cv2.imwrite(str(d / "BG_00.png"), good)
    cv2.imwrite(str(d / "Mask_00_00.bmp"), mask)
    comps = [{"NodeId": 0, "Name": "plate", "StencilValue": 1}, {"NodeId": 0, "Name": "washer_1", "StencilValue": 2},
             {"NodeId": 0, "Name": "hex bolt_1", "StencilValue": HEX}, {"NodeId": 0, "Name": "washer_2", "StencilValue": 4}]
    (d / "0000.json").write_text(json.dumps({"0000_00.bmp": comps}), encoding="utf-8")
    tc = discover_test_case(d)
    cfg = InspectAIConfig()
    cfg.preprocess.work_scale = 1.0
    pipe = InspectionPipeline(cfg)
    r_good = pipe.run(tc, tc.baseline_real)
    r_bad = pipe.run(tc, tc.baseline_real, real_image=bad, real_name="BG_00_missing.png")
    return r_good, r_bad, bad


@pytest.fixture
def store(tmp_path):
    s = HistoryStore(tmp_path / "h.sqlite")
    yield s
    s.close()


def test_record_and_read_back_with_traceability(store, runs):
    good, bad, bad_img = runs
    i1 = store.record(good, operator="alice", source="test", station="S1")
    i2 = store.record(bad, operator="bob", source="test", image=bad_img)
    rows = store.list()
    assert {r["inspection_id"] for r in rows} == {i1, i2}
    rec = store.get(i2)
    assert rec["n_absent"] == bad.counts()["absent"] and rec["aqi_grade"] == "REJECT"
    assert rec["image_sha256"] and len(rec["config_sha256"]) == 64 and rec["engine_version"]
    assert {c["stencil"] for c in store.components(i2)} == {c.component.stencil for c in bad.components}
    assert store.schema_version == 1


def test_missing_part_requires_approval_and_decision_is_audited(store, runs):
    good, bad, _ = runs
    i_bad = store.record(bad, operator="bob", source="test")
    assert store.approval(i_bad).state == "PENDING"
    assert i_bad in {r["inspection_id"] for r in store.pending_approvals()}
    with pytest.raises(HistoryError):
        store.decide(i_bad, "carol", "REJECTED", "")  # comment required
    with pytest.raises(HistoryError):
        store.decide(i_bad, "", "REJECTED", "scrap")  # named person required
    store.decide(i_bad, "carol", "REJECTED", "washer_2 missing - send to rework")
    assert store.approval(i_bad).state == "REJECTED"
    with pytest.raises(HistoryError):
        store.decide(i_bad, "dave", "APPROVED", "changed my mind")  # must re-open first
    store.decide(i_bad, "dave", "REOPENED", "re-check after rework")
    assert store.approval(i_bad).state == "PENDING"
    assert [e["action"] for e in store.events(i_bad)] == ["RECORDED", "REJECTED", "REOPENED"]
    assert store.verify_chain() == []


def test_audit_chain_detects_tampering(store, runs):
    _, bad, _ = runs
    i = store.record(bad, operator="bob", source="test")
    store.decide(i, "carol", "APPROVED", "accepted under deviation permit 17")
    store.con.execute("UPDATE audit_events SET actor = 'mallory' WHERE inspection_id = ? AND seq = 2", (i,))
    store.con.commit()
    problems = store.verify_chain(i)
    assert problems and "altered" in problems[0]["problem"]


def test_defect_frequency_compare_and_exports(store, runs):
    good, bad, _ = runs
    ids = [store.record(r, operator="op", source="test") for r in (good, bad, bad)]
    freq = {r["stencil"]: r for r in store.defect_frequency()}
    assert freq[4]["n_inspections"] == 3 and freq[4]["n_absent"] == 2  # missing in both 'bad' runs
    assert any(r["stencil"] == 4 for r in store.recurring_defects(2))
    diff = {r["stencil"]: r for r in store.compare(ids[0], ids[1])}
    assert diff[4]["changed"] and diff[4]["status_a"] == "PRESENT" and diff[4]["status_b"] == "ABSENT"
    exp = json.loads(store.export_report(ids[1]))
    assert exp["audit_trail"][0]["action"] == "RECORDED" and exp["audit_chain_problems"] == []
    assert store.export_csv(store.list()).count("\n") == 4  # header + 3 rows


def test_operator_is_mandatory(store, runs):
    with pytest.raises(HistoryError):
        store.record(runs[0], operator="", source="test")


def test_migrations_are_idempotent(tmp_path, runs):
    p = tmp_path / "x.sqlite"
    s = HistoryStore(p)
    s.record(runs[0], operator="op", source="test")
    s.close()
    s2 = HistoryStore(p)  # re-open: migrations not re-applied, data kept
    assert s2.schema_version == 1 and len(s2.list()) == 1
    s2.close()
