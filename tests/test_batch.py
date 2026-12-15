from pathlib import Path

import pytest

from src.batch import MAX_BATCH, Batch, BatchItem, collect_images, run_batch


def test_collect_images_rejects_non_images_and_oversized_batches(tmp_path):
    (tmp_path / "a.png").write_bytes(b"x")
    (tmp_path / "notes.txt").write_text("x")
    assert [p.name for p in collect_images([tmp_path])] == ["a.png"]
    with pytest.raises(ValueError):
        collect_images([tmp_path / "notes.txt"])
    with pytest.raises(ValueError):
        collect_images([])
    for i in range(MAX_BATCH):
        (tmp_path / f"p{i:03d}.png").write_bytes(b"x")
    with pytest.raises(ValueError):
        collect_images([tmp_path])


def test_unreadable_photo_is_an_error_row_not_dropped(tmp_path):
    bad = tmp_path / "broken.png"
    bad.write_bytes(b"not an image")
    b = run_batch(Path("AI_sample_CAD"), "TestCase1", [bad], workers=1)
    assert len(b.items) == 1 and b.items[0].result is None and "decode" in b.items[0].error.lower()
    agg = b.aggregate()
    assert agg["photos"] == 1 and agg["errors"] == 1 and agg["inspected"] == 0 and agg["mean_aqi"] is None
    assert b.rows()[0]["grade"] == "ERROR"


def test_aggregate_counts_errors_separately():
    b = Batch("B", "TestCase1", [BatchItem("x.png", "x.png", error="boom"), BatchItem("y.png", "y.png", error="e")],
              wall_s=10.0)
    a = b.aggregate()
    assert a["errors"] == 2 and a["grades"] == {"ERROR": 2} and a["throughput_photos_per_min"] == 12.0
    assert b.component_frequency() == []


def test_in_process_batch_uses_the_requested_work_scale_every_time(tmp_path, monkeypatch):
    """Regression: a second in-process batch at another resolution must not reuse the first engine."""
    import src.batch as batch
    import src.pipeline as pipeline

    scales = []

    class FakePipe:
        def __init__(self, cfg):
            scales.append(cfg.preprocess.work_scale)

        def run(self, *a, **k):
            raise RuntimeError("stop after engine construction")

    monkeypatch.setattr(pipeline, "InspectionPipeline", FakePipe)
    img = tmp_path / "x.png"
    img.write_bytes(b"x")
    for ws in (0.35, 0.5):
        b = run_batch(Path("AI_sample_CAD"), "TestCase1", [img], workers=1, work_scale=ws)
        assert b.items[0].error  # the failure is reported, not hidden
    assert scales == [0.35, 0.5]
    assert batch._W == {}  # engine released after the batch


def test_batch_can_reuse_an_existing_engine(tmp_path):
    """Hosted mode passes the app's engine; it must be used in-process and released afterwards."""
    import src.batch as batch

    class Cfg:
        class preprocess:
            work_scale = 0.35

    class Pipe:
        cfg = Cfg()
        calls = 0

        def run(self, *a, **k):
            Pipe.calls += 1
            raise RuntimeError("engine reached")

    good = tmp_path / "ok.png"
    import cv2
    import numpy as np
    cv2.imwrite(str(good), np.zeros((8, 8, 3), np.uint8))
    b = run_batch(Path("AI_sample_CAD"), "TestCase1", [good, good], workers=4, pipeline=Pipe())
    assert b.workers == 1 and Pipe.calls == 2 and all("engine reached" in it.error for it in b.items)
    assert batch._W == {}
