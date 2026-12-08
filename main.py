"""InspectAI command-line entry point.

Examples
--------
    python main.py                       # every test case, every real image
    python main.py --case TestCase2      # one test case
    python main.py --case TestCase1 --image BG_00_TestImage.png
    python main.py --analyze-dataset     # dataset inspection report only
    python main.py --export-crops        # CAD component crops + components.csv
    python main.py --calibrate           # derive verification thresholds (calibration set only)
    python main.py --evaluate            # calibration + real held-out tracks (ground truth)
    python main.py --evaluate-suite      # synthetic-defect + stress tracks (held-out bases)

History / traceability (SQLite, history/inspectai.sqlite or $INSPECTAI_DB):
    python main.py --operator "J. Smith" --station LINE-2   # inspections are recorded by default
    python main.py --history-list | --history-pending | --history-defects
    python main.py --history-export INS-...               # full record + audit trail (JSON)
    python main.py --decide INS-... --decision APPROVED --actor "QA lead" --comment "..."
    python main.py --verify-audit                         # recompute every audit hash chain

Batch inspection (many photos of one assembly type):
    python main.py --batch photos_dir/ --case TestCase2 --workers 3 --operator "J. Smith"
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from src.config import DATASET_ROOT, OUTPUT_ROOT, InspectAIConfig
from src.data_loader import discover_dataset
from src.pipeline import InspectionPipeline
from src.report_generator import save_all, summary_text


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="InspectAI - CAD-to-Real Assembly Inspection")
    ap.add_argument("--dataset", type=Path, default=DATASET_ROOT)
    ap.add_argument("--out", type=Path, default=OUTPUT_ROOT)
    ap.add_argument("--case", help="test case name (e.g. TestCase1, TestCase2)")
    ap.add_argument("--image", help="real image filename within the test case")
    ap.add_argument("--work-scale", type=float, default=None, help="processing resolution (0.25-1.0)")
    ap.add_argument("--analyze-dataset", action="store_true", help="only write the dataset inspection report")
    ap.add_argument("--export-crops", action="store_true",
                    help="only export per-component CAD crops (outputs/crops)")
    ap.add_argument("--calibrate", action="store_true",
                    help="derive verification thresholds from the calibration set (outputs/calibration)")
    ap.add_argument("--evaluate", action="store_true", help="evaluate against evaluation/ground_truth.json")
    ap.add_argument("--evaluate-suite", action="store_true",
                    help="synthetic-defect and stress tracks built from the real held-out photos")
    ap.add_argument("--workers", type=int, default=None, help="parallel processes for --evaluate-suite")
    ap.add_argument("--operator", default="cli", help="operator name stored with each recorded inspection")
    ap.add_argument("--station", default=None, help="inspection station / line identifier")
    ap.add_argument("--no-history", action="store_true", help="do not record inspections in the history database")
    ap.add_argument("--history-list", action="store_true", help="list recorded inspections")
    ap.add_argument("--history-pending", action="store_true", help="list inspections awaiting manual approval")
    ap.add_argument("--history-defects", action="store_true", help="defect frequency per component")
    ap.add_argument("--history-export", metavar="INSPECTION_ID", help="print the full traceable record (JSON)")
    ap.add_argument("--decide", metavar="INSPECTION_ID", help="record a manual decision for an inspection")
    ap.add_argument("--decision", choices=["APPROVED", "REJECTED", "REOPENED", "COMMENT"])
    ap.add_argument("--actor", help="person recording the decision")
    ap.add_argument("--comment", help="reason for the decision (required)")
    ap.add_argument("--verify-audit", action="store_true", help="verify every audit hash chain")
    ap.add_argument("--batch", nargs="+", metavar="PATH", help="photos and/or folders to inspect against --case")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")

    if a.history_list or a.history_pending or a.history_defects or a.history_export or a.decide or a.verify_audit:
        from src.history import HistoryError, HistoryStore

        hs = HistoryStore()
        try:
            if a.decide:
                if not (a.decision and a.actor and a.comment):
                    print("--decide needs --decision, --actor and --comment", file=sys.stderr)
                    return 2
                e = hs.decide(a.decide, a.actor, a.decision, a.comment)
                print(f"{a.decision} recorded for {a.decide} (event {e['seq']}, hash {e['hash'][:12]}...)")
            if a.history_export:
                print(hs.export_report(a.history_export))
            rows = (hs.pending_approvals() if a.history_pending else hs.defect_frequency() if a.history_defects
                    else hs.list() if a.history_list else None)
            if rows is not None:
                print(hs.export_csv(rows) if rows else "(no records)")
            if a.verify_audit:
                problems = hs.verify_chain()
                print("audit chains intact" if not problems else json.dumps(problems, indent=2))
                return 0 if not problems else 1
        except HistoryError as e:
            print(f"history error: {e}", file=sys.stderr)
            return 2
        finally:
            hs.close()
        return 0

    if a.batch:
        from src.batch import collect_images, record_batch, run_batch, save_batch

        if not a.case:
            print("--batch needs --case (the assembly type / CAD reference)", file=sys.stderr)
            return 2
        imgs = collect_images(a.batch)
        b = run_batch(a.dataset, a.case, imgs, workers=a.workers, work_scale=a.work_scale,
                      progress=lambda k, n, it: print(f"[{k}/{n}] {it.name}: "
                                                      f"{it.summary()['grade']} ({it.seconds:.0f} s)"
                                                      + (f" ERROR {it.error}" if it.error else "")))
        if not a.no_history:
            from src.history import HistoryStore

            hs = HistoryStore()
            record_batch(b, hs, a.operator, a.station)
            hs.close()
        d = save_batch(b, a.out, a.dataset)
        print(json.dumps(b.aggregate(), indent=2))
        print(f"Batch outputs: {d}")
        return 1 if b.aggregate()["errors"] else 0

    if a.analyze_dataset:
        from src.dataset_analyzer import write_dataset_report

        paths = write_dataset_report(a.dataset, a.out)
        print("Dataset report written:", *[str(p) for p in paths.values()], sep="\n  ")
        return 0

    if a.export_crops:
        from src.cad_processor import export_component_crops

        pipe = InspectionPipeline()
        for name, tc in discover_dataset(a.dataset).items():
            files = export_component_crops(pipe.load_cad(tc), a.out / "crops")
            print(f"{name}: {len(files)} files -> {files[-1].parent}")
        return 0

    if a.calibrate:
        from src.calibration import run_calibration

        r = run_calibration(a.dataset, a.out, work_scale=a.work_scale)
        print("Derived parameters:", json.dumps(r["parameters"], indent=2))
        print("Current config defaults:", json.dumps(r["config_defaults"], indent=2))
        return 0

    if a.evaluate:
        from src.evaluation import run_evaluation

        report = run_evaluation(a.dataset, a.out, work_scale=a.work_scale)
        print(json.dumps(report["metrics"], indent=2))
        return 0

    if a.evaluate_suite:
        from src.evaluation_suite import run_suite

        report = run_suite(a.dataset, a.out, workers=a.workers, work_scale=a.work_scale)
        print(json.dumps({k: v["overall"] for k, v in report["tracks"].items()}, indent=2))
        if report["failures"]:
            print(f"{len(report['failures'])} suite job(s) FAILED - see outputs/reports/evaluation_suite.md",
                  file=sys.stderr)
            return 1
        return 0

    cfg = InspectAIConfig()
    if a.work_scale:
        cfg.preprocess.work_scale = a.work_scale
    cases = discover_dataset(a.dataset)
    if a.case:
        if a.case not in cases:
            print(f"Unknown test case {a.case!r}; available: {list(cases)}", file=sys.stderr)
            return 2
        cases = {a.case: cases[a.case]}
    pipe = InspectionPipeline(cfg)
    hs = None
    if not a.no_history:
        from src.history import HistoryStore

        hs = HistoryStore()
    for name, tc in cases.items():
        reals = tc.real_paths
        if a.image:
            reals = [p for p in reals if p.name == a.image]
            if not reals:
                print(f"{a.image!r} not found in {name}", file=sys.stderr)
                return 2
        for rp in reals:
            res = pipe.run(tc, rp)
            paths = save_all(pipe.load_cad(tc), res, a.out)
            print(summary_text(res))
            print("Outputs:", *[str(p) for p in paths.values()], sep="\n  ")
            if hs is not None:
                iid = hs.record(res, operator=a.operator, station=a.station, source="cli", image_path=rp)
                print(f"Recorded in history as {iid} (approval: {hs.approval(iid).state})")
            print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
