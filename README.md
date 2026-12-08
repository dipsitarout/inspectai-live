<div align="center">

# InspectAI

**CAD-to-real assembly inspection: is every part there, and is it where the drawing says it should be?**

[![Live demo](https://img.shields.io/badge/live%20demo-dipsitarout.github.io-1f5fa8?style=for-the-badge)](https://dipsitarout.github.io/inspectai-live/)
[![Full workstation](https://img.shields.io/badge/full%20workstation-streamlit.app-ff4b4b?style=for-the-badge)](https://inspectai-dipsitarout.streamlit.app/)

![Python](https://img.shields.io/badge/python-3.11-14273e)
![OpenCV](https://img.shields.io/badge/OpenCV-classical%20CV-14273e)
![Streamlit](https://img.shields.io/badge/dashboard-Streamlit-14273e)

</div>

InspectAI compares a photograph of a physical assembly with its CAD rendering, stencil mask and component list. For every expected part it answers:

- **PRESENT, MISSING or REVIEW**, with the reason and a confidence.
- **How far** the part is from its CAD position, and **how much** its size differs.
- **One grade** for the whole assembly, built so that a missing part can never hide behind a good average.

Everything is explainable, classical computer vision (OpenCV, NumPy, SciPy). No pretrained network is used and no result is hard-coded.

<p align="center"><a href="https://dipsitarout.github.io/inspectai-live/"><img src="docs/images/live_dashboard.png" alt="InspectAI live dashboard: settings on the left, quality grade and verdict on the right, photo with every part outlined" width="900"></a></p>

<p align="center"><sub><b>Live dashboard:</b> pick a photo and move the thresholds; verdicts, outlines and the grade update instantly. <a href="https://dipsitarout.github.io/inspectai-live/">Try it</a>.</sub></p>

---

## Contents

[What it does](#what-it-does) · [Results](#results) · [Architecture](#architecture) · [How a part is judged](#how-a-part-is-judged) · [Screens](#screens) · [Quick start](#quick-start) · [Project layout](#project-layout) · [Limitations](#limitations) · [Documentation](#documentation)

## What it does

| | |
|---|---|
| **Input** | CAD render (`FG_*.png`), stencil mask (`Mask_*.bmp`), component JSON, one or more photos (`BG_*.png`) |
| **Problem statement 1** | Find every CAD component in the photo; report PRESENT / ABSENT / UNCERTAIN per part, highlighted in both images |
| **Problem statement 2** | Measure position and size deviation against tolerances; design the production architecture ([`docs/architecture.md`](docs/architecture.md)) |
| **Output** | Per-part verdicts with reasons, deviations, the Assembly Quality Index, CSV / JSON / annotated images, a printable quality certificate |
| **Interfaces** | [Streamlit workstation](https://inspectai-dipsitarout.streamlit.app/) (8 pages, upload your own photos), [static live dashboard](https://dipsitarout.github.io/inspectai-live/), command line, Python API |
| **Traceability** | SQLite inspection history, manual approvals, hash-chained audit trail |
| **Scale** | Batch mode: 10–100 photos in parallel, one summary with recurring-defect heatmap |

## Results

All numbers come from the calibrated configuration. The calibration used only TestCase1 `BG_00.png` and synthetic edits of it. The four evaluation tracks are reported separately and never pooled.

### Real held-out photographs

| Photos | Parts | Missing parts | Caught (reported missing or sent to review) | Missing passed as present | False alarms |
|---|---:|---:|---:|---:|---:|
| TestCase1 (3 edited photos) | 42 | 3 | **3 / 3** | 0 | 0 |
| TestCase2 (independent photo) | 8 | 2 | **1 / 2** | 1 | 0 |
| **All** | **50** | **5** | **4 / 5** | **1** | **0** |

> TestCase1's held-out photos are edited copies of the calibration exposure. TestCase2 is the only independently photographed assembly. The ground-truth labels were set by the developer and await confirmation by the dataset owner.

### Synthetic defects and stress tests

Built only from the held-out photos. These are controlled tests of the decision logic, **not** photographs of real defective assemblies.

<p align="center"><img src="docs/images/chart_synthetic_defects.png" alt="Stacked bars per planted defect type: all 46 missing parts caught; empty holes, wrong-size parts and defaced heads often passed as present" width="820"></p>

<p align="center"><img src="docs/images/chart_stress.png" alt="Stacked bars per image condition: near-perfect under noise, colour cast and camera moves; blur and dark lighting cause review and some false missing reports" width="820"></p>

### Tests

**134 tests: 130 passed, 2 failed, 2 expected failures.** The two failures are acceptance tests for *"an empty bolt hole must never be reported present"*. They are kept failing on purpose: the fix needs a new cue, not looser thresholds or edited tests (see [Limitations](#limitations)).

## Architecture

### Inspection pipeline

```mermaid
flowchart LR
    subgraph CAD["CAD side (once per product)"]
        A["CAD render<br/>+ stencil mask<br/>+ component JSON"] --> B["Component extraction<br/>outline · size · visibility"]
    end
    subgraph PHOTO["Per photograph"]
        C["Photo"] --> D["Preprocessing<br/>illumination · CLAHE · edges"]
        D --> E["Registration<br/>chamfer + features<br/>+ per-panel refinement"]
        B --> E
        E --> F["Detection<br/>oriented outline search<br/>position · size · spin"]
        F --> G["Evidence<br/>edge support · completeness<br/>vs identical siblings"]
        G --> H{"Verification<br/>weakest stage decides"}
        H --> I["Geometry<br/>position & size deviation<br/>vs tolerances"]
        I --> J["Assembly Quality Index<br/>gate first, score second"]
    end
    J --> K[("History · audit trail")]
    J --> L["Reports · certificate<br/>dashboard · batch summary"]
```

### From prototype to production line

The production design has 14 layers, from camera acquisition to PLC integration; it is described in [`docs/architecture.md`](docs/architecture.md). Implemented parts are marked.

```mermaid
flowchart LR
    PLM[("PLM / CAD vault")] --> L1["CAD ingestion ✅"] --> L2["Geometry & projection ✅ 2D"]
    L14["PLC trigger ⏳"] --> L3["Camera acquisition ⏳"] --> L5["Preprocessing ✅"]
    L4["Camera calibration ◐ path built, no data"] --> L5
    L2 --> L6["Registration ✅"]
    L5 --> L6 --> L7["Detection ✅"] --> L10["Quality decision ✅ + AQI"]
    L7 --> L8["Measurement ✅ px · mm when calibrated"] --> L9["Tolerances ✅"] --> L10
    L10 --> L11[("Inspection DB ✅ SQLite · audit trail")] --> L12["Dashboards ✅"]
    L11 --> L13["MES / ERP ⏳"]
    L10 --> L14
```

<sub>✅ implemented · ◐ partially · ⏳ proposed</sub>

## How a part is judged

Each piece of evidence is mapped to a 0–1 stage score, and **the weakest stage sets the score**: one weak stage cannot be outvoted by strong ones.

```mermaid
flowchart TD
    S["Part expected by the CAD"] --> V{"Visible in<br/>this view?"}
    V -- no --> NI["NOT INSPECTABLE"]
    V -- yes --> R{"Registration<br/>reliable?"}
    R -- failed --> U1["REVIEW<br/>no absence verdict possible"]
    R -- ok --> SC{"Score = weakest of<br/>edge · contour · vs peers"}
    SC -- "≥ 0.60" --> P["PRESENT ✔"]
    SC -- "< 0.60" --> WS{"Clear outline at<br/>another size?"}
    WS -- yes --> U2["REVIEW<br/>wrong-size candidate"]
    WS -- no --> AB{"Every cue weak (≤ 0.35)<br/>and registration RELIABLE?"}
    AB -- yes --> M["MISSING ✖"]
    AB -- no --> U3["REVIEW<br/>below peers · occluded · ambiguous"]
```

**The assembly grade gates first and scores second.** Any missing part means REJECT (score capped at 40); any part in review means REVIEW (capped at 75); geometric warnings mean ACCEPT WITH DEVIATIONS (capped at 90). The score itself is `100 × presence × certainty × position × size × registration reliability`.

## Screens

| Inspection workstation (Streamlit) | Batch inspection |
|---|---|
| <img src="docs/images/workstation_overview.png" alt="Workstation overview page with quality index, findings and photo" width="440"> | <img src="docs/images/batch_inspection.png" alt="Batch inspection: grades, missing and review IDs, throughput for several photos" width="440"> |
| **Overview:** quality index, findings by severity, record to history, quality certificate | **Batch:** many photos in parallel, per-photo grade, recurring-defect heatmap on the CAD |

| History, approvals and audit trail |
|---|
| <img src="docs/images/history_approvals.png" alt="History page: recorded inspections, approval states, audit trail and per-component results" width="880"> |

## Quick start

**No install:** the full workstation runs online at **https://inspectai-dipsitarout.streamlit.app/** (free hosting: it sleeps when unused, so the first load can take a minute; history recorded there resets when the app restarts). The [live dashboard](https://dipsitarout.github.io/inspectai-live/) is instant but limited to the supplied photos.

To run locally: Requirements: Windows 10/11 and **Python 3.11** (64-bit). No GPU is needed.

```bat
run.bat                 :: first run creates .venv and installs requirements; workstation at http://localhost:8501
run.bat site            :: static live dashboard at http://localhost:8600
run.bat cli             :: inspect every photo of every test case
run.bat test            :: all tests (about 20 minutes), JUnit report in outputs/reports
```

More commands:

```bat
python main.py --case TestCase2                         :: one test case
python main.py --batch photos\ --case TestCase1         :: batch inspection with summary and heatmap
python main.py --evaluate                               :: calibration + real held-out tracks
python main.py --evaluate-suite                         :: synthetic-defect + stress tracks
python main.py --history-pending                        :: inspections awaiting manual approval
python main.py --decide INS-... --decision APPROVED --actor "QA lead" --comment "..."
python main.py --verify-audit                           :: recompute every audit hash chain
python tools/build_live_site.py                         :: rebuild the live dashboard (site/index.html)
```

One photo takes about 20–50 s on a laptop CPU at the default 50 % working resolution.

## Project layout

```
src/                 the engine
  image_registration.py   component_detector.py   component_analyzers.py
  verification_engine.py  geometric_inspection.py quality_index.py
  metrology.py  history.py  batch.py  certificate.py  calibration.py  evaluation*.py
dashboard/           Streamlit workstation (8 pages)
site/                static live dashboard: template, JS port of the decision layer, built index.html
tests/               unit + integration tests
docs/                methodology, architecture, limitations, history; images for this README
tools/               site builder, parity check, screenshots, README charts
evaluation/          ground_truth.json
AI_sample_CAD/       the supplied dataset (read-only)
outputs/             reports, overlays, crops, screenshots, calibration
```

## Limitations

The most important ones are stated plainly; the full list with numbers is in [`docs/limitations.md`](docs/limitations.md).

- **Empty holes close to head size can pass as present.** In TestCase2, empty bolt hole #30 is passed as PRESENT. Three outline-based checks for this were built and tested, but none separated holes from real heads on the calibration photo, so calibration switched them off. A fix needs a new cue, such as interior texture, or more real photos of empty holes.
- **Defaced heads and wrong-size parts are mostly passed** in the synthetic tests.
- **Blur and dark lighting** cause most of the false "missing" reports.
- **No millimetres on this dataset.** The metrology path exists, with uncertainty and ISO 14253-1 decisions, but the photos contain no measured reference.
- **Single 2D view:** about half of the CAD components are hidden and cannot be judged.
- **Small labelled set:** one calibration photo, four real held-out photos and one independent assembly.

## Documentation

| Document | Contents |
|---|---|
| [`docs/methodology.md`](docs/methodology.md) | Every stage with formulas, calibration rule, evaluation tracks, AQI, metrology |
| [`docs/architecture.md`](docs/architecture.md) | Production architecture (14 layers), scaling, deployment, failure handling |
| [`docs/limitations.md`](docs/limitations.md) | What does not work, with the measured numbers |
| [`docs/history.md`](docs/history.md) | Inspection history, approvals, audit trail, PostgreSQL migration path |
| [`DEVELOPMENT_STATUS.md`](DEVELOPMENT_STATUS.md) | Current state, test results, open items |
| [`outputs/reports/evaluation.md`](outputs/reports/evaluation.md) · [`evaluation_suite.md`](outputs/reports/evaluation_suite.md) | Full evaluation reports |
