# InspectAI — Intelligent CAD-to-Real Assembly Inspection

InspectAI compares an assembly's CAD rendering and component mask with a
photograph of the physical assembly. For every component it reports
**PRESENT / ABSENT / UNCERTAIN**, with a reason and a measured confidence. It also
reports how far each part sits from its CAD position and how its size compares.
Results are shown in a Streamlit dashboard and exported as CSV, JSON and annotated images.

Everything is classical, explainable computer vision (OpenCV, NumPy, SciPy).
No pretrained network is used, and no status is hard-coded.

---

## 1. Project overview

| | |
|---|---|
| Input | CAD render (`FG_*.png`), stencil mask (`Mask_*.bmp`), component JSON, one or more photos (`BG_*.png`) |
| Output | Per-component status + reason + confidence, position and size deviation, family counts, overall PASS / FAIL / REVIEW, CSV / JSON / PNG reports |
| Interface | Streamlit dashboard (6 pages), command line, Python API |
| Results on the supplied data | See [§12](#12-evaluation-methodology) and `outputs/reports/evaluation.md` |

## 2. Problem statement

**Problem Statement 1.** Use the CAD image, the photo, the mask and the JSON to extract the components, decide which are present or missing in the photo, highlight them in both images, and report results per component.

**Problem Statement 2.** Design an architecture that also determines position, dimension and geometric deviations and tolerance violations, and implement a practical 2D extension.
- The 2D extension is implemented in `src/geometric_inspection.py`.
- The production architecture is in [`docs/architecture.md`](docs/architecture.md), with its diagram in [`docs/architecture_diagram.mmd`](docs/architecture_diagram.mmd).

## 3. Features

- **CAD extraction.** Stencil decoding with encoding detection. Visibility classes: visible, *occluded in this view*, and *no pixels* (CAD-data issue). Families and part kinds. Shape descriptors.
- **Registration.** Chamfer edge alignment, SIFT/RANSAC and identity candidates, all scored identically. Piecewise per-panel refinement. Manual 4-point fallback. Statuses RELIABLE / DEGRADED / FAILED.
- **Detection.** An oriented edge search for each component's outline, with a spin search for hex heads.
- **Verification.** Non-compensatory geometric evidence plus comparison with identical parts in the same photo. ABSENT is never declared when registration is unreliable.
- **Counting** by family: expected, detected, missing and uncertain.
- **2D geometric inspection.** Position deviation in px and relative size deviation in %, with stated resolution and configurable tolerances.
- **Fixed colour scheme:** green = present, red = absent, orange = uncertain, blue = CAD, yellow = warning.
- **Dashboard.** Live threshold and tolerance tuning (no CV re-run needed), zoomable images, downloads.
- **Reports.** CSV with a metadata header, JSON, annotated PNGs.
- **Evaluation** against verified labels plus synthetic removals, including precision, recall and false-positive rate.
- **Unit and integration tests.**

## 4. Dataset structure

```
AI_sample_CAD/                 (= TestCase1; sub-folders are further test cases)
├── FG_00.png                  CAD rendering
├── Mask_00_00.bmp             stencil mask (stencil value in the R channel)
├── 0000.json                  {"Mask_00_00.bmp": [{"NodeId", "Name", "StencilValue"}, ...]}
├── BG_00.png                  photograph (baseline)
├── BG_00_TestImage.png        edited photograph variants
├── BG_00_TestImage2.png
├── BG_00_TestImage3.png
└── TestCase2/
    ├── FG_00.png, Mask_00_00.bmp, 0000.json, BG_00.png
```

File roles are inferred from the file names. The dataset is opened read-only and never modified.
`python main.py --analyze-dataset` writes a full report to `outputs/reports/dataset_inspection.md`. It covers:

- the mask encoding
- the 3 TestCase1 components with no mask pixels
- the TestCase2 JSON key that does not match the mask filename
- which components are occluded in this view
- how each edited photo differs from the baseline

## 5. Architecture

```
src/
  config.py              all tunable parameters (dataclasses)
  data_loader.py         discovery, JSON validation, read-only cached image loading
  mask_processor.py      stencil decoding, component extraction, visibility, families
  image_preprocessing.py illumination normalisation, CLAHE, denoise, edges, distance transform
  image_registration.py  chamfer / feature / identity / manual registration + scoring
  component_analyzers.py oriented edge search and evidence cues
  component_detector.py  per-component detection, outline exclusion, peer references
  verification_engine.py PRESENT / ABSENT / UNCERTAIN decision
  geometric_inspection.py position / size deviation and tolerances
  pipeline.py            orchestration, results, counts, overall status
  visualization.py       overlays and highlights
  report_generator.py    CSV / JSON / PNG reports
  dataset_analyzer.py    dataset investigation report
  cad_processor.py       component crop export
  evaluation.py          ground-truth scoring and synthetic removals
dashboard/               Streamlit app (app.py, app_core.py, components/)
tests/                   unit + integration tests
docs/                    architecture, methodology, limitations, diagram
evaluation/              ground_truth.json
tools/                   capture_screenshots.py (developer tool)
outputs/                 reports/, overlays/, crops/, screenshots/
```

The pipeline runs in this order:
1. Load the CAD side once per test case and cache it.
2. Preprocess the photo.
3. Register the CAD to the photo.
4. Warp the photo into the CAD frame.
5. Detect each component.
6. Compare each part with its identical siblings.
7. Verify.
8. Run the geometric checks.
9. Count, report and visualise.

The production-scale design (14 layers, from camera acquisition to PLC integration) is described in [`docs/architecture.md`](docs/architecture.md).

## 6. Computer vision methodology

See [`docs/methodology.md`](docs/methodology.md) for formulas and parameters. In short:

1. **Registration.** Domains differ (painted CAD vs photo), so local features mostly fail. The CAD label boundaries are instead aligned to the photo's edges by minimising chamfer distance: a multi-start similarity search, then Powell refinement, then a homography polish. Each candidate gets a chance-corrected edge-alignment score.
2. **Detection.** Each component's outline is searched near its registered location. Only real edges with a *matching orientation* count. The search is computed exactly by FFT correlation per orientation bin and corrected for chance.
3. **Evidence.** Outline support and angular completeness, plus both relative to identical parts in the same photo. A weakness in one cannot be compensated by the others.

## 7. Installation

Requirements: Windows 10/11 and **Python 3.11** (64-bit). No GPU is needed.

```bat
cd C:\path\to\InspectAI
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 8. Windows setup

`run.bat` does everything on first use. It creates `.venv`, installs the requirements, then starts the dashboard:

```bat
run.bat                 :: dashboard at http://localhost:8501
run.bat cli             :: inspect every photo of every test case (main.py)
run.bat cli --evaluate  :: evaluation against ground truth
run.bat test            :: all tests
```

The dashboard theme is set in `.streamlit/config.toml`. To use a different dataset, put it in `AI_sample_CAD\` using the layout above, or pass `--dataset`.

## 9. How to run

```bat
:: Dashboard
.venv\Scripts\python.exe -m streamlit run dashboard\app.py

:: Command line
.venv\Scripts\python.exe main.py                                          :: all cases, all photos
.venv\Scripts\python.exe main.py --case TestCase1 --image BG_00_TestImage.png
.venv\Scripts\python.exe main.py --case TestCase2 --work-scale 0.75       :: higher resolution
.venv\Scripts\python.exe main.py --analyze-dataset                         :: dataset report
.venv\Scripts\python.exe main.py --export-crops                            :: CAD component crops
.venv\Scripts\python.exe main.py --evaluate                                :: metrics

:: Tests
.venv\Scripts\python.exe -m pytest -m "not integration"   :: unit tests (~35 s)
.venv\Scripts\python.exe -m pytest -m integration         :: on the supplied dataset (~3 min)
```

Outputs:
- `outputs/reports/<case>_<image>_components.csv`, `_report.json`, `_summary.txt`
- `outputs/overlays/<case>_<image>_*.jpg` (annotated CAD/photo, missing, deviation, registration, side by side)
- `outputs/reports/evaluation.{md,json}`
- `outputs/crops/`

A photo takes about 15–27 s at the default work scale of 0.5 and peaks at about 1.3 GB of RAM.

## 10. Dashboard walkthrough

The sidebar holds:
- page navigation
- test case and photograph
- processing resolution
- verification thresholds
- position and size tolerances
- manual 4-point alignment

Threshold and tolerance changes re-verify instantly; the CV is not re-run.

| Page | Contents |
|---|---|
| **Overview** | KPI cards (present / absent / uncertain / not inspectable / completion), overall verdict, registration status, status donut, family counts, timings |
| **Visual Inspection** | CAD vs photo side by side with coloured outlines, missing-component view, registration overlay, zoomable images |
| **Component Analysis** | Sortable per-component table; select a part to see its badge, reason, score, normalised evidence, raw cues and highlights in both images |
| **Geometric Inspection** | CAD vs detected positions (deviation vectors), position and size deviation bars against tolerances, deviation overlay |
| **Reports** | CSV / JSON / PNG downloads, summary text, configuration used |
| **About / Architecture** | Method summary, PS2 architecture and diagram, limitations |

Screenshots of both test cases are in `outputs/screenshots/`.

## 11. Detection methodology

| Situation | Result |
|---|---|
| Component has no mask pixels | UNCERTAIN — *CAD-data issue* |
| Only anti-aliasing fragments in mask | UNCERTAIN — *not visible in this view* (excluded from completion %) |
| Registration FAILED / part outside photo | UNCERTAIN — no absence verdict possible |
| Evidence score S ≥ 0.60 | PRESENT, confidence = S × registration reliability |
| S ≤ 0.35 and registration RELIABLE | ABSENT, confidence = (1 − S) × reliability |
| otherwise | UNCERTAIN — sent to review |

`S = min(G_abs, G_rel)`, where:
- `G_abs` is the geometric mean of normalised outline edge support and angular completeness.
- `G_rel` is the same quantity relative to the median of identical parts in the same photo.

Panels are verified in place. Hardware is matched by its outer silhouette. Outline stretches on the assembly's outer edge are ignored, because that edge is there whether or not the part is.

## 12. Evaluation methodology

`python main.py --evaluate` scores two labelled sets, with ABSENT as the positive class:

1. **The 5 supplied photographs.** Labels are in `evaluation/ground_truth.json`, established by inspection. The method is recorded in the file, and the labels must be confirmed by the dataset owner.
2. **Synthetic removals.** Every washer and bolt stack verified present on a baseline photo is erased in turn and filled seamlessly. Ground truth is known by construction.

Results of the latest run, copied from `outputs/reports/evaluation.md`:

| Set | Parts | Missing | Detected ABSENT | Flagged (ABSENT or UNCERTAIN) | False alarms | Present → PRESENT |
|---|---|---|---|---|---|---|
| Supplied photographs | 64 | 5 | 3 (recall 0.60) | 5 (1.00) | 0 | 59 / 59 |
| Synthetic removals | 110 | 14 | 14 (1.00) | 14 (1.00) | 0 | 94 / 96 |

The two missing parts that are UNCERTAIN, not ABSENT, are:
- the scribbled bolt head in `BG_00_TestImage3.png`
- one empty bolt hole in TestCase2

Both are sent for review rather than passed. **The thresholds were chosen on this same small set (there is no held-out data), so these numbers describe this dataset only. They are not a general accuracy claim.**

## 13. Limitations

See [`docs/limitations.md`](docs/limitations.md). The main ones:
- Single 2D view, so many components are hidden.
- No calibration, so no millimetres.
- Real TestCase2 bolt heads are larger than CAD.
- Appearance is not used in the decision.
- The ground truth and thresholds come from a small set.

## 14. Future enhancements

- **Camera calibration** for mm measurements, and per-feature GD&T tolerances from CAD PMI.
- **Multi-view inspection**, so every component is visible to some camera.
- **A learned per-family detector** trained on synthetic CAD renders, alongside the geometric evidence.
- **Pose estimation** (PnP / render-and-compare) instead of homographies.
- **An operator review queue** whose decisions become training labels.
- **A FastAPI service, a database, and MES/PLC integration**, as described in `docs/architecture.md`.
