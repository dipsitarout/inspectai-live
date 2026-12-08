# InspectAI — Production Architecture (Problem Statement 2)

This document describes how the prototype in this repository would grow into a
production dimensional and positional inspection system. Every section marks
what is **implemented** (in `src/`, runnable today) and what is **proposed**.

> Measurement units. The prototype has no camera calibration, so every
> position or size it reports is in *registered image pixels* or *percent of the
> CAD size*. It never reports millimetres. Layer 4 (calibration) is what would
> make millimetre results possible.

## 1. Questions the system must answer

| Question | Prototype (implemented) | Production (proposed) |
|---|---|---|
| Is each component present? | PRESENT / ABSENT / UNCERTAIN per component, from measured evidence (`verification_engine.py`) | Same decision logic, using calibrated multi-view evidence |
| Is it positioned correctly? | 2D position deviation `E_p` in registered px against a px tolerance (`geometric_inspection.py`) | 3D pose deviation in mm against the drawing's position tolerance |
| Do dimensions match CAD? | Relative size deviation `E_d` (%) from the best-fitting scale | Calibrated feature dimensions (mm) from edge sub-pixel fits |
| Any geometric deviation? | Rotation offset and scale per component; residual after global registration | Full pose (6-DoF) plus form deviation (flatness and roundness from profiles) |
| Tolerance violated? | `WITHIN_TOLERANCE` / `POSITION_DEVIATION` / `DIMENSION_DEVIATION` / `NOT_MEASURABLE` | Per-feature GD&T (position, profile, size) from PMI |

## 2. System diagram

The source is in [`architecture_diagram.mmd`](architecture_diagram.mmd); it is repeated here so it renders on GitHub.

```mermaid
flowchart LR
    subgraph ENG["Engineering systems"]
        PLM[("PLM / CAD vault<br/>STEP, JT, BOM")]
    end
    subgraph CADS["CAD side (offline, per product revision)"]
        L1["1 CAD ingestion<br/>[IMPL: stencil mask + JSON]"]
        L2["2 CAD geometry & projection<br/>[IMPL 2D / PROPOSED 3D]"]
    end
    subgraph CELL["Inspection cell (edge, per station)"]
        L3["3 Camera acquisition<br/>[PROPOSED]"]
        L4["4 Camera calibration<br/>[PROPOSED]"]
        L5["5 Image preprocessing<br/>[IMPL]"]
        L6["6 CAD-to-real registration<br/>[IMPL]"]
        L7["7 Detection & segmentation<br/>[IMPL]"]
        L8["8 Geometric measurement<br/>[IMPL px / PROPOSED mm]"]
        L9["9 Tolerance evaluation<br/>[IMPL basic]"]
        L10["10 Quality decision<br/>[IMPL]"]
    end
    subgraph PLANT["Plant / enterprise"]
        L11[("11 Inspection database<br/>[IMPL files / PROPOSED DB]")]
        L12["12 Reporting dashboard<br/>[IMPL Streamlit]"]
        L13["13 MES / ERP integration<br/>[PROPOSED]"]
        L14["14 PLC integration<br/>[PROPOSED]"]
    end
    PLM --> L1 --> L2
    L2 -- "expected components, tolerances" --> L6
    L2 --> L9
    L14 -- "trigger" --> L3
    L3 -- "raw frame" --> L5
    L4 -- "K, distortion, pose" --> L5
    L4 --> L8
    L5 --> L6
    L6 -- "homography / pose + reliability" --> L7
    L7 -- "evidence" --> L10
    L7 -- "placements" --> L8
    L8 -- "deviations" --> L9
    L9 --> L10
    L10 -- "OK / NOK / REVIEW" --> L14
    L10 --> L11 --> L12
    L11 --> L13
    L13 -- "order, serial, revision" --> L1
```

## 3. Layers

Each layer lists its inputs and outputs, then what is implemented, then what is proposed.

### Layer 1 — CAD ingestion
- **Inputs:** a CAD render (FG), a stencil mask (BMP), a component JSON (stencil to name). In production, also a STEP/JT assembly with BOM and PMI from the PLM.
- **Outputs:** a validated `CADModel` (components, label map, encoding report, orphans, data issues).
- **Implemented:** `data_loader.py`, which discovers files by role, validates the JSON (duplicate and malformed entries), reports a key/filename mismatch (TC2) and opens the data read-only. `mask_processor.py` detects the stencil encoding (R channel; packed fallback) and reports stencil values that appear in the mask but not in the JSON, and the reverse.
- **Proposed:** a revision-aware importer subscribed to PLM release events, plus a checksum-pinned CAD package per product revision, so every inspection references an exact CAD version.

### Layer 2 — CAD geometry and projection service
- **Inputs:** the CAD model and a camera pose (production).
- **Outputs:** per-component masks, contours, centroids, bounding boxes, shape descriptors, family and kind, and visibility (VISIBLE / FRINGE_ONLY / EMPTY).
- **Implemented:** 2D extraction from the supplied render (`extract_components`). Components covered only by anti-aliasing fringe are classed as *occluded in this view* rather than missing.
- **Proposed:** an offscreen renderer (for example, Open3D or a VTK/OCC headless renderer) that produces the label map, depth map and feature edges for each station camera's calibrated pose. This removes the need for a matching pre-rendered view and gives the 3D feature coordinates that Layer 8 needs for mm measurement.

### Layer 3 — Camera acquisition
- **Inputs:** a hardware trigger from the PLC (part in position).
- **Outputs:** a raw frame with timestamp, camera ID, exposure and a serial/trace ID.
- **Implemented:** none. The prototype reads image files, or images uploaded in the dashboard.
- **Proposed:** industrial GigE Vision or USB3 Vision cameras with fixed lenses and controlled (diffuse dome or ring) lighting. Use the GenICam API, or Harvester (Python), with hardware triggering. Lighting control matters more than any algorithm here: most of the prototype's ambiguity comes from specular highlights on fasteners.

### Layer 4 — Camera calibration
- **Inputs:** checkerboard or ChArUco captures; a fixture pose reference.
- **Outputs:** intrinsics K, distortion coefficients, the camera-to-fixture extrinsics, and the mm/px scale at the inspection plane.
- **Implemented:** none, which is why the prototype refuses to report mm.
- **Proposed:** OpenCV `calibrateCamera` with ChArUco, plus a fixture-mounted reference target that is checked every shift. Drift beyond a threshold blocks the station (fail-safe).

### Layer 5 — Image preprocessing
- **Inputs:** a raw frame (plus calibration in production).
- **Outputs:** a `PreparedImage`: a downscaled working copy, an illumination-normalised gray image, CLAHE-enhanced L, gradient magnitude and orientation, Canny edges, and an edge distance transform.
- **Implemented:** `image_preprocessing.py`. Processing is non-destructive (the originals are kept) and the working resolution is selectable (0.35 / 0.5 / 0.75).
- **Proposed:** undistortion using Layer 4, and exposure bracketing or HDR for specular hardware.

### Layer 6 — CAD-to-real registration
- **Inputs:** the prepared CAD and real images, the CAD label map, and optional manual correspondences.
- **Outputs:** a homography (work and original px), a status (RELIABLE / DEGRADED / FAILED), a reliability score, the edge-alignment score, the reprojection error and per-surface refinements.
- **Implemented:** `image_registration.py` scores several candidates with a chance-corrected edge-alignment score and keeps the best:
  - SIFT with ratio test and RANSAC (homography and similarity)
  - an identity hypothesis
  - **chamfer edge registration**, which fits CAD label boundaries to the photo's edge distance transform using a multi-start similarity search, then Powell refinement, then a 4-corner homography polish
  - a manual 4-point fallback

  Per-panel piecewise refinement is kept only if it measurably improves alignment. A failed registration is reported as failed and disables all ABSENT verdicts.
- **Proposed:** with calibration, replace the homography with PnP pose estimation from CAD feature edges (render-and-compare refinement). A homography is only exact for a single plane.

### Layer 7 — Component detection and segmentation
- **Inputs:** the real image warped into the CAD frame, component masks, and the registration result.
- **Outputs:** per-component `Evidence`:
  - placement (offset, angle, scale)
  - oriented edge support
  - contour completeness
  - shape NCC
  - colour distinctiveness
  - texture contrast
  - family consistency
- **Implemented:** `component_detector.py` and `component_analyzers.py`. Each component's own CAD boundary is matched locally (oriented chamfer support, FFT template matching per orientation bin, scale 0.9–1.1, with a distance prior). Face-on hex hardware also gets a spin search. Hardware is matched by its outer silhouette only. No pretrained network is used.
- **Proposed:** a learned segmentation or keypoint model per component family (for example, a small U-Net or YOLO-seg), trained on synthetic renders from Layer 2 plus labelled line images. It would run *alongside* the geometric evidence, not replace it. The geometric evidence stays the explainable baseline and the safety net.

### Layer 8 — Geometric measurement engine
- **Inputs:** placements from Layer 7, the registration, and the CAD reference geometry.
- **Outputs:** position deviation `E_p = ‖c_detected − c_expected‖` and relative size deviation `E_d = |s_detected − s_expected| / s_expected`, each with a stated measurement resolution.
- **Implemented:** `geometric_inspection.py`. Units are registered original px and %. The resolution is reported (1/work_scale px for position; the 5% search step for size), so deviations smaller than the resolution are not over-interpreted.
- **Implemented (path, no data):** `metrology.py` converts deviations to mm when a reference calibration exists for the photo (`calibration/metrology/<case>/<image>.json`): a plane homography from ≥ 4 measured reference points or a two-point scale, optional camera intrinsics and undistortion, Monte-Carlo propagation of the reference-point uncertainty (expanded, k = 2) and no extrapolation outside the reference points. The supplied dataset has no reference measurements, so every output is `NOT_CALIBRATED` and stays in px / %.
- **Proposed:** sub-pixel edge fitting on calibrated, undistorted images, or triangulation from two cameras for out-of-plane parts.

### Layer 9 — Tolerance evaluation engine
- **Inputs:** measured deviations and tolerances.
- **Outputs:** a per-component geometric status.
- **Implemented:** global position (px) and dimension (%) tolerances, adjustable in the dashboard and in `ToleranceConfig`. Parts that cannot be measured (uncertain, absent, or with failed registration) are `NOT_MEASURABLE`, never "in tolerance".
- **Implemented (path, no data):** physical tolerances (`ToleranceConfig.position_tol_mm`, `dimension_tol_mm`) with ISO 14253-1 decisions (CONFORMS / DOES_NOT_CONFORM / INCONCLUSIVE when the uncertainty interval straddles the limit). They apply only when a metrology calibration exists.
- **Proposed:** per-feature tolerances taken from the CAD PMI (GD&T position, profile, size). Gauge R&R studies would establish the measurement uncertainty.

### Layer 10 — Quality decision engine
- **Inputs:** verdicts and tolerance results.
- **Outputs:** a per-component status, a reason and a measured confidence, plus an overall `PASS` / `FAIL` / `REVIEW` with completion %.
- **Implemented:** `verification_engine.py` and `pipeline.final_result`. Every verdict carries a reason code. UNCERTAIN is a first-class outcome routed to human review, never silently mapped to PASS. `quality_index.py` adds the Assembly Quality Index: a gate (any ABSENT → REJECT, any UNCERTAIN or unreliable registration → REVIEW, FAILED registration → NOT ASSESSABLE) followed by a capped score, so the aggregate can never hide a missing part.
- **Proposed:** a configurable decision policy per product (for example, a safety-critical fastener goes to FAIL on UNCERTAIN), and an operator review queue whose decisions are stored as new labelled data.

### Layer 11 — Inspection database
- **Inputs:** results, images and configuration.
- **Outputs:** a traceable record per inspected unit.
- **Implemented:** CSV (with a metadata header holding the configuration and registration), JSON and annotated PNGs in `outputs/`. `history.py` stores every recorded inspection in SQLite: append-only tables, per-component results, photo and configuration SHA-256 hashes, manual approvals and a hash-chained audit trail (see `docs/history.md`). The SQL is portable, with a documented (untested) PostgreSQL path.
- **Proposed:** PostgreSQL (results, configuration hash, CAD revision, model version, operator decisions) plus an S3-compatible object store for images, with a retention policy. Every record is reproducible from the stored config, CAD revision and image.

### Layer 12 — Reporting dashboard
- **Implemented:** a Streamlit app with eight pages: Overview (with AQI, recording and a quality certificate), Visual Inspection (including a CAD ↔ photo blend and a defect heatmap), Component Analysis, Geometric Inspection, Batch Inspection, Reports, History & approvals (records, approval workflow, recurring-defect heatmap, run comparison, audit-chain status) and About. It has live threshold and tolerance tuning, which re-verifies without re-running computer vision, and manual 4-point alignment.
- **Proposed:** a line-level SPC view (deviation trends, Cp/Cpk per feature), an operator review UI, and role-based access.

### Layer 13 — MES / ERP integration
- **Proposed:** a REST or OPC UA interface following the ISA-95 model:
  - **Inbound:** order, serial number, product revision (which selects the CAD package).
  - **Outbound:** the unit verdict, defect codes and report links.
  - **Asynchronous:** a message queue (MQTT or Kafka) so the cell keeps working when the MES is down, with store-and-forward.

### Layer 14 — Production-line PLC integration
- **Proposed:** OPC UA or Profinet/EtherNet-IP digital I/O.
  - **Inputs:** part-in-position trigger, serial number.
  - **Outputs:** OK / NOK / REVIEW plus a reject-gate signal, with a watchdog heartbeat.
  - Hard real-time actions stay in the PLC. The vision PC only reports verdicts within the cycle-time budget.

## 4. Data flow (one inspection)

1. The PLC raises *part in position* with a serial number. The MES supplies the product revision, which selects the CAD package (Layers 1–2, precomputed offline).
2. The camera captures the frame. Calibration undistorts it, and preprocessing produces the working representations.
3. Registration aligns the CAD view to the frame and reports its reliability. If registration fails, the unit goes to REVIEW with no ABSENT verdicts.
4. Each expected component is searched locally around its registered location, and its evidence is measured.
5. The measurement engine computes `E_p` and `E_d`. The tolerance engine compares them with the per-feature tolerances.
6. The decision engine combines evidence and tolerance results into a status for each component and for the unit, then sends OK / NOK / REVIEW to the PLC.
7. Results and images are written to the database and object store, then published to the MES and the dashboard.

## 5. Scaling to many cameras and lines

- **One edge worker per camera.** Stateless worker processes hold the precomputed CAD package in memory. Throughput scales with workers; the CAD side is computed once per revision, not once per image.
- **Precomputation.** CAD boundaries, orientation bins and FFT templates depend only on the CAD and camera pose, so they can be cached per (revision, camera). In the prototype, CAD loading is cached per test case.
- **Latency budget.** The prototype takes about 20–27 s per photograph on a laptop CPU at work scale 0.5, mostly in per-component searches. This is acceptable for an offline prototype but not for a line. The production path:
  - parallelise per component (the searches are independent)
  - move FFT matching to GPU (OpenCV CUDA or cuFFT)
  - shrink the registration search with the fixture prior from calibration (the pose is known to within a few mm)
- **Multi-line.** The central services (database, model registry, configuration service, dashboard) are shared, and each line has an edge cluster. Configuration and models are versioned and rolled out per line with a canary station.
- **Multi-view.** Components occluded in one view (FRINGE_ONLY here) are assigned to the camera that sees them. The unit verdict needs every component to be covered by at least one view.

## 6. Technology recommendations

| Concern | Prototype | Production recommendation |
|---|---|---|
| Language / CV | Python 3.11, OpenCV, NumPy, SciPy | The same. Hot loops in C++ or CUDA where profiling shows a need |
| CAD rendering | Pre-rendered image + stencil | Open3D / VTK offscreen with an OCC STEP import |
| Acquisition | Files | GenICam (Harvester), hardware trigger |
| API | none (library + CLI) | FastAPI service per edge node |
| Messaging | none | MQTT / Kafka with store-and-forward |
| Storage | CSV / JSON / PNG | PostgreSQL + S3-compatible object store |
| UI | Streamlit | Streamlit for engineering; a hardened web UI for operators |
| Deployment | `run.bat`, venv | Containers on industrial edge PCs; central orchestration |
| Monitoring | stage timings in the result | Prometheus / Grafana: latency, UNCERTAIN rate, registration reliability drift |

scikit-image and scikit-learn appeared in the suggested stack. They are not used, because nothing in the final pipeline needs them. `sklearn.covariance.MinCovDet` was tried for family consistency, but it took about 28 s per image, so a small NumPy C-step estimator replaced it (see `methodology.md`).

## 7. Deployment strategy

1. **Shadow mode.** The system runs alongside manual inspection and its verdicts are logged but not enforced. This collects labelled data and measures real precision and recall per component family.
2. **Assist mode.** NOK and REVIEW go to an operator. Thresholds are set from the shadow-mode data using a target miss rate, not tuned by eye.
3. **Gate mode.** Verdicts are enforced only for component families whose measured performance meets the acceptance criteria. Other families stay in assist mode.
4. **Change control.** Any change to the configuration, model or CAD revision is versioned, re-validated on a held-out regression set, and rolled out with a canary station.

## 8. Failure handling

| Failure | Detection | Response (prototype: implemented) | Production |
|---|---|---|---|
| CAD JSON / mask mismatch | Orphan and empty-stencil checks | Reported as CAD-data issues; those components are UNCERTAIN (CAD_DATA_ISSUE) | Block release of the CAD package |
| Registration failure | Edge-alignment score below thresholds | Status FAILED / DEGRADED, no ABSENT verdicts, manual 4-point fallback in the dashboard | Unit goes to REVIEW; alarm if the rate rises (fixture or camera moved) |
| Component outside the frame | In-frame fraction | UNCERTAIN (OUT_OF_FRAME) | Coverage check at camera setup |
| Ambiguous evidence | Score between thresholds | UNCERTAIN (EVIDENCE_AMBIGUOUS) | Operator review; the label is stored for retraining |
| Occluded in this view | FRINGE_ONLY visibility | UNCERTAIN (NOT_VISIBLE_IN_VIEW), excluded from completion % | Assign the component to another camera |
| Bad input file | Loader validation | Raised as `DatasetError` with the file path; never swallowed | Frame rejected, re-trigger |
| Calibration drift | — | — | Reference-target check per shift blocks the station |
| Downstream outage | — | — | Store-and-forward queue; PLC watchdog drops to a safe state |

## 9. Implemented vs proposed (summary)

| Layer | Implemented in prototype | Proposed for production |
|---|---|---|
| 1 CAD ingestion | ✅ mask + JSON with validation | PLM-driven, revision pinned |
| 2 Projection | ✅ 2D from render | 3D render per calibrated camera pose |
| 3 Acquisition | ❌ (files / upload) | Industrial cameras + trigger |
| 4 Calibration | ◐ metrology path implemented and tested; no reference data in the dataset, so no mm | ChArUco + fixture reference |
| 5 Preprocessing | ✅ | + undistortion, HDR |
| 6 Registration | ✅ chamfer / feature / piecewise / manual | PnP pose with render-and-compare |
| 7 Detection | ✅ geometric evidence, no learned model | + learned segmentation per family |
| 8 Measurement | ✅ px and %; mm with uncertainty when calibrated | sub-pixel, multi-view |
| 9 Tolerances | ✅ global px / %; mm with ISO 14253-1 decisions when calibrated | Per-feature GD&T from PMI |
| 10 Decision | ✅ three-state + overall + AQI gate and grade | Per-product policy |
| 11 Database | ✅ files + SQLite history, approvals, hash-chained audit trail | PostgreSQL + object store |
| 12 Dashboard | ✅ Streamlit, 8 pages incl. batch, history, approvals, certificates | + SPC, role-based access |
| 13 MES/ERP | ❌ | REST / OPC UA, ISA-95 |
| 14 PLC | ❌ | OPC UA / Profinet I/O |

## 10. Future improvements

- **Learned detectors trained on synthetic data.** Layer 2 renders give unlimited, perfectly labelled training images (domain randomisation of lighting and material), which addresses the prototype's main weakness: defaced or partly painted parts that still have a plausible silhouette (see `limitations.md`).
- **Photometric cues under controlled lighting.** With fixed lighting, the appearance of each part becomes stable enough for per-family appearance models. On the supplied photos it is not stable (the measured cue distributions overlap).
- **Active learning.** Operator decisions on UNCERTAIN cases feed back as labels.
- **Reference calibration data.** The metrology path (uncertainty, ISO 14253-1 decisions) is implemented but has no input in this dataset; photographing the assembly with a measured reference (ChArUco or gauge blocks) would enable mm reporting.
