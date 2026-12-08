# InspectAI — Computer-Vision Methodology

This document explains how every number in an InspectAI report is produced.
The code in `src/` is the reference; module names are given in brackets.

No pretrained neural network is used anywhere. Every decision comes from explicit
geometric measurements that can be inspected in the dashboard
(Component Analysis → *Raw evidence*).

## 1. Inputs and what the dataset implies

Each test case contains the following files:

- **`FG_*.png`**: a rendered CAD view.
- **`Mask_*.bmp`**: a stencil mask in the same view. Each pixel's value identifies a component; the value is carried in the **R channel** (G and B are 0).
- **`*.json`**: maps stencil values to component names.
- **`BG_*.png`**: physical photographs.

`python main.py --analyze-dataset` writes the full investigation (`outputs/reports/dataset_inspection.md`). The facts that shaped the design:

- **TestCase1 mask:** stencils 29, 30 and 31 appear in the JSON but never in the mask. They are reported as **CAD-data issues**, not as missing parts.
- **Many JSON components are occluded in this single view.** They exist in the mask only as anti-aliasing fragments, for example nuts behind panels. They are classed `FRINGE_ONLY` (*not visible in this view*) and cannot be judged from this image.
- **TestCase2 JSON key** (`0000_00.bmp`) does not match the mask filename. The mismatch is reported and the file is still used.
- **The photo and the CAD render are close but not aligned.** Silhouette edge support with no transform is near chance, so registration is required.
- **Domains differ.** Painted CAD and a real photo share almost no local texture, so feature matching (SIFT) produces too few correct matches (fewer than 10 inliers). Edges are the shared signal.

## 2. CAD component extraction [`mask_processor.py`]

1. **Encoding detection.** The decoder looks at which channels carry data and falls back to a packed `R + 256G + 65536B` encoding.
2. **Per-stencil connected components.** A region counts as solid if it covers at least 1.5×10⁻⁴ of the image area. A component is `VISIBLE` if its largest region is solid and holds at least 50% of its pixels, `FRINGE_ONLY` if only fragments remain, and `EMPTY` if it has no pixels.
3. **Descriptors.** For visible components: bounding box, centroid, aspect ratio, circularity, solidity, extent and Hu moments.
4. **Family and kind.** The family name strips the instance suffix (`large_washer_3` → `large_washer`; `…_BRep_1.019` → base name). The kind (washer, hex fastener, panel or generic) comes from the name, with a shape fallback.

Only the bounding-box crop of each mask is stored, which keeps memory to about 0.5 GB per run.

## 3. Preprocessing [`image_preprocessing.py`]

- Work on a copy downscaled by `work_scale` (default 0.5; 0.35 or 0.75 selectable). Originals are never modified.
- Illumination normalisation (division by a σ=40 Gaussian background), CLAHE on Lab L (clip 2.0, 8×8 tiles), and a bilateral denoise.
- Canny edges (40/110), gradient orientation, and the Euclidean distance transform to the nearest edge.

## 4. Registration [`image_registration.py`]

Several candidate transforms are generated and **each is scored the same way**. The score is the chance-corrected share of CAD label-boundary points (sampled, up to 5000) that fall within 3 px of a real edge:

```
score = (raw − chance) / (1 − chance)
```

`chance` is what the same points score after random shifts.

The candidates:

1. **SIFT** with a ratio test (0.75) and RANSAC, as a homography and as a similarity. A candidate is rejected if the scale or shape is implausible.
2. **Identity hypothesis.** The images have the same resolution; this is tested, not assumed.
3. **Chamfer edge model** (usually the winner):
   - a multi-start grid over rotation (±10°, 2.5° steps), scale (0.85–1.16) and translation, minimising the truncated mean distance from CAD boundaries to the real edges
   - Powell refinement in similarity space with a shrinking truncation (60 → 4 px)
   - a homography polish via 4 projected-corner offsets

   On synthetic perturbations up to 8° and 15% scale it recovers the transform to within 2–4 work px (unit-tested).
4. **Manual 4-point fallback** (dashboard).

| Status | Condition |
|---|---|
| **RELIABLE** | score ≥ 0.50 |
| **DEGRADED** | 0.30 ≤ score < 0.50 |
| **FAILED** | score < 0.30 |

`reliability` is a monotone map of the score. Each panel is then refined on its own surface, and the refinement is kept only if it improves that surface's score by more than 0.02.

## 5. Component detection [`component_detector.py`, `component_analyzers.py`]

The photo is warped into the CAD frame with H⁻¹. Each visible component is then analysed in a local patch.

**Boundary model**
- Panels use all of their label boundaries.
- Hardware uses its **outer silhouette** only. Inner edges (washer versus head) move when a head spins, so they would bias the position.
- Boundary pixels on the assembly's outer outline (a band around the convex hull of all panels) are dropped. A bolt end on the box edge shares that line with the box, and the line remains when the bolt is gone, so it is not evidence for the bolt. This applies only if at least 30% of the boundary remains.

**Local search (oriented chamfer support)**
- The real edges are split into 8 gradient-orientation bins. For each bin, a map marks the pixels within 2.5 px of an edge of that orientation or a neighbouring one.
- For every offset in a window (±0.6 × part diagonal, clamped to 12–80 px), every scale (0.90–1.10) and, for face-on hex heads, every spin angle (0–50°), the share of the boundary with a matching-orientation edge nearby is computed exactly by FFT correlation, then chance-corrected.
- A quadratic distance prior (weight 0.35) favours the CAD location. The search moves away only if support improves by at least 0.08.

**Measured cues at the chosen placement**

| Cue | Definition | Used in score |
|---|---|---|
| `edge_support` | chance-corrected share of boundary pixels with an orientation-matched real edge within 2.5 px | **yes** |
| `geometry` (completeness) | share of 36 angular sectors around the centre in which at least 50% of the outer boundary is supported | **yes** |
| `peer_edge_support`, `peer_geometry` | median of the two cues above over shape-compatible instances of the same family in the same photo (needs ≥ 2 peers) | **yes (relative)** |
| `shape_ncc` | Pearson correlation of blurred boundary map vs blurred edge map; 0 for textureless windows | reported |
| `distinctiveness` | Bhattacharyya distance of Lab histograms, part vs surrounding ring | reported |
| `texture` | edge density inside vs ring | reported |
| `family_consistency` | share of the part's Lab pixels inside a robust Gaussian (C-step MCD-like fit) of its peers' pooled pixels | reported |
| `largest_gap` | longest contiguous run of unsupported sectors, as a share of the boundary | occlusion reason only |
| `size_edge_support` | edge support at the separately measured size (§7) | optional size stage (disabled) |
| `inner_support` | best edge support of the part outline shrunk to 0.70–0.78× (clearance-hole size), concentric, hex fasteners only | optional inner stage (disabled) |
| `hexness` | hexagon support − round-outline support, both searched over size and spin (1.5 px tolerance) | optional shape stage (disabled; not computed by default) |

## 6. Verification [`verification_engine.py`]

Each cue is mapped linearly between a floor (0) and a reference (1): `n(v) = clip((v − floor)/(ref − floor), 0, 1)`. Every cue becomes one **consistency stage**, and the score is the minimum over the stages that apply:

| Stage | Score | Applies |
|---|---|---|
| edge | n(edge_support) | always |
| contour | n(completeness) | always |
| edge vs peers | n(edge_support / peer median) | ≥ 2 shape-compatible peers |
| contour vs peers | n(completeness / peer median) | ≥ 2 peers |
| size consistency | larger-is-worse map of the gain in edge support at the measured size over CAD size | only if calibration enables it — **disabled** |
| inner opening | larger-is-worse map of the support of the outline shrunk to clearance-hole size (0.70–0.78×) inside a hex part | only if calibration enables it — **disabled** |
| hexagon vs round | n(hexagon support − round-outline support) | only if enabled — **disabled** (failed calibration) |

```
S = min(stage scores)
```

Until 2026-12-06 the score was `min(G_abs, G_rel)` with `G = sqrt(n_edge · n_contour)`. The per-stage minimum is stricter: a geometric mean let a strong contour partly offset a weak edge stage. The evidence values themselves did not change.

**The decision is non-compensatory in both directions.**

| Condition | Verdict |
|---|---|
| Part `EMPTY` / `FRINGE_ONLY` | UNCERTAIN (CAD-data issue / not visible in this view) |
| Registration FAILED, or < 60 % of the part inside the photo | UNCERTAIN |
| S ≥ 0.60 (every stage strong) | **PRESENT**, confidence = S × reliability |
| Not PRESENT, but the size measurement (§7) finds a strong outline at a scale outside 0.9–1.1 | **UNCERTAIN**: *wrong-size candidate* (size reported) |
| max(n(edge_support), n(completeness)) ≤ 0.35 (every cue weak) and registration RELIABLE with reliability ≥ 0.6 | **ABSENT**, confidence = (1 − strongest cue) × reliability |
| otherwise | **UNCERTAIN**, with the reason taken from the limiting stage: *below peers*, *probable occlusion* (one contiguous unsupported arc holds ≥ 75 % of the unsupported boundary, which itself is ≥ 20 %), or *ambiguous evidence* |

**Why both directions.**
- **PRESENT.** One weak stage blocks PRESENT. Appearance cues overlap between present and missing parts here, because painted-over areas and empty holes share the panel colour.
- **ABSENT.** One strong cue blocks ABSENT. A half-occluded part has strong support on half its contour, and declaring it missing would be a false alarm. This is a unit test.

**Why peers.** Identical parts photographed together share lighting, blur and viewing angle. A part far below its siblings is suspect even when its absolute evidence looks plausible, for example a defaced head.

Appearance cues (NCC, colour distinctiveness, texture, family colour consistency) are reported, not decisive.

### Calibration [`calibration.py`, `python main.py --calibrate`]

**Data split.**
- **Calibration set:** TestCase1 `BG_00.png` plus synthetic whole-stack removals and synthetic empty openings (clearance holes at 0.62× and 0.70× head size, and a hole inside a boss) generated from it (§8). Labels are known by construction. The rows are saved to `calibration_rows.json`.
- **Held out:** TestCase1's three edited photographs and all of TestCase2 (an assembly never seen during calibration). The evaluation suite's synthetic tracks are built from these held-out photos only.

**Rule for the core cues.** It was fixed before any held-out result was looked at.
- `ref` = 10th percentile over present calibration parts.
- `floor` = maximum over absent calibration parts.
- For the two peer ratios, the stricter of the two is used (higher floor, lower ref).
- If a cue does not separate the classes (floor ≥ ref), calibration fails loudly rather than producing a threshold.
- The decision thresholds 0.60 / 0.35 on the normalised score are fixed a priori and are not fitted.

**Optional stages.** They are calibrated hierarchically, only on the negatives they must catch: synthetic empty openings (§8) that *pass* the four core stages. `ref` = 90th percentile over present parts, `floor` = minimum over those openings. If the openings do not lie beyond the present parts (floor ≤ ref), the stage is **disabled** and the reason is recorded. Disabling is not a failure of the run; it is the rule refusing a stage that would not work.

**Result** (`outputs/calibration/calibration.json`, stored in `VerificationConfig`):

| Cue | floor | ref |
|---|---|---|
| edge support | 0.357 | 0.531 |
| completeness | 0.500 | 0.750 |
| ratio to peers | 0.419 | 0.884 |
| size consistency | disabled: openings min 0.000 ≤ present p90 0.069 | |
| inner opening | disabled: openings min 0.640 ≤ present p90 0.878 | |
| hexagon vs round | disabled: openings max −0.0002 vs present p10 −0.105 (heads 22/23 look round in this photo) | |

8 of the 15 synthetic openings on the calibration photo pass the four core stages; with every optional stage disabled they are reported PRESENT (`calibration_fit`, *missing passed as present*). This is the method's main open weakness (`limitations.md`).

An integration test re-runs the calibration and checks that the configured values, including the disabled (None) stages, match the rule's output.

## 7. Geometric inspection — Problem Statement 2 [`geometric_inspection.py`]

For each PRESENT part (and each wrong-size candidate), the detected placement is mapped back through the registration into original-image pixels.

- **Position deviation** `E_p = ‖c_detected − c_expected‖` (px). Resolution is 1/work_scale px (2 px at the default).
- **Size.** The presence search is limited to ±10 %, because wider ranges let outlines drift onto unrelated edges. Once a part is located, its size is **measured separately** (`measure_scale`):
  - oriented support is evaluated over 0.70–1.40× the CAD size in 2.5 % steps
  - with a ±4 px re-centring around the detected position and around the CAD location
  - with no prior favouring the CAD size

  `E_d = |D_detected − D_CAD| / D_CAD` (%), where D is the bounding-box diagonal (width and height are also reported). Resolution is 2.5 %; deviations beyond about ±40 % cannot be measured.
- **Status:** `WITHIN_TOLERANCE`, `POSITION_WARNING` (E_p > 40 px by default), `DIMENSION_WARNING` (E_d > 10 %), `POSITION_AND_DIMENSION_WARNING`, or `NOT_MEASURED` (absent, uncertain, or failed registration).

Millimetre values are reported only when a reference calibration exists for the photo (§11). The supplied dataset has none, so every deviation is in registered px and %.

## 8. Evaluation [`evaluation.py`, `python main.py --evaluate`]

Outputs: `outputs/reports/evaluation.{md,json}`, `evaluation_components.csv`, `evaluation_geometry.csv`, `evaluation_images.csv`. The positive class is **ABSENT**.

| Metric | Definition |
|---|---|
| missing precision / recall / F1 | ABSENT predictions vs ABSENT labels; UNCERTAIN does not count as a detection |
| missing *flagged* recall | missing parts predicted ABSENT **or** UNCERTAIN, i.e. sent to a human |
| false-positive rate | present parts predicted ABSENT |
| present recall, uncertain rate, exact accuracy | as named |
| counting | per family and image: true vs predicted number of PRESENT parts (exact-match rate, MAE, images with all counts right) |
| test-case level | the overall verdict flags the assembly (FAIL or REVIEW) exactly when a part is missing |
| geometry | position error (px) and scale error (%) of known synthetic shifts and scalings; accuracy of the position and dimension warnings against the tolerances |

**Groups** (`evaluation.md`). These are never pooled across tracks:
- `calibration_fit`: TestCase1 `BG_00.png` plus synthetic removals and synthetic openings from it. Reported for transparency; it is not evidence of generalisation.
- `real_held_out_<case>` and `real_held_out_all`: the supplied photographs only.
- `geometry_<case>`: synthetic shifts and scalings.

**Evaluation suite** (`python main.py --evaluate-suite` → `evaluation_suite.{md,json}`, `evaluation_suite_components.csv`). Two further tracks are built from the real held-out photos only, and are reported separately:
- `synthetic_defects`: single and multiple missing stacks, empty clearance holes, holes in a boss, large openings (a known undetectable class), smaller (0.80×) and larger (1.25×) parts, defaced (scribbled) heads, shifted parts.
- `stress`: dark, bright, uneven and colour-cast lighting, Gaussian and motion blur, noise with JPEG compression, two viewpoint changes, camera roll and zoom, an assembly shift, a background swap, and partial occlusion.

Ground-truth classes in the suite are PRESENT, ABSENT, WRONG_SIZE, DEFACED, OCCLUDED and SHIFTED. Synthetic edits are **not equivalent** to independently photographed defective assemblies: they test the decision logic against controlled changes, not real-world variation.

**Independence.** TestCase1's held-out photos are edited copies of the calibration exposure; only TestCase2 is an independent photograph. The per-stage minimum score and the optional stages were designed after the held-out failures had been inspected, so held-out results are not fully independent evidence.

**Labelled data.**
1. **Supplied photographs** (5 images; `evaluation/ground_truth.json`). There are no shipped annotations, so the labels come from developer inspection (method recorded in the file) and must be confirmed by the dataset owner. TestCase2 was corrected on 2026-12-06: its two upper M8 bolts are missing.
2. **Synthetic removals.** On each baseline photo, every physical *stack* (washer + bolt head) verified present is erased in turn:
   - The erased region is the convex hull of the stack at its detected placement, grown by 30 % of its radius, never touching other parts.
   - It is filled by an exact harmonic (Laplace) interpolation of the surrounding surface plus noise at the surface's own high-frequency level.

   Earlier versions erased single parts or used a flat fill. Those left the neighbour's matching edge or a seam along the CAD contour, both of which bias the test, so they were replaced. Stacks on the assembly outline cannot be reconstructed in 2D and are listed as *not testable*.
3. **Synthetic geometry.** Each testable stack is cut out, its location filled as above, and the stack pasted back shifted by 20, 30 or 60 px (towards the assembly centre) and/or scaled by 0.85, 1.15 or 1.20. Errors are measured against the part's own baseline measurement. The true as-built deviations of the supplied photos are not annotated, so they cannot be scored.

## 9. Performance

On a laptop CPU at work scale 0.5, one photograph takes about 15–27 s; the dashboard shows the per-stage timing. Peak memory is about 1.3 GB.

## 10. Assembly Quality Index [`quality_index.py`]

The AQI summarises one photograph on a 0–100 scale **without replacing the component findings**, which are always listed with it (CRITICAL = missing, MAJOR = needs review, MINOR = geometric warning).

**Decision first, score second.** The grade comes from hard gates; the score is then capped so that it can never look better than the grade.

| Gate (first that applies) | Grade | AQI |
|---|---|---|
| registration FAILED, or no inspectable part | NOT ASSESSABLE | none |
| any ABSENT part | REJECT | ≤ 40 |
| any UNCERTAIN part, or registration not RELIABLE | REVIEW | ≤ 75 |
| any geometric warning | ACCEPT WITH DEVIATIONS | ≤ 90 |
| otherwise | ACCEPT | ≤ 100 |

```
AQI_raw = 100 · P · C · Pos · Dim · R
P   = 1 − absent / n               C   = 1 − uncertain / n      (n = inspectable parts)
Pos = mean g(E_p / position_tol)   Dim = mean g(E_d / dimension_tol)   (measured parts)
R   = registration reliability
g(r) = 1 for r ≤ 1, falling linearly to 0 at r = 2
```

The product is non-compensatory: a perfect geometry score cannot offset a missing part, and the REJECT cap applies regardless. A single missing part out of 30 therefore gives REJECT, never "97 %". The caps and g() are a **policy choice**, not fitted: there is no labelled quality data to fit an aggregate against. They are configurable (`QualityConfig`).

## 11. Physical dimensional calibration [`metrology.py`]

Deviations are converted to millimetres only when the photo has a reference calibration (`calibration/metrology/<test case>/<image>.json`; format in `calibration/metrology/README.md`). Without one, outputs are `NOT_CALIBRATED` and stay in px / %.

- **Reference.** Either ≥ 4 points with measured plane coordinates (a homography that also corrects perspective on the inspection plane) or 2 points with a known distance (scale only, valid for a fronto-parallel view). Optional camera intrinsics and distortion coefficients undistort the points first.
- **Mapping.** A CAD-frame deviation is mapped through the registration (CAD → photo) and the reference mapping (photo → plane mm). Deviations are computed in the plane, so perspective foreshortening is removed.
- **Uncertainty.** The stated reference-point uncertainty (image px and plane mm) is propagated by Monte Carlo (300 perturbed calibrations), combined with the RMS fit residual and the measurement resolution, and expanded with k = 2.
- **Validity.** A measurement outside the hull of the reference points (5 % margin) is not converted: the mapping is not extrapolated.
- **Decision (ISO 14253-1).** With a tolerance T and expanded uncertainty U: CONFORMS if |E| + U ≤ T, DOES_NOT_CONFORM if |E| − U > T, otherwise INCONCLUSIVE. With no physical tolerance configured: NO_TOLERANCE.

The path is covered by unit tests on synthetic geometry with known ground truth (`tests/test_metrology.py`). It has not been applied to real data, because the dataset contains no measured reference.

## 12. Traceability and batch inspection [`history.py`, `batch.py`, `certificate.py`]

- **History.** Recorded inspections go to an append-only SQLite database with per-component results, SHA-256 hashes of the photo pixels and of the configuration, the engine version, and a hash-chained audit trail of manual decisions. Details are in `docs/history.md`.
- **Certificate.** A printable HTML / PDF quality certificate states the grade exactly as computed (REVIEW and REJECT are never upgraded), every finding, the input hashes, metrology status and, for a recorded inspection, its approval state and audit trail.
- **Batch.** Many photos of one assembly type are inspected independently in parallel worker processes (`python main.py --batch …`, or the Batch Inspection page). A photo that cannot be inspected becomes an ERROR row with its message; it is never dropped. The summary reports each photo's grade, the components most often missing or in review (also as a heatmap on the CAD drawing), and the throughput.

