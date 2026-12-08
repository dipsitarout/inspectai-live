# InspectAI — Known Limitations

This list states plainly what the prototype cannot do, or does not do reliably.
Numbers come from `outputs/reports/evaluation.md` (`python main.py --evaluate`), produced with the frozen calibration described in `methodology.md` §6.

## Test-suite status

**134 tests: 130 passed, 2 failed, 2 expected failures (strict xfail), 0 skipped, 0 errors** (`python -m pytest`, JUnit report `outputs/reports/test_results.xml`). The suite is **not** fully passing.

| Test | Requirement | Observed |
|---|---|---|
| `test_tc2_missing_bolts_flagged` (failing) | Empty bolt holes 30 and 31 in the real TestCase2 photo must not be PRESENT | 30: PRESENT (S = 0.62); 31: UNCERTAIN, wrong-size candidate |
| `test_empty_round_hole_where_hex_head_expected_is_not_present[0.66-0.92]` (failing) | A synthetic empty hole inside a raised boss must not be PRESENT | PRESENT (every core stage 1.0) |
| `…[0.78-None]`, `…[0.85-None]` (strict xfail) | Flat openings at 0.78× / 0.85× head size | PRESENT; documented as a known undetectable class |

The two failures are acceptance tests for the requirement "an empty hole must never be reported PRESENT". They are kept failing on purpose. They were not fixed by moving thresholds, and they were not converted into expected failures.

`test_tc1_testimage3_defaced_head_not_passed`, which failed before, now passes (see "Scoring change" below for why that is weak evidence).

## Empty openings: the stages that were built and why they are off

Three stages aimed at empty holes were implemented and unit-tested, then calibrated on the calibration photo with synthetic openings (clearance holes at 0.62× and 0.70× head size and a hole in a boss; 15 openings, 8 of which pass the four core stages). The rule — fixed before calibration — enables a stage only if the openings that pass the core stages lie beyond the 90th percentile of present parts.

| Stage | Present parts (p90) | Openings passing core stages | Outcome |
|---|---|---|---|
| size consistency (fit gain at another size) | 0.069 | min 0.000 (boss on head 24: no gain) | disabled |
| inner opening (support at 0.70–0.78×) | 0.878 (present heads 22, 23, 25 reach 0.70–0.80; part 27 0.89–0.96) | min 0.640 (bosses on 24 and 25: 0.64, 0.71) | disabled |
| hexagon vs round outline | p10 −0.105 (heads 22/23 look round in this photo) | max −0.0002 | disabled |

Consequences, measured:
- **Calibration fit:** 8 synthetic openings are reported PRESENT.
- **Real held-out:** TestCase2 hole 30 is PRESENT.
- **Synthetic-defect track:** 17 of 42 openings are PRESENT (clearance 4/14, boss 6/14, large 7/14).

The likely reasons are the low resolution of the heads, specular rims that look round, and real heads whose inner face is matched instead of their hexagonal outline. A fix needs sharper imaging of the heads or a learned detector; it was not attempted by re-scoping the rule after seeing these numbers.

## Scoring change and independence

The score changed on 2026-12-06 from `min(G_abs, G_rel)` with `G = sqrt(n_edge · n_contour)` to the minimum over the individual stages. The evidence values did not change.

- **Effect:** TestCase1 TestImage3 head 25 (scribbled) moved from PRESENT (0.643) to UNCERTAIN, *below peers* (0.489, limiting stage: edge vs peers). Nut 16 in the same photo dropped from 0.600 to 0.539 and stays UNCERTAIN.
- **Not independent:** the change was made while head 25's numbers were already documented here, so this improvement is not independent evidence.
- **Does not generalise to synthetic scribbles:** 0 of 11 synthetically defaced heads in the evaluation suite were caught. Their outline survives the scribbles well enough to pass every stage.

TestCase1's held-out photos are edited copies of the calibration exposure. Only TestCase2 is an independently photographed assembly.

## Real held-out results that are not correct

| Image | Part | Ground truth | InspectAI |
|---|---|---|---|
| TestCase1 `BG_00_TestImage2.png` | 10 large washer | PRESENT | UNCERTAIN (ambiguous evidence) |
| TestCase1 `BG_00_TestImage3.png` | 16 M8 nut | PRESENT | UNCERTAIN, wrong-size candidate (S = 0.539) |
| TestCase1 `BG_00_TestImage3.png` | 25 bolt head (scribbled) | ABSENT | UNCERTAIN, below peers (flagged, not ABSENT) |
| TestCase2 `BG_00.png` | 30 M8 bolt | ABSENT | **PRESENT** (missed) |
| TestCase2 `BG_00.png` | 31 M8 bolt | ABSENT | UNCERTAIN, wrong-size candidate |

Over the 50 real held-out parts:
- 2 of 5 missing parts are reported ABSENT, and 4 of 5 are at least flagged.
- 1 missing part is passed as PRESENT.
- No present part is reported ABSENT.
- TestImage2 is graded REVIEW although it is defect-free (one unnecessary manual check).

## Synthetic-defect and stress tracks (`outputs/reports/evaluation_suite.md`)

Both tracks are built only from the real held-out photos. Synthetic edits are not equivalent to independently photographed defects or conditions.

| Synthetic defect | n | → PRESENT (defect passed) | → REVIEW | → ABSENT |
|---|---|---|---|---|
| missing, single | 20 | 0 | 8 | 12 |
| missing, multiple | 26 | 0 | 24 | 2 |
| empty clearance hole | 14 | 4 | 5 | 5 |
| hole in a boss | 14 | 6 | 3 | 5 |
| large opening (0.90×, known undetectable) | 14 | 7 | 1 | 6 |
| smaller part 0.80× | 14 | 9 | 4 | 1 |
| larger part 1.25× | 8 | 7 | 1 | 0 |
| defaced head | 11 | 11 | 0 | 0 |

- **Correct parts:** of the 747 untouched present parts in these images, 1 was reported ABSENT and 52 went to review. All 14 shifted parts stayed PRESENT.
- **Defective images:** 1 of 69 was graded ACCEPT by the AQI.
- **Wrong-size parts:** mostly passed as PRESENT. The individual cases have not been analysed. A part that is PRESENT can still carry a dimension warning, which the class table above does not show (see `evaluation_suite_components.csv`).

| Stress condition (all parts present) | n | PRESENT | REVIEW | wrongly ABSENT |
|---|---|---|---|---|
| noise + JPEG, colour cast, bright light, camera roll + zoom, assembly shift | 45 each | 44–45 | 0–1 | 0 |
| viewpoint left / down | 45 / 45 | 40 / 42 | 4 / 3 | 1 / 0 |
| uneven light / dark | 45 / 45 | 43 / 33 | 1 / 8 | 1 / 4 |
| background swap | 45 | 22 | 23 | 0 |
| Gaussian blur / motion blur | 45 / 45 | 17 / 11 | 23 / 28 | 5 / 6 |
| partial occlusion: occluded parts | 9 | 4 | 2 | 3 |

- **Main weakness:** blur and dark images are the main source of false ABSENT reports, because the edge evidence that every stage uses fades.
- **Occlusion:** heavy occlusion is sometimes reported ABSENT.
- **Viewpoints:** these are planar warps of one photo, not real camera moves.

## Problem Statement 2 (position and size) limits

- **Coarse measurements.** The resolution is about 2 px in position and 2.5 % in size at the default work scale. Sizes can be measured from 0.70 to 1.40 times the CAD size.
- **Synthetic perturbation results** (70 parts):
  - Median position error is 8.9 px, but the 90th percentile is 53 px. Some 60 px shifts were tracked only partly or were lost.
  - Median size error is 2.5 %, and the 90th percentile is 26 %.
  - Position warnings were correct for 82 % of measured parts, dimension warnings for 68 %.
  - 13 of the 70 perturbed parts were not measured, because they were reported ABSENT or UNCERTAIN after being moved or resized.
- **Real parts that differ from CAD.** The real TestCase2 M8 bolt heads are visibly larger than the CAD heads, and the matcher fits the CAD hexagon to their inner round face. Their measured size is therefore wrong (close to 1.0). This also weakens the peer comparison for the empty holes beside them.
- **Wrong-size parts go to review.** A part found only at a size outside ±10 % is reported UNCERTAIN as a *wrong-size candidate*, with its measured size. A 2D outline matcher cannot tell a wrong-size part from an unrelated round edge, such as a hole, of that size.
- **As-built deviations are not annotated.** The geometric warnings on the supplied baseline photos (for example "PASS WITH GEOMETRIC WARNINGS" on TestCase1 `BG_00.png`) cannot be verified against ground truth.
- **No millimetres on this dataset.** The metrology path (`methodology.md` §11) needs a measured reference in the photo; the dataset has none, so every value is in registered pixels or percent.

## Method limits

1. **Single 2D view.** About half of the JSON components are hidden in this view (`FRINGE_ONLY`) or have no mask pixels at all (TestCase1 stencils 29–31). They cannot be judged and are reported as such.
2. **Occlusion.** A part with half its outline visible is UNCERTAIN, which is correct. A part hidden by roughly three quarters or more is indistinguishable from a missing part and is reported ABSENT.
3. **Extra objects are not reported.** Inspection is CAD-driven, so objects that are not in the CAD are ignored. A unit test confirms they do not disturb the verdicts of expected parts.
4. **Appearance is not used for the decision.** Colour and texture overlapped between present and missing parts on this data. A part replaced by a different-coloured part with the same outline would be passed.
5. **Peer comparison needs a majority of siblings present.** It uses the median of identical parts and is unavailable when a part has fewer than 2 shape-compatible peers.
6. **Homography registration.** One plane per panel, so parts standing out of the plane carry a small parallax error.
7. **Specular hardware.** Highlights create or remove edges. Controlled lighting would help more than any threshold.
8. **Small calibration set.** It is one baseline photo plus synthetic removals; parameters must be re-validated on production data.
9. **Synthetic test coverage.** Parts on the assembly outline (TestCase1 27, TestCase2 15, 19) cannot be removed or perturbed faithfully in 2D.
10. **Ground truth is the developer's.** The dataset has no annotations for the photos. One label was corrected during development: TestCase2 bolts 30 and 31 are missing. The dataset owner should confirm the labels.
11. **Speed.** Each photograph takes about 15–50 s on a laptop CPU (batch: about 2.6 photos/min with 2 workers), which is not line speed (see `architecture.md` §5).
12. **AQI is a policy, not a fitted model.** Its caps and penalty curve were chosen, not learned; the grade gates (any missing part → REJECT) are what make it safe.
13. **History is tamper-evident, not tamper-proof.** The hash chain detects edits made directly in the database; it cannot prevent them (`docs/history.md`).
