# InspectAI Evaluation

Calibration set: TestCase1/BG_00.png + synthetic removals from it. Everything else is held out.

## Calibrated parameters

| Metric | Value |
|---|---|
| edge_floor | 0.357 |
| edge_ref | 0.531 |
| completeness_floor | 0.5 |
| completeness_ref | 0.75 |
| peer_floor | 0.419 |
| peer_ref | 0.884 |
| size_gain_ref | None |
| size_gain_floor | None |
| inner_ref | None |
| inner_floor | None |
| shape_ref | None |
| shape_floor | None |
| present_threshold | 0.6 |
| absent_threshold | 0.35 |

## Presence / absence (component level)

### calibration_fit

| Metric | Value |
|---|---|
| n_components | 322 |
| n_gt_absent | 42 |
| n_gt_present | 280 |
| tp | 29 |
| fp | 0 |
| fn | 13 |
| tn | 280 |
| missing_precision | 1.0 |
| missing_recall | 0.6905 |
| missing_f1 | 0.8169 |
| missing_flagged_recall | 0.8095 |
| false_positive_rate | 0.0 |
| present_recall | 0.975 |
| uncertain_rate | 0.0373 |
| exact_accuracy | 0.9379 |
| missing_passed_as_present | 8 |

### real_held_out_TestCase1

| Metric | Value |
|---|---|
| n_components | 42 |
| n_gt_absent | 3 |
| n_gt_present | 39 |
| tp | 2 |
| fp | 0 |
| fn | 1 |
| tn | 39 |
| missing_precision | 1.0 |
| missing_recall | 0.6667 |
| missing_f1 | 0.8 |
| missing_flagged_recall | 1.0 |
| false_positive_rate | 0.0 |
| present_recall | 0.9487 |
| uncertain_rate | 0.0714 |
| exact_accuracy | 0.9286 |
| missing_passed_as_present | 0 |

### real_held_out_TestCase2

| Metric | Value |
|---|---|
| n_components | 8 |
| n_gt_absent | 2 |
| n_gt_present | 6 |
| tp | 0 |
| fp | 0 |
| fn | 2 |
| tn | 6 |
| missing_precision | None |
| missing_recall | 0.0 |
| missing_f1 | 0.0 |
| missing_flagged_recall | 0.5 |
| false_positive_rate | 0.0 |
| present_recall | 1.0 |
| uncertain_rate | 0.125 |
| exact_accuracy | 0.75 |
| missing_passed_as_present | 1 |

### real_held_out_all

| Metric | Value |
|---|---|
| n_components | 50 |
| n_gt_absent | 5 |
| n_gt_present | 45 |
| tp | 2 |
| fp | 0 |
| fn | 3 |
| tn | 45 |
| missing_precision | 1.0 |
| missing_recall | 0.4 |
| missing_f1 | 0.5714 |
| missing_flagged_recall | 0.8 |
| false_positive_rate | 0.0 |
| present_recall | 0.9556 |
| uncertain_rate | 0.08 |
| exact_accuracy | 0.9 |
| missing_passed_as_present | 1 |

## Confidence reliability (decisive verdicts)

| Group | Confidence bin | n | Mean confidence | Share correct |
|---|---|---|---|---|
| calibration_fit | 0.50-0.70 | 2 | 0.6385 | 1.0 |
| calibration_fit | 0.70-0.85 | 6 | 0.8041 | 0.8333 |
| calibration_fit | 0.85-1.00 | 302 | 0.9859 | 0.9768 |
| real_held_out_TestCase1 | 0.50-0.70 | 1 | 0.6667 | 1.0 |
| real_held_out_TestCase1 | 0.70-0.85 | 1 | 0.7778 | 1.0 |
| real_held_out_TestCase1 | 0.85-1.00 | 37 | 0.9889 | 1.0 |
| real_held_out_TestCase2 | 0.50-0.70 | 1 | 0.6217 | 0.0 |
| real_held_out_TestCase2 | 0.85-1.00 | 6 | 1.0 | 1.0 |
| real_held_out_all | 0.50-0.70 | 2 | 0.6442 | 0.5 |
| real_held_out_all | 0.70-0.85 | 1 | 0.7778 | 1.0 |
| real_held_out_all | 0.85-1.00 | 43 | 0.9904 | 1.0 |

## Counting

### calibration_fit

| Metric | Value |
|---|---|
| n_family_counts | 92 |
| family_present_count_exact | 0.837 |
| family_missing_count_exact | 0.8587 |
| present_count_mae | 0.163 |
| images_all_counts_exact | 10/23 |

### real_held_out_TestCase1

| Metric | Value |
|---|---|
| n_family_counts | 12 |
| family_present_count_exact | 0.8333 |
| family_missing_count_exact | 0.9167 |
| present_count_mae | 0.1667 |
| images_all_counts_exact | 1/3 |

### real_held_out_TestCase2

| Metric | Value |
|---|---|
| n_family_counts | 4 |
| family_present_count_exact | 0.75 |
| family_missing_count_exact | 0.75 |
| present_count_mae | 0.25 |
| images_all_counts_exact | 0/1 |

### real_held_out_all

| Metric | Value |
|---|---|
| n_family_counts | 16 |
| family_present_count_exact | 0.8125 |
| family_missing_count_exact | 0.875 |
| present_count_mae | 0.1875 |
| images_all_counts_exact | 1/4 |

## Test-case level (overall verdict and Assembly Quality Index)

| Set | Case | Image | Defective (GT) | Overall status | Correct | AQI | AQI grade | Defect accepted |
|---|---|---|---|---|---|---|---|---|
| calibration | TestCase1 | BG_00.png | False | PASS WITH GEOMETRIC WARNINGS | True | 82.5 | ACCEPT WITH DEVIATIONS | False |
| real_held_out | TestCase1 | BG_00_TestImage.png | True | FAIL - MISSING COMPONENTS | True | 40.0 | REJECT | False |
| real_held_out | TestCase1 | BG_00_TestImage2.png | False | REVIEW REQUIRED | False | 75.0 | REVIEW | False |
| real_held_out | TestCase1 | BG_00_TestImage3.png | True | REVIEW REQUIRED | True | 64.7 | REVIEW | False |
| real_held_out | TestCase2 | BG_00.png | True | REVIEW REQUIRED | True | 60.2 | REVIEW | False |

## Geometric inspection (Problem Statement 2)

### all

| Metric | Value |
|---|---|
| n_perturbed_parts | 70 |
| n_measured | 57 |
| n_not_measured | 13 |
| not_measured_statuses | ['ABSENT', 'UNCERTAIN'] |
| position_error_px_median | 8.94 |
| position_error_px_p90 | 53.03 |
| scale_error_pct_median | 2.5 |
| scale_error_pct_p90 | 25.7 |
| position_flag_accuracy | 0.8246 |
| dimension_flag_accuracy | 0.6842 |
| scale_0.85__position_error_px_median | 14.14 |
| scale_0.85__scale_error_pct_median | 12.5 |
| scale_1.20__position_error_px_median | 13.61 |
| scale_1.20__scale_error_pct_median | 8.48 |
| shift_20px__position_error_px_median | 4.26 |
| shift_20px__scale_error_pct_median | 1.22 |
| shift_30px_scale_1.15__position_error_px_median | 14.62 |
| shift_30px_scale_1.15__scale_error_pct_median | 7.31 |
| shift_60px__position_error_px_median | 5.75 |
| shift_60px__scale_error_pct_median | 0.0 |

### TestCase1

| Metric | Value |
|---|---|
| n_perturbed_parts | 60 |
| n_measured | 47 |
| n_not_measured | 13 |
| not_measured_statuses | ['ABSENT', 'UNCERTAIN'] |
| position_error_px_median | 9.53 |
| position_error_px_p90 | 54.89 |
| scale_error_pct_median | 2.44 |
| scale_error_pct_p90 | 28.96 |
| position_flag_accuracy | 0.7872 |
| dimension_flag_accuracy | 0.6383 |
| scale_0.85__position_error_px_median | 18.87 |
| scale_0.85__scale_error_pct_median | 12.56 |
| scale_1.20__position_error_px_median | 14.6 |
| scale_1.20__scale_error_pct_median | 10.89 |
| shift_20px__position_error_px_median | 4.26 |
| shift_20px__scale_error_pct_median | 0.0 |
| shift_30px_scale_1.15__position_error_px_median | 40.47 |
| shift_30px_scale_1.15__scale_error_pct_median | 22.14 |
| shift_60px__position_error_px_median | 5.75 |
| shift_60px__scale_error_pct_median | 0.0 |

### TestCase2

| Metric | Value |
|---|---|
| n_perturbed_parts | 10 |
| n_measured | 10 |
| n_not_measured | 0 |
| not_measured_statuses | [] |
| position_error_px_median | 7.5 |
| position_error_px_p90 | 12.98 |
| scale_error_pct_median | 3.75 |
| scale_error_pct_p90 | 8.0 |
| position_flag_accuracy | 1.0 |
| dimension_flag_accuracy | 0.9 |
| scale_0.85__position_error_px_median | 10.53 |
| scale_0.85__scale_error_pct_median | 8.75 |
| scale_1.20__position_error_px_median | 13.61 |
| scale_1.20__scale_error_pct_median | 5.0 |
| shift_20px__position_error_px_median | 4.57 |
| shift_20px__scale_error_pct_median | 3.75 |
| shift_30px_scale_1.15__position_error_px_median | 4.29 |
| shift_30px_scale_1.15__scale_error_pct_median | 3.75 |
| shift_60px__position_error_px_median | 3.71 |
| shift_60px__scale_error_pct_median | 1.25 |

## Errors and uncertain results

| Group | Image | ID | Name | GT | Prediction | Reason | Score |
|---|---|---|---|---|---|---|---|
| calibration_fit | BG_00__synthetic_remove_6_26 | 16 | M8_nuts_3 | PRESENT | UNCERTAIN | WRONG_SIZE_CANDIDATE | 0.4 |
| calibration_fit | BG_00__synthetic_remove_8_22 | 2 | box | PRESENT | UNCERTAIN | EVIDENCE_AMBIGUOUS | 0.4444 |
| calibration_fit | BG_00__synthetic_opening_26_hole62 | 26 | hex nut style 1 gradeab_iso-7_BRep_1.018 | ABSENT | UNCERTAIN | WRONG_SIZE_CANDIDATE | 0.0 |
| calibration_fit | BG_00__synthetic_opening_26_hole70 | 26 | hex nut style 1 gradeab_iso-7_BRep_1.018 | ABSENT | PRESENT | EVIDENCE_STRONG | 1.0 |
| calibration_fit | BG_00__synthetic_opening_26_boss | 26 | hex nut style 1 gradeab_iso-7_BRep_1.018 | ABSENT | PRESENT | EVIDENCE_STRONG | 1.0 |
| calibration_fit | BG_00__synthetic_opening_25_hole62 | 25 | hex nut style 1 gradeab_iso-7_BRep_1.017 | ABSENT | UNCERTAIN | WRONG_SIZE_CANDIDATE | 0.0 |
| calibration_fit | BG_00__synthetic_opening_25_hole70 | 16 | M8_nuts_3 | PRESENT | UNCERTAIN | WRONG_SIZE_CANDIDATE | 0.2557 |
| calibration_fit | BG_00__synthetic_opening_25_boss | 25 | hex nut style 1 gradeab_iso-7_BRep_1.017 | ABSENT | PRESENT | EVIDENCE_STRONG | 0.8462 |
| calibration_fit | BG_00__synthetic_opening_22_hole62 | 16 | M8_nuts_3 | PRESENT | UNCERTAIN | WRONG_SIZE_CANDIDATE | 0.5023 |
| calibration_fit | BG_00__synthetic_opening_22_hole70 | 16 | M8_nuts_3 | PRESENT | UNCERTAIN | WRONG_SIZE_CANDIDATE | 0.5856 |
| calibration_fit | BG_00__synthetic_opening_22_hole70 | 22 | hex nut style 1 gradeab_iso-7_BRep_1.019 | ABSENT | UNCERTAIN | WRONG_SIZE_CANDIDATE | 0.0 |
| calibration_fit | BG_00__synthetic_opening_22_boss | 16 | M8_nuts_3 | PRESENT | UNCERTAIN | WRONG_SIZE_CANDIDATE | 0.4384 |
| calibration_fit | BG_00__synthetic_opening_22_boss | 22 | hex nut style 1 gradeab_iso-7_BRep_1.019 | ABSENT | PRESENT | EVIDENCE_STRONG | 1.0 |
| calibration_fit | BG_00__synthetic_opening_23_hole70 | 2 | box | PRESENT | UNCERTAIN | EVIDENCE_AMBIGUOUS | 0.5556 |
| calibration_fit | BG_00__synthetic_opening_23_hole70 | 23 | hex nut style 1 gradeab_iso-7_BRep_1.020 | ABSENT | PRESENT | EVIDENCE_STRONG | 1.0 |
| calibration_fit | BG_00__synthetic_opening_23_boss | 23 | hex nut style 1 gradeab_iso-7_BRep_1.020 | ABSENT | PRESENT | EVIDENCE_STRONG | 1.0 |
| calibration_fit | BG_00__synthetic_opening_24_hole62 | 24 | hex nut style 1 gradeab_iso-7_BRep_1.021 | ABSENT | UNCERTAIN | WRONG_SIZE_CANDIDATE | 0.0 |
| calibration_fit | BG_00__synthetic_opening_24_hole70 | 24 | hex nut style 1 gradeab_iso-7_BRep_1.021 | ABSENT | PRESENT | EVIDENCE_STRONG | 1.0 |
| calibration_fit | BG_00__synthetic_opening_24_boss | 10 | large_washer_1 | ABSENT | UNCERTAIN | WRONG_SIZE_CANDIDATE | 0.0 |
| calibration_fit | BG_00__synthetic_opening_24_boss | 24 | hex nut style 1 gradeab_iso-7_BRep_1.021 | ABSENT | PRESENT | EVIDENCE_STRONG | 1.0 |
| real_held_out_TestCase1 | BG_00_TestImage2.png | 10 | large_washer_1 | PRESENT | UNCERTAIN | EVIDENCE_AMBIGUOUS | 0.4332 |
| real_held_out_TestCase1 | BG_00_TestImage3.png | 16 | M8_nuts_3 | PRESENT | UNCERTAIN | WRONG_SIZE_CANDIDATE | 0.5394 |
| real_held_out_TestCase1 | BG_00_TestImage3.png | 25 | hex nut style 1 gradeab_iso-7_BRep_1.017 | ABSENT | UNCERTAIN | BELOW_PEERS | 0.489 |
| real_held_out_TestCase2 | BG_00.png | 30 | Bolts_M8_2 | ABSENT | PRESENT | EVIDENCE_STRONG | 0.6217 |
| real_held_out_TestCase2 | BG_00.png | 31 | Bolts_M8_1 | ABSENT | UNCERTAIN | WRONG_SIZE_CANDIDATE | 0.0 |

## Not synthetically testable

- TestCase1: [27] - on the assembly outline: no faithful 2D fill possible
- TestCase2: [15] - on the assembly outline: no faithful 2D fill possible
- TestCase2: [19] - on the assembly outline: no faithful 2D fill possible

## Registration

| Case | Image | Status | Method | Edge score | Time (s) |
|---|---|---|---|---|---|
| TestCase1 | BG_00.png | RELIABLE | chamfer_edge_model | 0.7156 | 32.95 |
| TestCase1 | BG_00__synthetic_remove_6_26 | RELIABLE | chamfer_edge_model | 0.6305 | 27.63 |
| TestCase1 | BG_00__synthetic_remove_7_25 | RELIABLE | chamfer_edge_model | 0.6712 | 27.85 |
| TestCase1 | BG_00__synthetic_remove_8_22 | RELIABLE | chamfer_edge_model | 0.5602 | 29.32 |
| TestCase1 | BG_00__synthetic_remove_9_23 | RELIABLE | chamfer_edge_model | 0.6335 | 27.22 |
| TestCase1 | BG_00__synthetic_remove_10_24 | RELIABLE | chamfer_edge_model | 0.6564 | 30.15 |
| TestCase1 | BG_00__synthetic_remove_16 | RELIABLE | chamfer_edge_model | 0.7634 | 30.73 |
| TestCase1 | BG_00__synthetic_remove_32 | RELIABLE | chamfer_edge_model | 0.7433 | 34.25 |
| TestCase1 | BG_00__synthetic_opening_26_hole62 | RELIABLE | chamfer_edge_model | 0.618 | 37.24 |
| TestCase1 | BG_00__synthetic_opening_26_hole70 | RELIABLE | chamfer_edge_model | 0.6688 | 29.22 |
| TestCase1 | BG_00__synthetic_opening_26_boss | RELIABLE | chamfer_edge_model | 0.7045 | 32.71 |
| TestCase1 | BG_00__synthetic_opening_25_hole62 | RELIABLE | chamfer_edge_model | 0.6307 | 34.16 |
| TestCase1 | BG_00__synthetic_opening_25_hole70 | RELIABLE | chamfer_edge_model | 0.6843 | 35.37 |
| TestCase1 | BG_00__synthetic_opening_25_boss | RELIABLE | chamfer_edge_model | 0.6479 | 35.67 |
| TestCase1 | BG_00__synthetic_opening_22_hole62 | RELIABLE | chamfer_edge_model | 0.7245 | 31.46 |
| TestCase1 | BG_00__synthetic_opening_22_hole70 | RELIABLE | chamfer_edge_model | 0.7128 | 33.42 |
| TestCase1 | BG_00__synthetic_opening_22_boss | RELIABLE | chamfer_edge_model | 0.711 | 31.08 |
| TestCase1 | BG_00__synthetic_opening_23_hole62 | RELIABLE | chamfer_edge_model | 0.6267 | 33.35 |
| TestCase1 | BG_00__synthetic_opening_23_hole70 | RELIABLE | chamfer_edge_model | 0.6053 | 32.27 |
| TestCase1 | BG_00__synthetic_opening_23_boss | RELIABLE | chamfer_edge_model | 0.6951 | 33.59 |
| TestCase1 | BG_00__synthetic_opening_24_hole62 | RELIABLE | chamfer_edge_model | 0.667 | 32.16 |
| TestCase1 | BG_00__synthetic_opening_24_hole70 | RELIABLE | chamfer_edge_model | 0.6874 | 35.79 |
| TestCase1 | BG_00__synthetic_opening_24_boss | RELIABLE | chamfer_edge_model | 0.683 | 35.87 |
| TestCase1 | BG_00__geometry_0 | RELIABLE | chamfer_edge_model | 0.6012 | 29.44 |
| TestCase1 | BG_00__geometry_1 | RELIABLE | chamfer_edge_model | 0.603 | 31.02 |
| TestCase1 | BG_00__geometry_2 | RELIABLE | chamfer_edge_model | 0.5753 | 30.18 |
| TestCase1 | BG_00__geometry_3 | RELIABLE | chamfer_edge_model | 0.5869 | 28.43 |
| TestCase1 | BG_00__geometry_4 | RELIABLE | chamfer_edge_model | 0.5921 | 28.32 |
| TestCase1 | BG_00_TestImage.png | RELIABLE | chamfer_edge_model | 0.6053 | 27.77 |
| TestCase1 | BG_00_TestImage2.png | RELIABLE | chamfer_edge_model | 0.661 | 29.2 |
| TestCase1 | BG_00_TestImage3.png | RELIABLE | chamfer_edge_model | 0.7396 | 29.53 |
| TestCase2 | BG_00.png | RELIABLE | chamfer_edge_model | 0.8227 | 16.36 |
| TestCase2 | BG_00__geometry_0 | RELIABLE | chamfer_edge_model | 0.8174 | 15.09 |
| TestCase2 | BG_00__geometry_1 | RELIABLE | chamfer_edge_model | 0.8155 | 16.45 |
| TestCase2 | BG_00__geometry_2 | RELIABLE | chamfer_edge_model | 0.8192 | 17.75 |
| TestCase2 | BG_00__geometry_3 | RELIABLE | chamfer_edge_model | 0.8064 | 17.59 |
| TestCase2 | BG_00__geometry_4 | RELIABLE | chamfer_edge_model | 0.8033 | 15.6 |

## Notes

- Positive class = ABSENT. UNCERTAIN never counts as a correct ABSENT detection; 'missing_flagged_recall' counts ABSENT or UNCERTAIN (sent to a human).
- Tracks: calibration_fit (TestCase1/BG_00.png + synthetic removals and openings from it; thresholds fitted here) and real_held_out_* (supplied photographs only). Synthetic-defect and stress tracks are in evaluation_suite.md. Tracks are never pooled.
- Independence: TestCase1 held-out photos are edited copies of the calibration exposure; TestCase2 is the only independently photographed assembly (8 inspectable parts). The size and shape stages were designed after the held-out failures had been inspected, so held-out results are not fully independent.
- Supplied-photo labels: evaluation/ground_truth.json (developer-verified; method recorded there).
- Synthetic removals: whole fastener stacks erased at their detected placement (grown convex hull) and filled by harmonic interpolation + matching texture noise; labels known by construction. Parts already missing in a baseline are scored once, in the supplied set.
- Synthetic empty openings (calibration photo only in this report): a stack is removed as above and a round hole is drawn concentric with the hexagonal fastener - clearance holes of 0.62 and 0.70 x the head, and a 0.66 hole in a raised boss of 0.92 x the head; that stack is ABSENT.
- Stacks on the assembly outline cannot be synthesised faithfully (synthetic_not_testable).
- Geometry (Problem Statement 2): each testable stack is cut out and pasted back shifted and/or scaled by a known amount. Errors are measured against the part's own baseline measurement; flags use the configured tolerances. Real as-built position/size deviations of the supplied photos are not annotated, so they cannot be scored.
- Small sample (5 photographs, 2 assemblies). Metrics describe this dataset only.