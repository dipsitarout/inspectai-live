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
| present_threshold | 0.6 |
| absent_threshold | 0.35 |

## Presence / absence (component level)

### calibration_fit

| Metric | Value |
|---|---|
| n_components | 112 |
| n_gt_absent | 12 |
| n_gt_present | 100 |
| tp | 12 |
| fp | 0 |
| fn | 0 |
| tn | 100 |
| missing_precision | 1.0 |
| missing_recall | 1.0 |
| missing_f1 | 1.0 |
| missing_flagged_recall | 1.0 |
| false_positive_rate | 0.0 |
| present_recall | 0.98 |
| uncertain_rate | 0.0179 |
| exact_accuracy | 0.9821 |

### held_out_supplied_TestCase1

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
| missing_flagged_recall | 0.6667 |
| false_positive_rate | 0.0 |
| present_recall | 0.9744 |
| uncertain_rate | 0.0238 |
| exact_accuracy | 0.9524 |

### held_out_supplied_TestCase2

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

### held_out_synthetic_TestCase2

| Metric | Value |
|---|---|
| n_components | 12 |
| n_gt_absent | 2 |
| n_gt_present | 10 |
| tp | 2 |
| fp | 0 |
| fn | 0 |
| tn | 10 |
| missing_precision | 1.0 |
| missing_recall | 1.0 |
| missing_f1 | 1.0 |
| missing_flagged_recall | 1.0 |
| false_positive_rate | 0.0 |
| present_recall | 1.0 |
| uncertain_rate | 0.0 |
| exact_accuracy | 1.0 |

### held_out_all

| Metric | Value |
|---|---|
| n_components | 62 |
| n_gt_absent | 7 |
| n_gt_present | 55 |
| tp | 4 |
| fp | 0 |
| fn | 3 |
| tn | 55 |
| missing_precision | 1.0 |
| missing_recall | 0.5714 |
| missing_f1 | 0.7273 |
| missing_flagged_recall | 0.7143 |
| false_positive_rate | 0.0 |
| present_recall | 0.9818 |
| uncertain_rate | 0.0323 |
| exact_accuracy | 0.9355 |

## Counting

### calibration_fit

| Metric | Value |
|---|---|
| n_family_counts | 32 |
| family_present_count_exact | 0.9375 |
| family_missing_count_exact | 1.0 |
| present_count_mae | 0.0625 |
| images_all_counts_exact | 6/8 |

### held_out_supplied_TestCase1

| Metric | Value |
|---|---|
| n_family_counts | 12 |
| family_present_count_exact | 0.8333 |
| family_missing_count_exact | 0.9167 |
| present_count_mae | 0.1667 |
| images_all_counts_exact | 2/3 |

### held_out_supplied_TestCase2

| Metric | Value |
|---|---|
| n_family_counts | 4 |
| family_present_count_exact | 0.75 |
| family_missing_count_exact | 0.75 |
| present_count_mae | 0.25 |
| images_all_counts_exact | 0/1 |

### held_out_synthetic_TestCase2

| Metric | Value |
|---|---|
| n_family_counts | 8 |
| family_present_count_exact | 0.75 |
| family_missing_count_exact | 0.75 |
| present_count_mae | 0.25 |
| images_all_counts_exact | 0/2 |

### held_out_all

| Metric | Value |
|---|---|
| n_family_counts | 24 |
| family_present_count_exact | 0.7917 |
| family_missing_count_exact | 0.8333 |
| present_count_mae | 0.2083 |
| images_all_counts_exact | 2/6 |

## Test-case level (overall verdict)

| Set | Case | Image | Defective (GT) | Overall status | Correct |
|---|---|---|---|---|---|
| calibration | TestCase1 | BG_00.png | False | PASS WITH GEOMETRIC WARNINGS | True |
| held_out | TestCase1 | BG_00_TestImage.png | True | FAIL - MISSING COMPONENTS | True |
| held_out | TestCase1 | BG_00_TestImage2.png | False | PASS WITH GEOMETRIC WARNINGS | True |
| held_out | TestCase1 | BG_00_TestImage3.png | True | REVIEW REQUIRED | True |
| held_out | TestCase2 | BG_00.png | True | REVIEW REQUIRED | True |

## Geometric inspection (Problem Statement 2)

### all

| Metric | Value |
|---|---|
| n_perturbed_parts | 70 |
| n_measured | 59 |
| n_not_measured | 11 |
| not_measured_statuses | ['ABSENT', 'UNCERTAIN'] |
| position_error_px_median | 9.21 |
| position_error_px_p90 | 52.69 |
| scale_error_pct_median | 2.8 |
| scale_error_pct_p90 | 25.23 |
| position_flag_accuracy | 0.8305 |
| dimension_flag_accuracy | 0.678 |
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
| n_measured | 49 |
| n_not_measured | 11 |
| not_measured_statuses | ['ABSENT', 'UNCERTAIN'] |
| position_error_px_median | 10.0 |
| position_error_px_p90 | 54.46 |
| scale_error_pct_median | 2.8 |
| scale_error_pct_p90 | 28.04 |
| position_flag_accuracy | 0.7959 |
| dimension_flag_accuracy | 0.6327 |
| scale_0.85__position_error_px_median | 18.87 |
| scale_0.85__scale_error_pct_median | 12.56 |
| scale_1.20__position_error_px_median | 14.6 |
| scale_1.20__scale_error_pct_median | 10.89 |
| shift_20px__position_error_px_median | 4.26 |
| shift_20px__scale_error_pct_median | 0.0 |
| shift_30px_scale_1.15__position_error_px_median | 21.06 |
| shift_30px_scale_1.15__scale_error_pct_median | 15.0 |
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

| Group | Image | ID | Name | GT | Prediction | Score |
|---|---|---|---|---|---|---|
| calibration_fit | BG_00__synthetic_remove_6_26 | 16 | M8_nuts_3 | PRESENT | UNCERTAIN | 0.4094 |
| calibration_fit | BG_00__synthetic_remove_8_22 | 2 | box | PRESENT | UNCERTAIN | 0.4818 |
| held_out_supplied_TestCase1 | BG_00_TestImage3.png | 16 | M8_nuts_3 | PRESENT | UNCERTAIN | 0.5997 |
| held_out_supplied_TestCase1 | BG_00_TestImage3.png | 25 | hex nut style 1 gradeab_iso-7_BRep_1.017 | ABSENT | PRESENT | 0.6433 |
| held_out_supplied_TestCase2 | BG_00.png | 30 | Bolts_M8_2 | ABSENT | PRESENT | 0.6367 |
| held_out_supplied_TestCase2 | BG_00.png | 31 | Bolts_M8_1 | ABSENT | UNCERTAIN | 0.0 |

## Not synthetically testable

- TestCase1: [27] - on the assembly outline: no faithful 2D fill possible
- TestCase2: [15] - on the assembly outline: no faithful 2D fill possible
- TestCase2: [19] - on the assembly outline: no faithful 2D fill possible

## Registration

| Case | Image | Status | Method | Edge score | Time (s) |
|---|---|---|---|---|---|
| TestCase1 | BG_00.png | RELIABLE | chamfer_edge_model | 0.7156 | 37.56 |
| TestCase1 | BG_00__synthetic_remove_6_26 | RELIABLE | chamfer_edge_model | 0.6305 | 26.0 |
| TestCase1 | BG_00__synthetic_remove_7_25 | RELIABLE | chamfer_edge_model | 0.6712 | 25.89 |
| TestCase1 | BG_00__synthetic_remove_8_22 | RELIABLE | chamfer_edge_model | 0.5602 | 27.16 |
| TestCase1 | BG_00__synthetic_remove_9_23 | RELIABLE | chamfer_edge_model | 0.6335 | 25.03 |
| TestCase1 | BG_00__synthetic_remove_10_24 | RELIABLE | chamfer_edge_model | 0.6564 | 26.2 |
| TestCase1 | BG_00__synthetic_remove_16 | RELIABLE | chamfer_edge_model | 0.7634 | 24.98 |
| TestCase1 | BG_00__synthetic_remove_32 | RELIABLE | chamfer_edge_model | 0.7433 | 24.98 |
| TestCase1 | BG_00__geometry_0 | RELIABLE | chamfer_edge_model | 0.6012 | 25.42 |
| TestCase1 | BG_00__geometry_1 | RELIABLE | chamfer_edge_model | 0.603 | 25.02 |
| TestCase1 | BG_00__geometry_2 | RELIABLE | chamfer_edge_model | 0.5753 | 25.09 |
| TestCase1 | BG_00__geometry_3 | RELIABLE | chamfer_edge_model | 0.5869 | 24.9 |
| TestCase1 | BG_00__geometry_4 | RELIABLE | chamfer_edge_model | 0.5921 | 24.96 |
| TestCase1 | BG_00_TestImage.png | RELIABLE | chamfer_edge_model | 0.6053 | 23.91 |
| TestCase1 | BG_00_TestImage2.png | RELIABLE | chamfer_edge_model | 0.661 | 25.78 |
| TestCase1 | BG_00_TestImage3.png | RELIABLE | chamfer_edge_model | 0.7396 | 25.78 |
| TestCase2 | BG_00.png | RELIABLE | chamfer_edge_model | 0.8227 | 14.38 |
| TestCase2 | BG_00__synthetic_remove_28 | RELIABLE | chamfer_edge_model | 0.8021 | 12.51 |
| TestCase2 | BG_00__synthetic_remove_29 | RELIABLE | chamfer_edge_model | 0.8115 | 12.83 |
| TestCase2 | BG_00__geometry_0 | RELIABLE | chamfer_edge_model | 0.8174 | 12.26 |
| TestCase2 | BG_00__geometry_1 | RELIABLE | chamfer_edge_model | 0.8155 | 12.14 |
| TestCase2 | BG_00__geometry_2 | RELIABLE | chamfer_edge_model | 0.8192 | 12.57 |
| TestCase2 | BG_00__geometry_3 | RELIABLE | chamfer_edge_model | 0.8064 | 12.17 |
| TestCase2 | BG_00__geometry_4 | RELIABLE | chamfer_edge_model | 0.8033 | 11.94 |

## Notes

- Positive class = ABSENT. UNCERTAIN never counts as a correct ABSENT detection; 'missing_flagged_recall' counts ABSENT or UNCERTAIN (sent to a human).
- Calibration set = TestCase1/BG_00.png + synthetic removals from it (src/calibration.py). All other data is held out and was not used to set any parameter.
- Supplied-photo labels: evaluation/ground_truth.json (developer-verified; method recorded there).
- Synthetic removals: whole fastener stacks erased at their detected placement (grown convex hull) and filled by harmonic interpolation + matching texture noise; labels known by construction. Parts already missing in a baseline are scored once, in the supplied set.
- Stacks on the assembly outline cannot be synthesised faithfully (synthetic_not_testable).
- Geometry (Problem Statement 2): each testable stack is cut out and pasted back shifted and/or scaled by a known amount. Errors are measured against the part's own baseline measurement; flags use the configured tolerances. Real as-built position/size deviations of the supplied photos are not annotated, so they cannot be scored.
- Small sample (5 photographs, 2 assemblies). Metrics describe this dataset only.