# InspectAI Evaluation Suite (synthetic-defect and stress tracks)

Real held-out and calibration results are in `evaluation.md`. Tracks are never pooled.

## Track: synthetic_defects

77 images, 882 scored parts. Registration: {'DEGRADED': 13, 'RELIABLE': 64}. AQI grades: {'ACCEPT WITH DEVIATIONS': 1, 'REJECT': 33, 'REVIEW': 43}. Defective images graded ACCEPT: 1 of 69.

#### All

| GT class | n | → PRESENT | → REVIEW | → ABSENT | key rate |
|---|---|---|---|---|---|
| PRESENT | 747 | 694 | 52 | 1 | false ABSENT 1 |
| SHIFTED | 14 | 14 | 0 | 0 | false ABSENT 0 |
| ABSENT | 88 | 17 | 41 | 30 | caught 81%, passed 17 |
| WRONG_SIZE | 22 | 16 | 5 | 1 | caught 27%, passed 16 |
| DEFACED | 11 | 11 | 0 | 0 | caught 0%, passed 11 |

#### Test case TestCase1

| GT class | n | → PRESENT | → REVIEW | → ABSENT | key rate |
|---|---|---|---|---|---|
| PRESENT | 663 | 611 | 51 | 1 | false ABSENT 1 |
| SHIFTED | 12 | 12 | 0 | 0 | false ABSENT 0 |
| ABSENT | 78 | 11 | 41 | 26 | caught 86%, passed 11 |
| WRONG_SIZE | 18 | 12 | 5 | 1 | caught 33%, passed 12 |
| DEFACED | 9 | 9 | 0 | 0 | caught 0%, passed 9 |

#### Test case TestCase2

| GT class | n | → PRESENT | → REVIEW | → ABSENT | key rate |
|---|---|---|---|---|---|
| PRESENT | 84 | 83 | 1 | 0 | false ABSENT 0 |
| SHIFTED | 2 | 2 | 0 | 0 | false ABSENT 0 |
| ABSENT | 10 | 6 | 0 | 4 | caught 40%, passed 6 |
| WRONG_SIZE | 4 | 4 | 0 | 0 | caught 0%, passed 4 |
| DEFACED | 2 | 2 | 0 | 0 | caught 0%, passed 2 |

#### Condition defaced

| GT class | n | → PRESENT | → REVIEW | → ABSENT | key rate |
|---|---|---|---|---|---|
| PRESENT | 118 | 113 | 5 | 0 | false ABSENT 0 |
| DEFACED | 11 | 11 | 0 | 0 | caught 0%, passed 11 |

#### Condition missing_multiple

| GT class | n | → PRESENT | → REVIEW | → ABSENT | key rate |
|---|---|---|---|---|---|
| PRESENT | 58 | 48 | 10 | 0 | false ABSENT 0 |
| ABSENT | 26 | 0 | 24 | 2 | caught 100%, passed 0 |

#### Condition missing_single

| GT class | n | → PRESENT | → REVIEW | → ABSENT | key rate |
|---|---|---|---|---|---|
| PRESENT | 109 | 100 | 9 | 0 | false ABSENT 0 |
| ABSENT | 20 | 0 | 8 | 12 | caught 100%, passed 0 |

#### Condition opening_boss

| GT class | n | → PRESENT | → REVIEW | → ABSENT | key rate |
|---|---|---|---|---|---|
| PRESENT | 76 | 71 | 5 | 0 | false ABSENT 0 |
| ABSENT | 14 | 6 | 3 | 5 | caught 57%, passed 6 |

#### Condition opening_clearance

| GT class | n | → PRESENT | → REVIEW | → ABSENT | key rate |
|---|---|---|---|---|---|
| PRESENT | 76 | 71 | 5 | 0 | false ABSENT 0 |
| ABSENT | 14 | 4 | 5 | 5 | caught 71%, passed 4 |

#### Condition opening_large

| GT class | n | → PRESENT | → REVIEW | → ABSENT | key rate |
|---|---|---|---|---|---|
| PRESENT | 76 | 73 | 3 | 0 | false ABSENT 0 |
| ABSENT | 14 | 7 | 1 | 6 | caught 50%, passed 7 |

#### Condition shifted_part

| GT class | n | → PRESENT | → REVIEW | → ABSENT | key rate |
|---|---|---|---|---|---|
| PRESENT | 76 | 73 | 3 | 0 | false ABSENT 0 |
| SHIFTED | 14 | 14 | 0 | 0 | false ABSENT 0 |

#### Condition wrong_size_large

| GT class | n | → PRESENT | → REVIEW | → ABSENT | key rate |
|---|---|---|---|---|---|
| PRESENT | 82 | 76 | 5 | 1 | false ABSENT 1 |
| WRONG_SIZE | 8 | 7 | 1 | 0 | caught 12%, passed 7 |

#### Condition wrong_size_small

| GT class | n | → PRESENT | → REVIEW | → ABSENT | key rate |
|---|---|---|---|---|---|
| PRESENT | 76 | 69 | 7 | 0 | false ABSENT 0 |
| WRONG_SIZE | 14 | 9 | 4 | 1 | caught 36%, passed 9 |

## Track: stress

52 images, 585 scored parts. Registration: {'DEGRADED': 11, 'RELIABLE': 41}. AQI grades: {'ACCEPT WITH DEVIATIONS': 5, 'REJECT': 18, 'REVIEW': 29}. Defective images graded ACCEPT: 0 of 0.

#### All

| GT class | n | → PRESENT | → REVIEW | → ABSENT | key rate |
|---|---|---|---|---|---|
| PRESENT | 576 | 464 | 95 | 17 | false ABSENT 17 |
| OCCLUDED | 9 | 4 | 2 | 3 | false ABSENT 3 |

#### Test case TestCase1

| GT class | n | → PRESENT | → REVIEW | → ABSENT | key rate |
|---|---|---|---|---|---|
| PRESENT | 499 | 392 | 92 | 15 | false ABSENT 15 |
| OCCLUDED | 8 | 3 | 2 | 3 | false ABSENT 3 |

#### Test case TestCase2

| GT class | n | → PRESENT | → REVIEW | → ABSENT | key rate |
|---|---|---|---|---|---|
| PRESENT | 77 | 72 | 3 | 2 | false ABSENT 2 |
| OCCLUDED | 1 | 1 | 0 | 0 | false ABSENT 0 |

#### Condition assembly_shift

| GT class | n | → PRESENT | → REVIEW | → ABSENT | key rate |
|---|---|---|---|---|---|
| PRESENT | 45 | 44 | 1 | 0 | false ABSENT 0 |

#### Condition background_swap

| GT class | n | → PRESENT | → REVIEW | → ABSENT | key rate |
|---|---|---|---|---|---|
| PRESENT | 45 | 22 | 23 | 0 | false ABSENT 0 |

#### Condition blur_gaussian

| GT class | n | → PRESENT | → REVIEW | → ABSENT | key rate |
|---|---|---|---|---|---|
| PRESENT | 45 | 17 | 23 | 5 | false ABSENT 5 |

#### Condition blur_motion

| GT class | n | → PRESENT | → REVIEW | → ABSENT | key rate |
|---|---|---|---|---|---|
| PRESENT | 45 | 11 | 28 | 6 | false ABSENT 6 |

#### Condition camera_roll_zoom

| GT class | n | → PRESENT | → REVIEW | → ABSENT | key rate |
|---|---|---|---|---|---|
| PRESENT | 45 | 44 | 1 | 0 | false ABSENT 0 |

#### Condition colour_cast

| GT class | n | → PRESENT | → REVIEW | → ABSENT | key rate |
|---|---|---|---|---|---|
| PRESENT | 45 | 44 | 1 | 0 | false ABSENT 0 |

#### Condition lighting_bright

| GT class | n | → PRESENT | → REVIEW | → ABSENT | key rate |
|---|---|---|---|---|---|
| PRESENT | 45 | 44 | 1 | 0 | false ABSENT 0 |

#### Condition lighting_dark

| GT class | n | → PRESENT | → REVIEW | → ABSENT | key rate |
|---|---|---|---|---|---|
| PRESENT | 45 | 33 | 8 | 4 | false ABSENT 4 |

#### Condition lighting_uneven

| GT class | n | → PRESENT | → REVIEW | → ABSENT | key rate |
|---|---|---|---|---|---|
| PRESENT | 45 | 43 | 1 | 1 | false ABSENT 1 |

#### Condition noise_jpeg

| GT class | n | → PRESENT | → REVIEW | → ABSENT | key rate |
|---|---|---|---|---|---|
| PRESENT | 45 | 45 | 0 | 0 | false ABSENT 0 |

#### Condition occlusion_partial

| GT class | n | → PRESENT | → REVIEW | → ABSENT | key rate |
|---|---|---|---|---|---|
| PRESENT | 36 | 35 | 1 | 0 | false ABSENT 0 |
| OCCLUDED | 9 | 4 | 2 | 3 | false ABSENT 3 |

#### Condition viewpoint_down

| GT class | n | → PRESENT | → REVIEW | → ABSENT | key rate |
|---|---|---|---|---|---|
| PRESENT | 45 | 42 | 3 | 0 | false ABSENT 0 |

#### Condition viewpoint_left

| GT class | n | → PRESENT | → REVIEW | → ABSENT | key rate |
|---|---|---|---|---|---|
| PRESENT | 45 | 40 | 4 | 1 | false ABSENT 1 |

## Failed jobs

- none

## Notes

- Tracks are reported separately and never pooled with each other or with the calibration or real held-out tracks (evaluation.json).
- Bases are the real held-out photographs only; the calibration photograph is never used.
- Labels are known by construction. Synthetic edits approximate real defects and conditions; they are not equivalent to independently photographed defective assemblies.
- TestCase1 held-out photos are edited copies of the calibration exposure; TestCase2 is the only independent assembly. See by_test_case.
- Defect classes (ABSENT, WRONG_SIZE, DEFACED) should never be PRESENT (passed_as_present); PRESENT / SHIFTED / OCCLUDED parts should never be ABSENT (false_absent). REVIEW is a safe outcome for defects and an unnecessary manual check for good parts.
- opening_large (a flat round opening at 0.90 x the head) is a known undetectable class: no calibrated cue separates it from a present head on these photos. It is evaluated to show that limit, not hidden.
- Not covered: real camera re-positioning (viewpoints are planar warps of one photo), real lighting changes (pixel-level transforms), physically damaged parts (only surface defacement).