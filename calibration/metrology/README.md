# Metrology (millimetre) calibration

InspectAI reports millimetres **only** for photographs that have a reference calibration in this folder.
Without one, every position and size stays in registered image pixels and is labelled `NOT_CALIBRATED`.
The supplied dataset contains no camera calibration and no reference measurement, so no file is provided here
and no millimetre value is produced for TestCase1 or TestCase2.

## How to create one

1. Fix the camera (same pose as the inspection photos). Put a reference on the inspected plane: a calibration
   target, or at least 4 features whose plane coordinates are measured independently (calliper, CMM, drawing
   dimensions of a machined face). Spread them over the area to be measured: InspectAI refuses to extrapolate
   outside their convex hull.
2. Read the pixel position of every reference point in the photo (original resolution) and estimate how
   precisely you can pick it (`pick_sigma_px`).
3. Optionally add the camera matrix and distortion coefficients from a lens calibration
   (e.g. `cv2.calibrateCamera` with a chessboard). Without them a pinhole camera is assumed.
4. Save `<TestCase>.json` following `TEMPLATE.example.json` and state the `source` (who measured, instrument,
   date). A file without a source is rejected.
5. Set physical tolerances in `ToleranceConfig.position_tol_mm` / `dimension_tol_mm`.

## What you get

Per measured part: position deviation and size deviation (bounding-box diagonal) in mm, each with an expanded
uncertainty U (k = 2), and an ISO 14253-1 style decision: `CONFORMS` (|d| + U ≤ T), `DOES_NOT_CONFORM`
(|d| − U > T) or `INCONCLUSIVE` (within the uncertainty zone). The uncertainty covers reference picking and
measurement error, the homography fit residual and the measurement resolution. It does **not** cover the
registration error of the CAD model or parallax of parts standing off the reference plane, so it is a lower bound.

`two_point_scale` (two points at a known distance) is accepted only for fronto-parallel views of small fields;
use `plane_homography` (≥ 4 points) for perspective correction.
