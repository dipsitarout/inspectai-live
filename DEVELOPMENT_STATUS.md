# InspectAI — Development Status

Last updated: 2026-12-06 (engine 1.1.0: hierarchical verification, evaluation suite, AQI, metrology path, history, batch)

## Summary

- **Tests:** 134 tests: **130 passed, 2 failed, 2 expected failures (strict xfail), 0 skipped, 0 errors**. The run takes about 21 minutes; the JUnit report is `outputs/reports/test_results.xml`. The suite is **not** fully passing. Both failures are acceptance tests for "an empty hole must never be PRESENT", kept failing on purpose (`docs/limitations.md`).
- **Calibration:** re-derived with the hierarchical rule from TestCase1 `BG_00.png`, synthetic removals and synthetic openings only. It is in `outputs/calibration/calibration.json` and `calibration_rows.json`, and is identical to `src/config.py`.
  - The core cue values are unchanged.
  - All three optional stages (size consistency, inner opening, hexagon vs round) were **disabled by the rule**: none separated present heads from openings.
- **Evaluation:** `python main.py --evaluate` (calibration and real held-out tracks) and `python main.py --evaluate-suite` (synthetic-defect and stress tracks). The four tracks are reported separately and never pooled.

## Module state

| Area | State |
|---|---|
| Dataset investigation | `python main.py --analyze-dataset` → `outputs/reports/dataset_inspection.{md,json}` |
| A CAD extraction | Stencil decoding, visibility classes, families, crop export |
| B Preprocessing | Illumination normalisation, CLAHE, denoise, edges, distance transform |
| C Registration | Chamfer edge model + SIFT/RANSAC candidates, per-panel refinement, manual 4-point fallback |
| D Detection | Oriented chamfer-support search, hex spin search, size measurement 0.70–1.40×, longest unsupported arc, inner-opening support; hex-vs-round comparison (off by default) |
| E Verification | Score = minimum over consistency stages (min over stages); optional stages enabled only by calibration (all disabled); reasons WRONG_SIZE_CANDIDATE, BELOW_PEERS, OCCLUDED, EVIDENCE_AMBIGUOUS, …; confidence reliability table in the evaluation |
| F Counting | Family summary; counting metrics |
| G Geometry (PS2) | E_p (px), E_d (%), tolerance warnings; mm with uncertainty and ISO 14253-1 decisions **only** with a reference calibration (none in the dataset → NOT_CALIBRATED) |
| Quality index | AQI with grade gates (missing part → REJECT ≤ 40, review → ≤ 75, deviations → ≤ 90); findings listed by severity |
| History | SQLite, append-only, hash-chained audit trail, approvals, compare, recurring defects, CSV/JSON export; documented PostgreSQL path (untested) |
| Batch | `python main.py --batch …` and the dashboard Batch Inspection page; process pool, per-photo error rows, summary CSV/JSON/MD, certificates, CAD heatmap |
| Certificate | HTML (printable) and PDF; grade as computed, findings, hashes, audit trail |
| Dashboard | 8 pages: Overview (AQI, record, certificate), Visual (incl. CAD ↔ photo blend, defect heatmap), Components, Geometry, Batch, Reports (incl. suite tracks), History & approvals, About |
| Docs | `docs/methodology.md` (§6, §8, §10–12 updated), `docs/limitations.md` (rewritten), `docs/architecture.md`, `docs/history.md`, `calibration/metrology/README.md` |

## Real held-out results

| Group | Parts | TP | FP | FN | Flagged recall | Missing passed as PRESENT | Exact accuracy |
|---|---|---|---|---|---|---|---|
| real_held_out_TestCase1 | 42 | 2 | 0 | 1 | 1.0 | 0 | 0.929 |
| real_held_out_TestCase2 | 8 | 0 | 0 | 2 | 0.5 | 1 | 0.75 |
| real_held_out_all | 50 | 2 | 0 | 3 | 0.8 | 1 | 0.90 |

These groups are not comparable with the previous `held_out_*` groups: synthetic removals from TestCase2 now belong to the evaluation suite, not to this table.

## Evaluation suite (synthetic, from held-out photos)

- **Synthetic defects (77 images):**
  - Missing parts: all 46 caught; none passed as PRESENT.
  - Empty openings: 17 of 42 passed as PRESENT.
  - Wrong size: 16 of 22 passed as PRESENT.
  - Defaced heads: 11 of 11 passed as PRESENT.
  - Present parts reported ABSENT: 1 of 747.
- **Stress (52 images):** 17 of 576 present parts were reported ABSENT, mostly under blur and dark lighting.

## Changes in this iteration

- **Evidence snapshot before the changes:** `backups/pre_verification_v2_2026-12-06/` (SHA-256 checksums).
- **Changed tests:**
  - `test_real_hex_head_stays_present_with_size_stage` was renamed to `…_under_enabled_optional_stages`. It read the size-stage contribution, which no longer exists because calibration disabled that stage. It now checks every enabled stage; its requirement (PRESENT) is unchanged.
  - The metrology RMS precision bound was changed from 1e-6 to 1e-4 (float32 rounding).
  - The unit tests for the size stage pass an explicit configuration.
- **Independence caveat:** the min-over-stages score was chosen while the TestImage3 head-25 failure was already documented, so its improvement there is not independent evidence.
- **Dashboard browser check:** `tools/capture_screenshots.py --batch` covered 14 page views (2 test cases × 7 pages) plus the 4 tabs of a real 4-photo batch run. It found 0 exceptions, 0 error alerts, 0 console errors and 0 broken images (`outputs/screenshots/page_checks.json`). The first capture found two bugs, both fixed before this run:
  - the SQLite connection was shared across Streamlit threads; it is now one connection per script thread;
  - the batch drill-down used wrong row keys.

## Live dashboard (static site)

- `site/index.html` is a self-contained page (about 1.3 MB) built by `python tools/build_live_site.py`. It holds the 5 supplied photos, with the image analysis precomputed by the Python engine.
- The decision layer (verification, geometric tolerances, AQI) runs in the browser as a JavaScript port (`site/engine.js`). Moving a threshold or tolerance updates the verdicts, outlines, grade and component table live.
- **Parity:** `node tools/check_site_parity.js` compares the port with Python over 24 settings × 5 photos: 4,968 comparisons, 0 mismatches. The build refuses to write the page if any mismatch exists.
- **Hosting:**
  - Locally with `run.bat site` at http://localhost:8600; this uses Python's built-in HTTP server, bound to 127.0.0.1 only.
  - A copy was also published as a private claude.ai artifact.
  - Public on GitHub Pages at https://dipsitarout.github.io/inspectai-live/, served from the `gh-pages` branch, which holds only `index.html` and `.nojekyll`.
  - The Streamlit workstation is deployed on Streamlit Community Cloud at https://inspectai-dipsitarout.streamlit.app/ (from `main`, `dashboard/app.py`); checked 2026-12-08: TestCase1/BG_00 inspected in 17.7 s. Its history database is ephemeral.
  - 2026-12-15: the hosted app showed Streamlit's "Error running app" page; the platform logs are visible only to the app owner, so the cause is not confirmed. Measured locally, one session peaks at about 1.8 GB against roughly 2.7 GB on the free tier, so running out of memory is the likely cause. The app now has a **hosted mode** (auto-detected on Streamlit Cloud, or `INSPECTAI_HOSTED=1`):
    - one engine run at a time (a process-wide lock), with heap trimming after each run;
    - 4 cached results instead of 24;
    - resolution limited to 35 % or 50 %;
    - batch runs in the app's own engine (1 process, at most 6 uploads).

    Local test of hosted mode: two simultaneous visitors, a 4-photo batch and all 8 pages gave a 2.1 GB peak (Windows working set) and 0 page errors.
  - Same change: an in-process batch used to keep its engine and reuse it at a stale `work_scale`. It is now rebuilt per batch and released; covered by a regression test in `tests/test_batch.py`.
  - The full project is on the `main` branch of https://github.com/dipsitarout/inspectai-live.
  - To update the page: rebuild `site/index.html`, then replace `index.html` on `gh-pages`.
- **Limit:** new photos cannot be inspected on the static page; that needs the Python engine (`run.bat`).

## Open items

1. **`README.md`** was rewritten on 2026-12-08, as authorised: current results, charts (`tools/readme_charts.py`), architecture diagrams and screenshots.
2. **Empty openings close to head size and defaced heads** are not reliably detected. This needs better imaging of the heads or a learned detector (`docs/limitations.md`).
3. **Blur robustness:** blurred photos produce false ABSENT reports. A sharpness gate that sends blurred photos to REVIEW before verification would be a natural next step. It would need its threshold calibrated on calibration data, not on the stress track.
4. **The metrology path has never seen real reference data.**
