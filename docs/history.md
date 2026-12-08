# Inspection history, approvals and audit trail

`src/history.py` turns single inspections into a quality record: every inspection can be stored, compared,
approved or rejected by a named person, and traced back to the exact photo, configuration and engine version.

## Where data lives

SQLite file `history/inspectai.sqlite` (override with the `INSPECTAI_DB` environment variable).

- **CLI:** `python main.py` records every inspection it runs. Use `--operator` and `--station` to attribute it, or
  `--no-history` to skip recording.
- **Dashboard:** recording is an explicit action ("Record this inspection" on the Overview page), never automatic
  on a rerun.
- **Batch:** `python main.py --batch … --case …` records every photo inspected without error (source
  `batch:<batch id>`); the dashboard's Batch Inspection page records only on "Record … inspection(s)".
- **Evaluation and tests:** these runs are never recorded.

## Data model (schema v1)

| Table | Content | Mutability |
|---|---|---|
| `inspections` | One row per inspection. Holds the IDs and file names, plus SHA-256 hashes of the photo pixels and the configuration. Also: engine version, overall status, AQI, grade, gate, registration, counts, timing, operator, station, source, whether approval is required, and the full JSON report. | insert only |
| `component_results` | Per component: status, reason, score, confidence, pixel deviations, geometric status, and mm values if calibrated. | insert only |
| `audit_events` | `RECORDED`, `APPROVED`, `REJECTED`, `REOPENED` and `COMMENT` events, each with a per-inspection sequence number, actor, comment, `prev_hash` and `hash`. | insert only |
| `schema_version` | Applied migrations. | insert only |

The approval state is derived from the events and is never stored as a mutable flag:

- **`NOT_REQUIRED`:** grade ACCEPT or ACCEPT WITH DEVIATIONS.
- **`PENDING`:** grade REVIEW, REJECT or NOT ASSESSABLE, until a decision is recorded.
- **`APPROVED` / `REJECTED`:** the latest decision.
- **`REOPENED`:** returns the inspection to `PENDING`.

Every decision needs a named person and a comment.

**Tamper evidence.** Each event's hash covers its own content and the previous event's hash.
`HistoryStore.verify_chain()` (CLI `--verify-audit`, and the dashboard KPI) recomputes every chain. A row edited or
deleted directly in the database is reported. This makes tampering *detectable*, not impossible: for stronger
guarantees, ship events to write-once storage or sign them (see below).

## What an engineer can do

| Need | API | CLI | Dashboard (History & approvals) |
|---|---|---|---|
| View previous inspections | `list(test_case, grade, approval, since)` | `--history-list` | Inspections tab, with filters |
| Compare two runs | `compare(a, b)` | — | Compare runs tab |
| Recurring / frequently missing parts | `defect_frequency()`, `recurring_defects(min_count)` | `--history-defects` | Recurring defects tab |
| Download reports | `export_report(id)` (JSON, with audit trail), `export_csv(rows)` | `--history-export ID` | download buttons |
| Assemblies awaiting manual approval | `pending_approvals()` | `--history-pending` | Approvals tab |
| Record a decision | `decide(id, actor, decision, comment)` | `--decide ID --decision … --actor … --comment …` | Approvals tab, form |
| Audit trail | `events(id)`, `verify_chain()` | `--verify-audit` | record view, KPI |

## Migration path to PostgreSQL

The schema was written for portability:

- Only TEXT, INTEGER and REAL types are used.
- Primary keys are explicit (UUID text or composite keys). There is no AUTOINCREMENT or SERIAL.
- Joins and aggregates are ANSI.
- Every statement uses `?` placeholders and passes through `HistoryStore._sql`, which rewrites them to `%s` for
  `format`-style drivers.

The steps are:

1. `pip install psycopg[binary]`, then create a database and a role.
2. `HistoryStore(connection=psycopg.connect(url), paramstyle="format")`. The same numbered migrations run on first
   connection.
3. Copy existing data table by table (for example `sqlite3 .dump`, or a small script that reads `list()` /
   `components()` / `events()` and inserts them). Run `verify_chain()` afterwards: the hashes do not depend on the
   database.
4. Production additions that SQLite does not need:
   - roles that grant `INSERT`/`SELECT` but not `UPDATE`/`DELETE` on the three tables
   - a `BEFORE UPDATE OR DELETE` trigger that raises
   - authenticated actors (SSO) instead of free-text names
   - storage of photos and annotated images in object storage, keyed by `image_sha256`

Only the SQLite path is implemented and tested (`tests/test_history.py`). The PostgreSQL path is a documented
design and has not been run.
