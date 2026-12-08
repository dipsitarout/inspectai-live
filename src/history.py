"""Inspection history, approvals and audit trail (quality-management layer).

Storage: SQLite (standard library) at ``history/inspectai.sqlite`` by default,
or the path in the ``INSPECTAI_DB`` environment variable.

Design rules
------------
* **Append-only.** An inspection and its component results are written once
  and never updated or deleted through this API. Decisions about an
  inspection (manual approval / rejection, comments, re-opening) are
  *events*; the current approval state is derived from them.
* **Audit trail with tamper evidence.** Every event stores the SHA-256 of its
  own content chained to the previous event of the same inspection
  (``prev_hash``). ``verify_chain`` recomputes the chain; any edit or deletion
  made directly in the database breaks it.
* **Traceability.** Each record keeps the SHA-256 of the photograph's pixels
  and of the configuration, the engine version, the CAD / mask / JSON file
  names, operator and station, and the full JSON report.
* **Approval workflow.** ACCEPT -> no approval needed. REVIEW, REJECT and NOT
  ASSESSABLE -> ``PENDING`` until a named person records a decision with a
  comment: APPROVED (released after review) or REJECTED (rework / scrap).
  Decisions can be re-opened, which is itself an audited event.

Portability (migration path to PostgreSQL)
-----------------------------------------
The schema uses only TEXT / INTEGER / REAL / DOUBLE PRECISION-compatible
types, explicit primary keys (no AUTOINCREMENT / SERIAL) and ANSI SQL. All
statements are written with ``?`` placeholders and pass through ``_sql``,
which converts them for ``%s`` drivers (psycopg). Migrations are numbered
and recorded in ``schema_version``. Moving to PostgreSQL means providing a
psycopg connection to ``HistoryStore(connection=..., paramstyle="format")``
and running the same migrations; see ``docs/history.md``.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .config import PROJECT_ROOT

DEFAULT_DB = PROJECT_ROOT / "history" / "inspectai.sqlite"

MIGRATIONS: list[tuple[int, str, list[str]]] = [
    (1, "initial schema", [
        """CREATE TABLE inspections (
            inspection_id TEXT PRIMARY KEY,
            created_utc TEXT NOT NULL,
            test_case TEXT NOT NULL,
            real_image TEXT NOT NULL,
            image_sha256 TEXT,
            cad_file TEXT, mask_file TEXT, json_file TEXT,
            engine_version TEXT NOT NULL,
            config_sha256 TEXT NOT NULL,
            overall_status TEXT NOT NULL,
            aqi REAL, aqi_grade TEXT NOT NULL, aqi_gate TEXT,
            registration_status TEXT, registration_reliability REAL,
            n_inspectable INTEGER, n_present INTEGER, n_absent INTEGER, n_uncertain INTEGER,
            n_geometric_warnings INTEGER,
            processing_s REAL,
            operator TEXT NOT NULL, station TEXT, source TEXT NOT NULL,
            approval_required INTEGER NOT NULL,
            report_json TEXT NOT NULL
        )""",
        "CREATE INDEX ix_inspections_case ON inspections (test_case, created_utc)",
        """CREATE TABLE component_results (
            inspection_id TEXT NOT NULL,
            stencil INTEGER NOT NULL,
            name TEXT, family TEXT, kind TEXT, visibility TEXT,
            status TEXT NOT NULL, reason TEXT,
            score REAL, confidence REAL,
            position_dev_px REAL, dimension_dev_pct REAL, geometric_status TEXT, final_result TEXT,
            position_dev_mm REAL, position_u_mm REAL, dimension_dev_mm REAL, dimension_u_mm REAL,
            PRIMARY KEY (inspection_id, stencil)
        )""",
        "CREATE INDEX ix_components_status ON component_results (status)",
        """CREATE TABLE audit_events (
            event_id TEXT PRIMARY KEY,
            inspection_id TEXT NOT NULL,
            seq INTEGER NOT NULL,
            ts_utc TEXT NOT NULL,
            actor TEXT NOT NULL,
            action TEXT NOT NULL,
            comment TEXT,
            prev_hash TEXT NOT NULL,
            hash TEXT NOT NULL,
            UNIQUE (inspection_id, seq)
        )""",
    ]),
]
ACTIONS = ("RECORDED", "APPROVED", "REJECTED", "COMMENT", "REOPENED")
GENESIS = "0" * 64


class HistoryError(RuntimeError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def image_sha256(img: np.ndarray | None = None, path: Path | None = None) -> str | None:
    """Hash of the decoded pixels (format-independent) or of the file."""
    if img is not None:
        h = hashlib.sha256()
        h.update(str(img.shape).encode())
        h.update(np.ascontiguousarray(img).tobytes())
        return h.hexdigest()
    if path is not None and Path(path).exists():
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return None


def _event_hash(e: dict) -> str:
    payload = json.dumps({k: e[k] for k in ("event_id", "inspection_id", "seq", "ts_utc", "actor", "action",
                                            "comment", "prev_hash")}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


@dataclass
class Approval:
    state: str  # NOT_REQUIRED | PENDING | APPROVED | REJECTED
    by: str | None = None
    at: str | None = None
    comment: str | None = None


class HistoryStore:
    def __init__(self, path: Path | str | None = None, connection=None, paramstyle: str = "qmark"):
        if connection is None:
            p = Path(path or os.environ.get("INSPECTAI_DB") or DEFAULT_DB)
            p.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(str(p), timeout=30)
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA foreign_keys=ON")
            self.path = p
        else:
            self.path = None
        self.con = connection
        self.paramstyle = paramstyle
        self._migrate()

    # ------------------------------------------------------------- plumbing
    def _sql(self, q: str) -> str:
        return q.replace("?", "%s") if self.paramstyle == "format" else q

    def _exec(self, q: str, params=()):
        cur = self.con.cursor()
        cur.execute(self._sql(q), params)
        return cur

    def _rows(self, q: str, params=()) -> list[dict]:
        cur = self._exec(q, params)
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]

    def _migrate(self) -> None:
        self._exec("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER PRIMARY KEY, "
                   "description TEXT NOT NULL, applied_utc TEXT NOT NULL)")
        done = {r["version"] for r in self._rows("SELECT version FROM schema_version")}
        for v, desc, stmts in MIGRATIONS:
            if v in done:
                continue
            for s in stmts:
                self._exec(s)
            self._exec("INSERT INTO schema_version (version, description, applied_utc) VALUES (?, ?, ?)",
                       (v, desc, _now()))
        self.con.commit()

    @property
    def schema_version(self) -> int:
        return max(r["version"] for r in self._rows("SELECT version FROM schema_version"))

    def close(self) -> None:
        self.con.close()

    # --------------------------------------------------------------- writing
    def _append_event(self, inspection_id: str, actor: str, action: str, comment: str | None) -> dict:
        if action not in ACTIONS:
            raise HistoryError(f"unknown action {action!r}")
        last = self._rows("SELECT seq, hash FROM audit_events WHERE inspection_id = ? ORDER BY seq DESC LIMIT 1",
                          (inspection_id,))
        seq, prev = (last[0]["seq"] + 1, last[0]["hash"]) if last else (1, GENESIS)
        e = {"event_id": uuid.uuid4().hex, "inspection_id": inspection_id, "seq": seq, "ts_utc": _now(),
             "actor": actor, "action": action, "comment": comment, "prev_hash": prev}
        e["hash"] = _event_hash(e)
        self._exec("INSERT INTO audit_events (event_id, inspection_id, seq, ts_utc, actor, action, comment, "
                   "prev_hash, hash) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                   tuple(e[k] for k in ("event_id", "inspection_id", "seq", "ts_utc", "actor", "action", "comment",
                                        "prev_hash", "hash")))
        return e

    def record(self, result, *, operator: str, source: str, station: str | None = None,
               image: np.ndarray | None = None, image_path: Path | None = None,
               inspection_id: str | None = None) -> str:
        """Store one inspection (append-only). Returns its inspection id."""
        from . import __version__
        from .quality_index import assembly_quality
        from .report_generator import result_tolerance, to_dict

        if not operator:
            raise HistoryError("an operator name is required for traceability")
        rep = to_dict(result)
        rep["components"] = result.rows
        q = assembly_quality(result, result_tolerance(result))
        c = result.counts()
        cfg_hash = hashlib.sha256(json.dumps(result.config, sort_keys=True, default=str).encode()).hexdigest()
        iid = inspection_id or (f"INS-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-"
                                f"{uuid.uuid4().hex[:6].upper()}")
        need = q.grade != "ACCEPT" and q.grade != "ACCEPT WITH DEVIATIONS"
        try:
            self._exec(
                "INSERT INTO inspections (inspection_id, created_utc, test_case, real_image, image_sha256, cad_file, "
                "mask_file, json_file, engine_version, config_sha256, overall_status, aqi, aqi_grade, aqi_gate, "
                "registration_status, registration_reliability, n_inspectable, n_present, n_absent, n_uncertain, "
                "n_geometric_warnings, processing_s, operator, station, source, approval_required, report_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (iid, _now(), result.test_case, result.real_file, image_sha256(image, image_path),
                 result.cad_file, result.mask_file, result.json_file, __version__, cfg_hash,
                 result.overall_status, q.aqi, q.grade, q.gate, result.registration.status.value,
                 float(result.registration.reliability), c["expected_visible"], c["present"], c["absent"],
                 c["uncertain"], c["geometric_warnings"], float(result.timings.get("total", 0.0)),
                 operator, station, source, int(need), json.dumps(rep, default=_json_default)))
            for r, cr in zip(result.rows, result.components):
                self._exec(
                    "INSERT INTO component_results (inspection_id, stencil, name, family, kind, visibility, status, "
                    "reason, score, confidence, position_dev_px, dimension_dev_pct, geometric_status, final_result, "
                    "position_dev_mm, position_u_mm, dimension_dev_mm, dimension_u_mm) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (iid, r["component_id"], r["component_name"], r["family"], r["kind"], r["cad_visibility"],
                     r["detection_status"] if cr.component.inspectable else "NOT_INSPECTABLE", cr.verdict.reason.name,
                     r["evidence_score"], r["confidence"], r["position_dev_px"], r["dimension_dev_pct"],
                     r["geometric_status"], r["final_result"], r.get("position_dev_mm"), r.get("position_U_mm"),
                     r.get("dimension_dev_mm"), r.get("dimension_U_mm")))
            self._append_event(iid, operator, "RECORDED",
                               f"{q.grade}; AQI {q.aqi}; {q.gate}" + ("; approval required" if need else ""))
            self.con.commit()
        except Exception:
            self.con.rollback()
            raise
        return iid

    def decide(self, inspection_id: str, actor: str, decision: str, comment: str) -> dict:
        """Record a manual decision (APPROVED / REJECTED / REOPENED / COMMENT)."""
        if decision not in ("APPROVED", "REJECTED", "REOPENED", "COMMENT"):
            raise HistoryError(f"decision must be APPROVED, REJECTED, REOPENED or COMMENT, not {decision!r}")
        if not actor or not actor.strip():
            raise HistoryError("a named person is required for a decision")
        if not comment or not comment.strip():
            raise HistoryError("a comment is required for every decision")
        insp = self.get(inspection_id)
        if insp is None:
            raise HistoryError(f"unknown inspection {inspection_id}")
        state = self.approval(inspection_id).state
        if decision in ("APPROVED", "REJECTED") and state not in ("PENDING",):
            raise HistoryError(f"inspection is {state}; re-open it before deciding again")
        if decision == "REOPENED" and state not in ("APPROVED", "REJECTED"):
            raise HistoryError(f"only decided inspections can be re-opened (state {state})")
        try:
            e = self._append_event(inspection_id, actor.strip(), decision, comment.strip())
            self.con.commit()
        except Exception:
            self.con.rollback()
            raise
        return e

    # --------------------------------------------------------------- reading
    def get(self, inspection_id: str) -> dict | None:
        r = self._rows("SELECT * FROM inspections WHERE inspection_id = ?", (inspection_id,))
        if not r:
            return None
        d = r[0]
        d["approval"] = self.approval(inspection_id).__dict__
        return d

    def components(self, inspection_id: str) -> list[dict]:
        return self._rows("SELECT * FROM component_results WHERE inspection_id = ? ORDER BY stencil",
                          (inspection_id,))

    def events(self, inspection_id: str) -> list[dict]:
        return self._rows("SELECT * FROM audit_events WHERE inspection_id = ? ORDER BY seq", (inspection_id,))

    def approval(self, inspection_id: str) -> Approval:
        r = self._rows("SELECT approval_required FROM inspections WHERE inspection_id = ?", (inspection_id,))
        if not r:
            raise HistoryError(f"unknown inspection {inspection_id}")
        if not r[0]["approval_required"]:
            return Approval("NOT_REQUIRED")
        state = Approval("PENDING")
        for e in self.events(inspection_id):
            if e["action"] in ("APPROVED", "REJECTED"):
                state = Approval(e["action"], e["actor"], e["ts_utc"], e["comment"])
            elif e["action"] == "REOPENED":
                state = Approval("PENDING", e["actor"], e["ts_utc"], e["comment"])
        return state

    def list(self, test_case: str | None = None, grade: str | None = None, approval: str | None = None,
             since: str | None = None, limit: int = 500) -> list[dict]:
        q = ("SELECT inspection_id, created_utc, test_case, real_image, overall_status, aqi, aqi_grade, "
             "n_inspectable, n_present, n_absent, n_uncertain, n_geometric_warnings, registration_status, "
             "operator, station, source, engine_version, approval_required, image_sha256 FROM inspections WHERE 1=1")
        p: list = []
        if test_case:
            q += " AND test_case = ?"
            p.append(test_case)
        if grade:
            q += " AND aqi_grade = ?"
            p.append(grade)
        if since:
            q += " AND created_utc >= ?"
            p.append(since)
        q += " ORDER BY created_utc DESC, inspection_id DESC LIMIT ?"
        p.append(int(limit))
        rows = self._rows(q, tuple(p))
        for r in rows:
            r["approval"] = self.approval(r["inspection_id"]).state
        if approval:
            rows = [r for r in rows if r["approval"] == approval]
        return rows

    def pending_approvals(self) -> list[dict]:
        return self.list(approval="PENDING")

    def compare(self, id_a: str, id_b: str) -> list[dict]:
        """Component-by-component difference between two inspections."""
        a = {r["stencil"]: r for r in self.components(id_a)}
        b = {r["stencil"]: r for r in self.components(id_b)}
        out = []
        for s in sorted(set(a) | set(b)):
            ra, rb = a.get(s, {}), b.get(s, {})
            pa, pb = ra.get("position_dev_px"), rb.get("position_dev_px")
            out.append({"stencil": s, "name": ra.get("name") or rb.get("name"),
                        "status_a": ra.get("status"), "status_b": rb.get("status"),
                        "changed": ra.get("status") != rb.get("status"),
                        "position_dev_px_a": pa, "position_dev_px_b": pb,
                        "position_change_px": None if pa is None or pb is None else round(pb - pa, 2),
                        "geometric_a": ra.get("geometric_status"), "geometric_b": rb.get("geometric_status")})
        return out

    def defect_frequency(self, test_case: str | None = None) -> list[dict]:
        """Per component: how often it was missing / sent to review across inspections."""
        q = ("SELECT i.test_case AS test_case, c.stencil AS stencil, c.name AS name, COUNT(*) AS n_inspections, "
             "SUM(CASE WHEN c.status = 'ABSENT' THEN 1 ELSE 0 END) AS n_absent, "
             "SUM(CASE WHEN c.status = 'UNCERTAIN' THEN 1 ELSE 0 END) AS n_review, "
             "SUM(CASE WHEN c.geometric_status LIKE '%WARNING%' THEN 1 ELSE 0 END) AS n_geometric_warnings "
             "FROM component_results c JOIN inspections i ON i.inspection_id = c.inspection_id "
             "WHERE c.status <> 'NOT_INSPECTABLE'")
        p: tuple = ()
        if test_case:
            q += " AND i.test_case = ?"
            p = (test_case,)
        q += " GROUP BY i.test_case, c.stencil, c.name"
        rows = self._rows(q, p)
        for r in rows:
            n = r["n_inspections"]
            r["absent_rate"] = round(r["n_absent"] / n, 4) if n else None
            r["review_rate"] = round(r["n_review"] / n, 4) if n else None
        rows.sort(key=lambda r: (-r["n_absent"], -r["n_review"], r["test_case"], r["stencil"]))
        return rows

    def recurring_defects(self, min_count: int = 2) -> list[dict]:
        return [r for r in self.defect_frequency() if r["n_absent"] + r["n_review"] >= min_count]

    def verify_chain(self, inspection_id: str | None = None) -> list[dict]:
        """Recompute every audit chain. Returns the problems found (empty = intact)."""
        ids = [inspection_id] if inspection_id else [
            r["inspection_id"] for r in self._rows("SELECT inspection_id FROM inspections")]
        problems = []
        for iid in ids:
            prev, expected_seq = GENESIS, 1
            evs = self.events(iid)
            if not evs or evs[0]["action"] != "RECORDED":
                problems.append({"inspection_id": iid, "problem": "missing RECORDED event"})
            for e in evs:
                if e["seq"] != expected_seq:
                    problems.append({"inspection_id": iid, "problem": f"sequence gap at {e['seq']}"})
                if e["prev_hash"] != prev:
                    problems.append({"inspection_id": iid, "problem": f"broken link at event {e['seq']}"})
                if _event_hash(e) != e["hash"]:
                    problems.append({"inspection_id": iid, "problem": f"event {e['seq']} content altered"})
                prev, expected_seq = e["hash"], e["seq"] + 1
        return problems

    # ---------------------------------------------------------------- export
    def export_report(self, inspection_id: str) -> str:
        """Full traceable record: report, components, approval state and audit trail."""
        d = self.get(inspection_id)
        if d is None:
            raise HistoryError(f"unknown inspection {inspection_id}")
        rep = json.loads(d.pop("report_json"))
        return json.dumps({"inspection": d, "report": rep, "components": self.components(inspection_id),
                           "audit_trail": self.events(inspection_id),
                           "audit_chain_problems": self.verify_chain(inspection_id)}, indent=2, default=str)

    def export_csv(self, rows: list[dict]) -> str:
        if not rows:
            return ""
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
        return buf.getvalue()


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, tuple):
        return list(o)
    return str(o)
