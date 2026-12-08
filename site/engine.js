/* InspectAI decision layer, JavaScript port of
   src/verification_engine.py (verify, evidence_score, limiting_stage),
   src/geometric_inspection.py (inspect_geometry, classify),
   src/pipeline.py (overall_status) and src/quality_index.py (assembly_quality).
   It works on evidence measured by the Python engine; it does no image analysis.
   Parity with Python is checked by tools/check_site_parity.js. */
(function (root) {
  const REASONS = {
    EVIDENCE_STRONG: "sufficient visual evidence at the expected location",
    EVIDENCE_WEAK: "expected location reliably inspected; evidence indicates the part is missing",
    EVIDENCE_AMBIGUOUS: "outline only partly supported (possible occlusion, damage, defacement or reflection)",
    NOT_VISIBLE_IN_VIEW: "only anti-aliasing fragments in the CAD mask: occluded in this view",
    CAD_DATA_ISSUE: "JSON component has no pixels in the mask (unresolved CAD-data issue)",
    REGISTRATION_FAILED: "CAD-to-real registration unreliable; no absence verdict possible",
    OUT_OF_FRAME: "expected location mostly outside the photograph",
    REGISTRATION_DEGRADED: "evidence weak but registration not reliable enough to declare ABSENT",
    BELOW_PEERS: "outline evidence clearly weaker than identical parts in the same photo",
    WRONG_SIZE_CANDIDATE: "not verified at CAD size, but a clear outline at a different size (wrong-size part, or an empty hole / opening where the part should be)",
    INNER_OPENING: "strong round edge at clearance-hole size inside the expected part (possible empty bolt hole)",
    ROUND_NOT_HEX: "a round outline explains the edges clearly better than the expected hexagon (possible empty hole or opening)",
    SIZE_INCONSISTENT: "outline fits clearly better at another size than at CAD size (possible empty hole, opening or wrong-size part)",
    OCCLUDED: "outline supported except on one contiguous arc (probable partial occlusion or damage)",
  };
  const STAGES = ["edge_support", "completeness", "edge_vs_peers", "completeness_vs_peers", "size_consistency",
    "inner_opening", "shape_hex_vs_round"];

  // Python round(x, n): round half to even.
  function pyRound(x, n) {
    const m = Math.pow(10, n), y = x * m, f = Math.floor(y), d = y - f;
    let r;
    if (Math.abs(d - 0.5) < 1e-9) r = f % 2 === 0 ? f : f + 1; else r = Math.round(y);
    return r / m;
  }
  const lin = (v, lo, hi) => Math.max(0, Math.min(1, (v - lo) / Math.max(1e-9, hi - lo)));
  const linDown = (v, lo, ref) => Math.max(0, Math.min(1, (lo - v) / Math.max(1e-9, lo - ref)));
  const set = (v) => v !== null && v !== undefined;

  function sizeGain(ev) {
    return set(ev.size_edge_support) ? Math.max(0, ev.size_edge_support - ev.edge_support) : 0;
  }

  function evidenceScore(ev, c) {
    const parts = {
      edge_support: lin(ev.edge_support, c.edge_floor, c.edge_ref),
      completeness: lin(ev.geometry, c.completeness_floor, c.completeness_ref),
    };
    if (set(ev.peer_edge_support) && set(ev.peer_geometry)) {
      parts.edge_vs_peers = lin(ev.edge_support / Math.max(ev.peer_edge_support, 1e-3), c.peer_floor, c.peer_ref);
      parts.completeness_vs_peers = lin(ev.geometry / Math.max(ev.peer_geometry, 1e-3), c.peer_floor, c.peer_ref);
    }
    if (set(c.size_gain_ref) && set(c.size_gain_floor)) parts.size_consistency = linDown(sizeGain(ev), c.size_gain_floor, c.size_gain_ref);
    if (set(ev.inner_support) && set(c.inner_ref) && set(c.inner_floor)) parts.inner_opening = linDown(ev.inner_support, c.inner_floor, c.inner_ref);
    if (set(ev.hexness) && set(c.shape_ref) && set(c.shape_floor)) parts.shape_hex_vs_round = lin(ev.hexness, c.shape_floor, c.shape_ref);
    const score = Math.min(...Object.values(parts));
    const contrib = {};
    for (const k in parts) contrib[k] = pyRound(parts[k], 4);
    return [score, contrib];
  }

  function limitingStage(contrib) {
    let best = null;
    for (const k in contrib) if (STAGES.includes(k) && (best === null || contrib[k] < contrib[best])) best = k;
    return best;
  }

  function verify(comp, reg, c) {
    const V = (status, reason, score, conf, contrib) => ({ status, reason, score, conf, contrib: contrib || {} });
    if (comp.visibility === "EMPTY") return V("UNCERTAIN", "CAD_DATA_ISSUE", null, null);
    const ev = comp.ev;
    if (comp.visibility === "FRINGE_ONLY" || !ev) return V("UNCERTAIN", "NOT_VISIBLE_IN_VIEW", null, null);
    const [score, contrib] = evidenceScore(ev, c);
    const strongest = Math.max(contrib.edge_support, contrib.completeness);
    contrib.strongest_cue = pyRound(strongest, 4);
    if (reg.status === "FAILED") return V("UNCERTAIN", "REGISTRATION_FAILED", score, null, contrib);
    if (ev.in_frame < c.min_in_frame) return V("UNCERTAIN", "OUT_OF_FRAME", score, null, contrib);
    const rel = reg.reliability, out = Object.assign({}, contrib);
    if (score >= c.present_threshold) return V("PRESENT", "EVIDENCE_STRONG", score, score * rel, out);
    const stage = limitingStage(contrib);
    out.limiting_stage = stage;
    const off = ev.measured_scale < c.nominal_scale_range[0] || ev.measured_scale > c.nominal_scale_range[1];
    if (set(ev.size_edge_support) && set(ev.size_geometry) && off) {
      const g = Math.min(lin(ev.size_edge_support, c.edge_floor, c.edge_ref), lin(ev.size_geometry, c.completeness_floor, c.completeness_ref));
      out.at_measured_size = pyRound(g, 4);
      if (g >= c.present_threshold) return V("UNCERTAIN", "WRONG_SIZE_CANDIDATE", score, null, out);
    }
    if (strongest <= c.absent_threshold) {
      if (rel >= c.min_reliability_for_absent && reg.status === "RELIABLE") return V("ABSENT", "EVIDENCE_WEAK", score, (1 - strongest) * rel, out);
      return V("UNCERTAIN", "REGISTRATION_DEGRADED", score, null, out);
    }
    let reason;
    if (stage === "inner_opening") reason = "INNER_OPENING";
    else if (stage === "shape_hex_vs_round") reason = "ROUND_NOT_HEX";
    else if (stage === "size_consistency") reason = "SIZE_INCONSISTENT";
    else if (stage === "edge_vs_peers" || stage === "completeness_vs_peers") reason = "BELOW_PEERS";
    else {
      const uns = 1 - ev.geometry;
      reason = uns >= c.occlusion_min_unsupported && ev.largest_gap >= c.occlusion_arc_share * uns ? "OCCLUDED" : "EVIDENCE_AMBIGUOUS";
    }
    return V("UNCERTAIN", reason, score, null, out);
  }

  const relDev = (r, e) => Math.abs(r - e) / e * 100;

  function inspectGeometry(comp, v, tol, reg) {
    const wrong = v.reason === "WRONG_SIZE_CANDIDATE";
    const d = comp.det;
    if (!d || (v.status !== "PRESENT" && !wrong) || reg.status === "FAILED") return { status: "NOT_MEASURED" };
    const pos = Math.hypot(d.det_c[0] - d.exp_c[0], d.det_c[1] - d.exp_c[1]);
    const dd = relDev(Math.hypot(d.det_wh[0], d.det_wh[1]), Math.hypot(d.exp_wh[0], d.exp_wh[1]));
    const pw = pos > tol.position_tol_px, dw = dd > tol.dimension_tol_pct;
    const status = pw && dw ? "POSITION_AND_DIMENSION_WARNING" : pw ? "POSITION_WARNING" : dw ? "DIMENSION_WARNING" : "WITHIN_TOLERANCE";
    return { status, pos, dd, wd: relDev(d.det_wh[0], d.exp_wh[0]), hd: relDev(d.det_wh[1], d.exp_wh[1]) };
  }

  const gfun = (r, z) => (r <= 1 ? 1 : Math.max(0, 1 - (r - 1) / Math.max(1e-9, z - 1)));

  function quality(rows, reg, tol, q) {
    const n = rows.length;
    const absent = rows.filter((r) => r.v.status === "ABSENT");
    const unc = rows.filter((r) => r.v.status === "UNCERTAIN");
    const measured = rows.filter((r) => r.g.status !== "NOT_MEASURED");
    const warned = measured.filter((r) => r.g.status !== "WITHIN_TOLERANCE");
    const findings = [];
    for (const r of absent) findings.push({ severity: "CRITICAL", id: r.id, name: r.name, text: "missing: " + REASONS[r.v.reason] });
    for (const r of unc) findings.push({ severity: "MAJOR", id: r.id, name: r.name, text: "needs review: " + REASONS[r.v.reason] });
    for (const r of warned) {
      const p = [];
      if (r.g.pos > tol.position_tol_px) p.push(`position off by ${Math.round(r.g.pos)} px (tol ${tol.position_tol_px})`);
      if (Math.abs(r.g.dd) > tol.dimension_tol_pct) p.push(`size off by +${r.g.dd.toFixed(1)} % (tol ${tol.dimension_tol_pct} %)`);
      findings.push({ severity: "MINOR", id: r.id, name: r.name, text: p.join("; ") || r.g.status });
    }
    if (reg.status === "FAILED" || n === 0) return { aqi: null, raw: null, grade: "NOT ASSESSABLE", gate: n ? "registration failed" : "no inspectable component", sub: {}, findings };
    const z = q.zero_at_tolerance_multiple;
    const P = 1 - absent.length / n, C = 1 - unc.length / n;
    const pos = measured.map((r) => gfun(r.g.pos / tol.position_tol_px, z));
    const dim = measured.map((r) => gfun(Math.abs(r.g.dd) / tol.dimension_tol_pct, z));
    const mean = (a) => (a.length ? a.reduce((s, x) => s + x, 0) / a.length : 1);
    const Pos = mean(pos), Dim = mean(dim), R = reg.reliability;
    const raw = 100 * P * C * Pos * Dim * R;
    let grade, gate, cap;
    if (absent.length) [grade, gate, cap] = ["REJECT", `${absent.length} component(s) missing`, q.reject_cap];
    else if (unc.length || reg.status !== "RELIABLE") {
      const why = unc.length ? [`${unc.length} component(s) need review`] : [];
      if (reg.status !== "RELIABLE") why.push(`registration ${reg.status}`);
      [grade, gate, cap] = ["REVIEW", why.join("; "), q.review_cap];
    } else if (warned.length) [grade, gate, cap] = ["ACCEPT WITH DEVIATIONS", `${warned.length} geometric warning(s)`, q.deviation_cap];
    else [grade, gate, cap] = ["ACCEPT", "all inspectable components verified within tolerance", 100];
    return { aqi: pyRound(Math.min(raw, cap), 1), raw: pyRound(raw, 1), grade, gate,
      sub: { presence: P, certainty: C, position: Pos, dimension: Dim, registration: R }, findings };
  }

  // photo: exported photo record; vcfg / tol / q: config objects (Python field names).
  function decide(photo, vcfg, tol, q) {
    const reg = photo.reg;
    const rows = photo.components.map((comp) => {
      const v = verify(comp, reg, vcfg);
      return { id: comp.id, name: comp.name, comp, v, g: inspectGeometry(comp, v, tol, reg) };
    });
    const counts = {
      inspectable: rows.length,
      present: rows.filter((r) => r.v.status === "PRESENT").length,
      absent: rows.filter((r) => r.v.status === "ABSENT").length,
      uncertain: rows.filter((r) => r.v.status === "UNCERTAIN").length,
      geometric_warnings: rows.filter((r) => r.g.status !== "WITHIN_TOLERANCE" && r.g.status !== "NOT_MEASURED").length,
    };
    const overall = reg.status === "FAILED" ? "INCONCLUSIVE - REGISTRATION FAILED"
      : counts.absent ? "FAIL - MISSING COMPONENTS" : counts.uncertain ? "REVIEW REQUIRED"
      : counts.geometric_warnings ? "PASS WITH GEOMETRIC WARNINGS" : "PASS";
    return { rows, counts, overall, quality: quality(rows, reg, tol, q) };
  }

  root.InspectEngine = { decide, verify, REASONS, STAGES, pyRound };
})(typeof module !== "undefined" ? module.exports : window);
