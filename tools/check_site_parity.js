// Checks that site/engine.js reproduces the Python decision layer exactly.
// Input: outputs/site_parity.json, written by tools/build_live_site.py.
//   node tools/check_site_parity.js
const fs = require("fs");
const path = require("path");
const { InspectEngine } = require(path.join(__dirname, "..", "site", "engine.js"));

const P = JSON.parse(fs.readFileSync(path.join(__dirname, "..", "outputs", "site_parity.json"), "utf8"));
const photos = Object.fromEntries(P.photos.map((p) => [`${p.case}/${p.photo}`, p]));
let checks = 0;
const bad = [];
for (const c of P.cases) {
  const s = c.settings;
  const v = Object.assign({}, P.config.verification, { present_threshold: s.present_threshold, absent_threshold: s.absent_threshold });
  const t = Object.assign({}, P.config.tolerance, { position_tol_px: s.position_tol_px, dimension_tol_pct: s.dimension_tol_pct });
  const r = InspectEngine.decide(photos[c.photo], v, t, P.config.quality);
  const where = `${c.photo} ${JSON.stringify(s)}`;
  const cmp = (what, js, py) => { checks++; if (js !== py) bad.push(`${where} ${what}: js=${js} py=${py}`); };
  cmp("overall", r.overall, c.overall);
  cmp("grade", r.quality.grade, c.grade);
  cmp("aqi", r.quality.aqi, c.aqi);
  for (const row of r.rows) {
    const py = c.components[String(row.id)];
    if (!py) { bad.push(`${where} component ${row.id} missing in Python output`); continue; }
    cmp(`#${row.id} status`, row.v.status, py[0]);
    cmp(`#${row.id} reason`, row.v.reason, py[1]);
    cmp(`#${row.id} geometry`, row.g.status, py[2]);
  }
}
console.log(`${P.cases.length} settings x photo cases, ${checks} comparisons, ${bad.length} mismatches`);
bad.slice(0, 20).forEach((b) => console.log("MISMATCH", b));
process.exit(bad.length ? 1 : 0);
