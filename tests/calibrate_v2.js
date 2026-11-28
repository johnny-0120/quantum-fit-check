// Calibration v2 for classification protocol cls-v2-nested (2026-11-21). Fixed BEFORE running:
//  * sets "existing" = the same 20 data sets as calibration v1 (tests/calibrate.js @ 1b69fc6: same generators and seeds);
//  * set  "holdout"  = 12 new classification data sets with seeds never used during development or tuning
//    (CDN seeds 5–8, linear 3–4, circles 3–4, planted 5–8), same generators and sizes;
//  * classification: E.analyzeCls defaults (5-fold × 3 outer, 3-fold inner, 6 qubits, maxN 240, seed 23);
//    green = one-sided p(quantum better) < 0.05 AND mean difference ≥ 1 point; red = p(classical better) < 0.05.
//  * distribution learning: method unchanged in this round; the same 8 data sets are rerun for the record.
// Results are kept whatever they are. Usage: node tests/calibrate_v2.js  → tests/calibration_v2.json (~30 min)
const E = require('../engine.js'); const fs = require('fs'); const { execSync } = require('child_process');
const out = []; const t0 = Date.now(); let commit = ''; try { commit = execSync('git rev-parse HEAD', { cwd: __dirname }).toString().trim(); } catch (e) {}
const csv = (header, rows) => [header.join(',')].concat(rows.map(r => r.join(','))).join('\n');
const gauss = r => { let u = 0; while (!u) u = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r()); };
function runCls(name, group, set, text) { const t = E.parseCSV(text); const P = E.prepareCls(t, t.header.length - 1); const t1 = Date.now(); const r = E.analyzeCls(P, () => {});
  out.push({ task: 'cls', group, set, name, level: r.verdict.level, q: r.quantum.mean, c: r.classical.mean, diff: r.diffMean, ci: r.test.ci, effect: r.test.effect, t: r.test.t, pQ: r.test.pGreater, pC: r.test.pLess,
    qPicks: r.quantum.picks, cPicks: r.classical.picks, diffs: r.diffs, models: r.models.map(m => ({ name: m.name, kind: m.kind, mean: m.mean, scores: m.scores })), seconds: (Date.now() - t1) / 1000 });
  console.log(set, group, name, r.verdict.level, 'Q', (r.quantum.mean * 100).toFixed(1), 'C', (r.classical.mean * 100).toFixed(1), 'pQ', r.test.pGreater.toFixed(3), ((Date.now() - t0) / 1000).toFixed(0) + 's'); }
function runGen(name, group, set, text) { const t = E.parseCSV(text); const r = E.analyzeGen(E.prepareGen(t, null), () => {}); out.push({ task: 'gen', group, set, name, level: r.verdict.level, best_q: r.quantum.name, q: r.quantum.test, c: r.models.filter(m => m.kind === 'classical').sort((a, b) => a.test - b.test)[0].test, pQ: r.test.pGreater, pC: r.test.pLess }); console.log(set, group, name, r.verdict.level); }
const linear = s => { const r = E.rng(100 + s); const rows = []; for (let i = 0; i < 200; i++) { const x = Array.from({ length: 6 }, () => gauss(r)); const y = x[0] + 0.8 * x[1] - 0.5 * x[2] + 0.5 * gauss(r) > 0 ? 1 : 0; rows.push(x.map(v => v.toFixed(3)).concat([y])); } return csv(['f1', 'f2', 'f3', 'f4', 'f5', 'f6', 'label'], rows); };
const circles = s => { const r = E.rng(200 + s); const rows = []; for (let i = 0; i < 200; i++) { const x = Array.from({ length: 6 }, () => gauss(r)); const y = x[0] * x[0] + x[1] * x[1] < 1.4 ? 1 : 0; rows.push(x.map(v => v.toFixed(3)).concat([y])); } return csv(['f1', 'f2', 'f3', 'f4', 'f5', 'f6', 'label'], rows); };
const planted = s => { const r = E.rng(300 + s); const N = 200, A = 24; const X = []; for (let i = 0; i < N + A; i++) X.push(Array.from({ length: 6 }, () => gauss(r)));
  const st = X.map(x => E._zzState(x, 0.4)); const alpha = Array.from({ length: A }, () => gauss(r));
  const f = X.slice(0, N).map((_, i) => { let s2 = 0; for (let j = 0; j < A; j++) { const a = st[i], b = st[N + j]; let re = 0, im = 0; for (let k = 0; k < a.re.length; k++) { re += a.re[k] * b.re[k] + a.im[k] * b.im[k]; im += a.re[k] * b.im[k] - a.im[k] * b.re[k]; } s2 += alpha[j] * (re * re + im * im); } return s2; });
  const md = E.stats.median(f); return csv(['f1', 'f2', 'f3', 'f4', 'f5', 'f6', 'label'], X.slice(0, N).map((x, i) => x.map(v => v.toFixed(4)).concat([f[i] > md ? 1 : 0]))); };
const only = process.argv[2]; // optional: 'cls' or 'gen'
if (only !== 'gen') {
  for (const [set, cdn, lin, cir, pl] of [['existing', [1, 2, 3, 4], [1, 2], [1, 2], [1, 2, 3, 4]], ['holdout', [5, 6, 7, 8], [3, 4], [3, 4], [5, 6, 7, 8]]]) {
    for (const s of cdn) runCls('CDN 合成日誌 seed ' + s, 'null', set, E.samples.cloudflare(s));
    for (const s of lin) runCls('線性規則 seed ' + s, 'null', set, linear(s));
    for (const s of cir) runCls('同心圓規則 seed ' + s, 'null', set, circles(s));
    for (const s of pl) runCls('量子核函數植入標籤 seed ' + s, 'planted', set, planted(s));
  }
}
if (only !== 'cls') {
// ---- generative, null ----
for (const s of [1, 2]) runGen('電商行為 seed ' + s, 'null', 'existing', E.samples.behavior(s));
for (const s of [1, 2]) { const r = E.rng(400 + s); const rows = []; for (let i = 0; i < 500; i++) { const b = [r() < 0.5]; for (let k = 1; k < 8; k++) b.push(r() < (b[k - 1] ? 0.8 : 0.25)); rows.push(b.map(v => v ? 1 : 0)); } runGen('馬可夫鏈 seed ' + s, 'null', 'existing', csv(['b1', 'b2', 'b3', 'b4', 'b5', 'b6', 'b7', 'b8'], rows)); }
// ---- generative, planted: samples from a random IQP circuit (exactly the quantum model class) ----
for (const s of [1, 2, 3, 4]) {
  const r = E.rng(500 + s); const nb = 8, N = 256; const th = []; for (let i = 0; i < nb + nb * (nb - 1) / 2; i++) th.push(0.9 * gauss(r));
  const ph = new Float64Array(N); for (let x = 0; x < N; x++) { let p = 0, k = 0; const z = i => ((x >> i) & 1) ? -1 : 1; for (let i = 0; i < nb; i++) p += th[k++] * z(i); for (let i = 0; i < nb; i++) for (let j = i + 1; j < nb; j++) p += th[k++] * z(i) * z(j); ph[x] = p; }
  const re = Float64Array.from(ph, p => Math.cos(p) / 16), im = Float64Array.from(ph, p => Math.sin(p) / 16); E._fwht(re); E._fwht(im);
  const pr = Array.from(re, (v, i) => (v * v + im[i] * im[i]) / 256); const cdf = []; pr.reduce((a, v, i) => (cdf[i] = a + v), 0);
  const rows = []; for (let i = 0; i < 500; i++) { const u = r() * cdf[N - 1]; const x = cdf.findIndex(c => c >= u); rows.push(Array.from({ length: nb }, (_, k) => (x >> k) & 1)); }
  runGen('IQP 線路取樣 seed ' + s, 'planted', 'existing', csv(['b1', 'b2', 'b3', 'b4', 'b5', 'b6', 'b7', 'b8'], rows));
}
}
const fname = __dirname + '/calibration_v2' + (only ? '_' + only : '') + '.json';
const summ = {}; for (const o of out) { const k = o.task + '/' + o.set + '/' + o.group; summ[k] = summ[k] || { n: 0, red: 0, yellow: 0, green: 0 }; summ[k].n++; summ[k][o.level]++; }
fs.writeFileSync(fname, JSON.stringify({ protocol: E.CLS_PROTOCOL, commit, node: process.version, date: new Date().toISOString(), seconds: (Date.now() - t0) / 1000, summary: summ, runs: out }, null, 1));
console.log(JSON.stringify(summ), ((Date.now() - t0) / 1000).toFixed(0) + 's');
