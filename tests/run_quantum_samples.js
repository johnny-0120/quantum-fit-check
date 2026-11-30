// Run the quantum-native demo data through the engine with the page's defaults → results/quantum_samples.json
// Usage: node tests/run_quantum_samples.js
const E = require('../engine.js'); const fs = require('fs'); const path = require('path'); const { execSync } = require('child_process');
const dir = path.join(__dirname, '..', 'samples', 'quantum'); const out = []; let commit = ''; try { commit = execSync('git rev-parse HEAD').toString().trim(); } catch (e) {}
for (const f of ['tfim_phase.csv', 'tfim_critical_shots.csv', 'iqp_counts.csv', 'planted_zz.csv', 'bell_delft.csv', 'sycamore_rcs_counts.csv', 'dlog_crypto.csv']) {
  let t = E.parseCSV(fs.readFileSync(path.join(dir, f), 'utf8')); const mq = E.expandMeasurements(t); if (mq) t = mq.table;
  const task = mq ? 'gen' : E.suggestTask(t).task; const t0 = Date.now(); let r;
  if (task === 'cls') r = E.analyzeCls(E.prepareCls(t, t.header.length - 1), () => {}); else if (task === 'bell') r = E.analyzeBell(t); else r = E.analyzeGen(E.prepareGen(t, null), () => {});
  const o = { file: f, task, measurementFormat: mq ? mq.format : null, seconds: (Date.now() - t0) / 1000, level: r.verdict.level, title: r.verdict.title, reasons: r.verdict.reasons };
  if (task === 'cls') Object.assign(o, { quantum: r.quantum.mean, classical: r.classical.mean, diff: r.diffMean, ci: r.test.ci, pQ: r.test.pGreater, pC: r.test.pLess, qPicks: r.quantum.picks, cPicks: r.classical.picks, models: r.models.map(m => [m.name, +m.mean.toFixed(4)]) });
  else if (task === 'bell') Object.assign(o, { n: r.n, k: r.k, S: r.S, Serr: r.Serr, p: r.p, E: r.E, settingsN: r.settingsN });
  else Object.assign(o, { nb: r.nb, models: r.models.map(m => [m.name, m.kind, +m.test.toFixed(4), +m.train.toFixed(4)]), pQ: r.test.pGreater, pC: r.test.pLess, entropyBits: r.entropy });
  out.push(o); console.log(f, task, o.level, o.seconds.toFixed(1) + 's', task === 'cls' ? `Q ${(o.quantum * 100).toFixed(1)} C ${(o.classical * 100).toFixed(1)} pQ ${o.pQ.toFixed(3)}` : task === 'bell' ? `S ${o.S.toFixed(3)}±${o.Serr.toFixed(3)} k ${o.k}/${o.n} p ${o.p.toFixed(4)}` : o.models.map(m => m[0] + ' ' + m[2]).join(' | '));
}
fs.writeFileSync(path.join(__dirname, '..', 'results', 'quantum_samples.json'), JSON.stringify({ commit, date: new Date().toISOString(), node: process.version, runs: out }, null, 1));
