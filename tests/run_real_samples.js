// Run every real demo data set through the engine with the page's defaults → results/real_samples.json
// Usage: node tests/run_real_samples.js
const E = require('../engine.js'); const fs = require('fs'); const path = require('path'); const { execSync } = require('child_process');
const dir = path.join(__dirname, '..', 'samples', 'real'); const out = []; let commit = ''; try { commit = execSync('git rev-parse HEAD').toString().trim(); } catch (e) {}
for (const f of ['iris.csv', 'wine.csv', 'breast_cancer.csv', 'karate_club.csv']) {
  const t = E.parseCSV(fs.readFileSync(path.join(dir, f), 'utf8')); const sg = E.suggestTask(t); const t0 = Date.now(); let r;
  if (sg.task === 'opt') r = E.analyzeOpt(E.buildQubo(t, { mode: sg.mode }), () => {});
  else r = E.analyzeCls(E.prepareCls(t, E.guessLabel(t) >= 0 ? E.guessLabel(t) : t.header.length - 1), () => {});
  const sec = (Date.now() - t0) / 1000; const o = { file: f, task: sg.task, mode: sg.mode || null, seconds: sec, level: r.verdict.level, title: r.verdict.title, reasons: r.verdict.reasons };
  if (r.task === 'cls') Object.assign(o, { n: r.n, label: r.labelName, quantum: r.quantum.mean, classical: r.classical.mean, diff: r.diffMean, ci: r.test.ci, pQ: r.test.pGreater, pC: r.test.pLess, qPicks: r.quantum.picks, cPicks: r.classical.picks, recommend: r.recommend.primary, models: r.models.map(m => [m.name, +m.mean.toFixed(4)]) });
  else { const best = r.methods.filter(m => m.feasible).sort((a, b) => a.cost - b.cost)[0]; Object.assign(o, { vars: r.qubo.nv, methods: r.methods.map(m => [m.name, m.cost, m.feasible, Math.round(m.ms)]), bestChosen: best && best.chosen, recommend: r.recommend.primary }); }
  out.push(o); console.log(f, sg.task, o.level, sec.toFixed(1) + 's', r.task === 'cls' ? `Q ${(o.quantum * 100).toFixed(1)} C ${(o.classical * 100).toFixed(1)}` : o.methods.map(m => m[0] + ' ' + (+m[1].toFixed(2)) + (m[2] ? '' : '✗')).join(' | '));
}
fs.writeFileSync(path.join(__dirname, '..', 'results', 'real_samples.json'), JSON.stringify({ commit, date: new Date().toISOString(), node: process.version, runs: out }, null, 1));
