// Optimisation: same-budget classical comparison and Warm-start start-point ablation (給AI的補強指令 P1).
// Protocol fixed before running (2026-11-21):
//  instances : schedule QUBO seeds 21–30 (12 decision variables + 1 reference spin), jobs MaxCut seeds 1–10 (14 nodes),
//              random frustrated graphs seeds 1–10 (14 nodes, edge prob 0.35, Gaussian weights). Exact optimum by enumeration.
//  seeds     : 5 per instance (k = 0..4). QAOA training is deterministic (grid + Nelder–Mead); seeds change sampling,
//              the greedy start and every classical random stream.
//  budget    : counted in objective evaluations of one candidate (a bitstring, or one single-flip neighbour).
//              Quantum cost = (expectation evaluations used to train the circuit) × shots + final shots, shots = 1024
//              (each expectation on hardware needs its own shots). Classical methods get exactly that many evaluations
//              ("B_full"), and separately only the 1024 final shots ("B_shots", which ignores training cost and favours quantum).
//              CPU-time budget: tabu search gets the wall time the quantum pipeline took on this machine (simulation time).
//  warm start: starts = random bitstring, 1 greedy local search (the tool's default), exact optimum ("hint", not a business
//              scenario). For each start: (1) start itself, (2) start + 1-flip local search, (2b) start + tabu with the same
//              evaluation budget as the quantum step, (3) Warm-start QAOA p=1 (ε = 0.25) from that start.
//  reported  : per seed, every method: raw objective (cut or QUBO cost), feasibility, hit-optimum, time, evaluations;
//              quantum also expected value and single-shot probabilities of optimum / feasible, separately from best-of-1024.
// Usage: node tests/opt_budget.js → results/opt_budget.json + results/opt_budget_rows.csv
const E = require('../engine.js'); const fs = require('fs'); const path = require('path'); const { execSync } = require('child_process');
const O = E._opt; const SHOTS = 1024, EPS = 0.25, SEEDS = 5;
const now = () => Number(process.hrtime.bigint()) / 1e6;
let commit = ''; try { commit = execSync('git rev-parse HEAD', { cwd: __dirname }).toString().trim(); } catch (e) {}
const rows = []; const t00 = now();

function randomGraph(seed) { const r = E.rng(1000 + seed); const n = 14, edges = []; const g = r2 => { let u = 0; while (!u) u = r2(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r2()); };
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) if (r() < 0.35) edges.push([i, j, +g(r).toFixed(3)]); return { n, edges }; }
const instances = [];
for (let s = 21; s <= 30; s++) instances.push({ family: 'schedule_qubo', seed: s, g: E.buildQubo(E.parseCSV(E.samples.schedule(s)), {}) });
for (let s = 1; s <= 10; s++) instances.push({ family: 'jobs_maxcut', seed: s, g: E.buildGraph(E.parseCSV(E.samples.jobs(s)), {}) });
for (let s = 1; s <= 10; s++) instances.push({ family: 'random_frustrated', seed: s, g: randomGraph(s) });

// count-based classical solvers (one "evaluation" = one candidate bitstring or one single-flip neighbour)
function gainsOf(n, A, z) { const g = new Float64Array(n); for (let i = 0; i < n; i++) { let d = 0; for (const [j, w] of A[i]) d += w * z[i] * z[j]; g[i] = d; } return g; }
function lsCount(n, A, z, budget) { let used = 0, improved = true; while (improved && used < budget) { improved = false; for (let i = 0; i < n && used < budget; i++) { used++; let d = 0; for (const [j, w] of A[i]) d += w * z[i] * z[j]; if (d > 1e-12) { z[i] = -z[i]; improved = true; } } } return used; }
function multiStartLS(n, A, edges, r, budget) { let used = 0, best = -Infinity, bz = null; while (used < budget) { const z = O.randomZ(n, r); used += lsCount(n, A, z, budget - used); const v = O.cutValue(edges, z); if (v > best) { best = v; bz = z.slice(); } } return { value: best, z: bz, evals: used }; }
function randomSampling(n, edges, r, budget) { let best = -Infinity, bz = null; for (let k = 0; k < budget; k++) { const z = O.randomZ(n, r); const v = O.cutValue(edges, z); if (v > best) { best = v; bz = z; } } return { value: best, z: bz, evals: budget }; }
function tabuCount(n, A, edges, r, budget, z0) {
  let z = z0 ? Int8Array.from(z0) : O.randomZ(n, r); let used = 0; let cur = O.cutValue(edges, z), best = cur, bz = z.slice(); const tabu = new Int32Array(n); let gain = gainsOf(n, A, z); let it = 0, since = 0;
  while (used + n <= budget) { it++; used += n; let bi = -1, bg = -Infinity;
    for (let i = 0; i < n; i++) { const ok = tabu[i] <= it || cur + gain[i] > best + 1e-12; if (ok && gain[i] > bg + 1e-12) { bg = gain[i]; bi = i; } }
    if (bi < 0) { bi = Math.floor(r() * n); bg = gain[bi]; }
    z[bi] = -z[bi]; cur += bg; gain = gainsOf(n, A, z); tabu[bi] = it + Math.max(3, Math.floor(n / 10)) + Math.floor(r() * 4);
    if (cur > best + 1e-12) { best = cur; bz = z.slice(); since = 0; } else if (++since > 40 * n) { z = O.randomZ(n, r); cur = O.cutValue(edges, z); gain = gainsOf(n, A, z); since = 0; } }
  return { value: O.cutValue(edges, bz), z: bz, evals: used };
}
function saCount(n, A, edges, r, budget) { const sweeps = Math.max(1, Math.floor(budget / n)); const o = O.solveSA(n, A, edges, r, sweeps); o.evals = sweeps * n; return o; }

for (const inst of instances) {
  const { g } = inst; const n = g.n, edges = g.edges, A = O.adjList(n, edges); const Q = g.qubo;
  const S = O.svSetup(n, edges); const opt = Math.max(...S.cut);
  const costOf = cut => Q ? Q.const + Q.sumW - 2 * cut : null;
  const zOf = x => { const z = new Int8Array(n); for (let i = 0; i < n; i++) z[i] = ((x >> i) & 1) ? -1 : 1; return z; };
  const feasZ = z => Q ? O.decodeQubo(Q, z).viol.length === 0 : true;
  const feasMask = new Uint8Array(S.N); for (let x = 0; x < S.N; x++) feasMask[x] = feasZ(zOf(x)) ? 1 : 0;
  const rec = (o) => { const base = { family: inst.family, instance: inst.seed, n, optimum: opt, optimumCost: costOf(opt) }; rows.push(Object.assign(base, o)); };
  const classicalRow = (method, budgetName, seed, res, ms, extra) => rec(Object.assign({ method, kind: 'classical', budget: budgetName, seed, value: res.value, cost: costOf(res.value), feasible: feasZ(res.z) ? 1 : 0, hitOpt: res.value >= opt - 1e-9 ? 1 : 0, evals: res.evals, ms }, extra || {}));
  const quantumRow = (method, seed, s, pr, evals, ms, extra) => {
    let ex = 0, pOpt = 0, pFeas = 0; for (let x = 0; x < S.N; x++) { ex += pr[x] * S.cut[x]; if (S.cut[x] >= opt - 1e-9) pOpt += pr[x]; if (feasMask[x]) pFeas += pr[x]; }
    rec(Object.assign({ method, kind: 'quantum', budget: 'own', seed, value: s.best, cost: costOf(s.best), feasible: feasMask[s.bestX], hitOpt: s.best >= opt - 1e-9 ? 1 : 0,
      evals: evals * SHOTS + SHOTS, trainEvals: evals, ms, expected: ex, expectedCost: costOf(ex), pOptSingleShot: pOpt, pFeasSingleShot: pFeas }, extra || {}));
  };
  // exhaustive reference
  { const t = now(); const o = O.solveExact(n, A, edges); classicalRow('精確窮舉', 'all', 0, Object.assign(o, { evals: 2 ** (n - 1) }), now() - t); }
  // quantum circuits (training deterministic → train once, sample per seed)
  const qdefs = [['QAOA p=1', 1, pr => O.svExpect(S, pr)], ['QAOA p=2', 2, pr => O.svExpect(S, pr)], ['CVaR-QAOA α=0.1', 1, pr => O.svCVaR(S, pr, 0.1)]];
  const trained = qdefs.map(([name, p, obj]) => { const t = now(); const o = O.svOptimize(S, p, obj, null); const pr = O.svRun(S, o.x.slice(0, p), o.x.slice(p), null); return { name, pr, evals: o.evals, ms: now() - t }; });
  for (let k = 0; k < SEEDS; k++) {
    const seed = k; const R = tag => E.rng(inst.seed * 7919 + k * 101 + tag);
    for (const q of trained) {
      const t = now(); const s = O.svSample(S, q.pr, SHOTS, R(1)); const ms = q.ms + (now() - t); quantumRow(q.name, seed, s, q.pr, q.evals, ms);
      const Bfull = q.evals * SHOTS + SHOTS;
      for (const [bName, B] of [['B_full(' + q.name + ')', Bfull], ['B_shots', SHOTS]]) {
        if (bName === 'B_shots' && q !== trained[0]) continue;
        for (const [mName, fn] of [['隨機抽樣', r => randomSampling(n, edges, r, B)], ['多起點區域搜尋', r => multiStartLS(n, A, edges, r, B)], ['模擬退火', r => saCount(n, A, edges, r, B)], ['禁忌搜尋', r => tabuCount(n, A, edges, r, B)]]) {
          const t2 = now(); const o = fn(R(2 + mName.length)); classicalRow(mName, bName, seed, o, now() - t2);
        }
      }
      // equal CPU time: tabu search for as long as the quantum pipeline ran on this machine
      { const t3 = now(); const o = O.solveTabu(n, A, edges, R(9), ms); classicalRow('禁忌搜尋', 'same_cpu_ms(' + q.name + ')', seed, Object.assign(o, { evals: (o.iters || 0) * n }), now() - t3, { cpuBudgetMs: ms }); }
    }
    // ---- Warm-start ablation ----
    const rs = R(50); const starts = [['random', O.randomZ(n, rs)], ['greedy', (() => { const z = O.randomZ(n, rs); O.localSearch(n, A, z); return z; })()], ['exact_hint', O.solveExact(n, A, edges).z]];
    for (const [sName, z0] of starts) {
      const v0 = O.cutValue(edges, z0); rec({ method: '起點本身', kind: 'classical', budget: 'start', seed, start: sName, value: v0, cost: costOf(v0), feasible: feasZ(z0) ? 1 : 0, hitOpt: v0 >= opt - 1e-9 ? 1 : 0, evals: 0, ms: 0 });
      { const z = Int8Array.from(z0); const t = now(); const used = lsCount(n, A, z, 1e9); const v = O.cutValue(edges, z); rec({ method: '起點＋區域搜尋', kind: 'classical', budget: 'until_local_opt', seed, start: sName, value: v, cost: costOf(v), feasible: feasZ(z) ? 1 : 0, hitOpt: v >= opt - 1e-9 ? 1 : 0, evals: used, ms: now() - t }); }
      const warm = Array.from(z0, zi => 2 * Math.asin(Math.sqrt(zi > 0 ? EPS : 1 - EPS)));
      const t = now(); const o = O.svOptimize(S, 1, pr => O.svExpect(S, pr), warm); const pr = O.svRun(S, o.x.slice(0, 1), o.x.slice(1), warm); const s = O.svSample(S, pr, SHOTS, R(60)); const ms = now() - t;
      quantumRow('同起點＋Warm-start QAOA', seed, s, pr, o.evals, ms, { start: sName });
      { const t2 = now(); const r2 = tabuCount(n, A, edges, R(70), o.evals * SHOTS + SHOTS, z0); classicalRow('同起點＋禁忌搜尋（同評估次數）', 'B_full(WS)', seed, r2, now() - t2, { start: sName }); }
    }
  }
  console.log(inst.family, inst.seed, 'n=' + n, 'opt=' + opt, ((now() - t00) / 1000).toFixed(0) + 's');
}
const outDir = path.join(__dirname, '..', 'results'); fs.mkdirSync(outDir, { recursive: true });
fs.writeFileSync(path.join(outDir, 'opt_budget.json'), JSON.stringify({ commit, node: process.version, date: new Date().toISOString(), shots: SHOTS, seeds: SEEDS, eps: EPS, seconds: (now() - t00) / 1000, rows }, null, 1));
const keys = Array.from(rows.reduce((s, r) => { Object.keys(r).forEach(k => s.add(k)); return s; }, new Set()));
fs.writeFileSync(path.join(outDir, 'opt_budget_rows.csv'), [keys.join(',')].concat(rows.map(r => keys.map(k => r[k] == null ? '' : String(r[k]).includes(',') ? '"' + r[k] + '"' : r[k]).join(','))).join('\n'));
console.log('rows', rows.length, ((now() - t00) / 1000).toFixed(0) + 's');
