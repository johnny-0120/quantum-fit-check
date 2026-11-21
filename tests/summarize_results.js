// Summaries of results/opt_budget.json and tests/calibration_v2.json → results/summary.md (raw files stay as they are).
// Usage: node tests/summarize_results.js
const fs = require('fs'); const path = require('path'); const root = path.join(__dirname, '..'); const L = [];
const pct = x => (100 * x).toFixed(0) + '%'; const avg = a => a.reduce((s, x) => s + x, 0) / (a.length || 1);
const group = (rows, key) => rows.reduce((m, r) => { const k = key(r); (m[k] = m[k] || []).push(r); return m; }, {});

const ob = path.join(root, 'results', 'opt_budget.json');
if (fs.existsSync(ob)) {
  const J = JSON.parse(fs.readFileSync(ob, 'utf8')); const R = J.rows;
  L.push('# 最佳化：同預算比較與 Warm-start 起點消融', '', `commit ${J.commit}，${J.date}，shots ${J.shots}，每個實例 ${J.seeds} 個 seed，共 ${R.length} 列原始結果（results/opt_budget_rows.csv）。`, '');
  for (const fam of Object.keys(group(R, r => r.family))) {
    const F = R.filter(r => r.family === fam); const nInst = new Set(F.map(r => r.instance)).size; const qubo = F[0].optimumCost != null;
    L.push('## ' + fam + `（${nInst} 個實例 × ${J.seeds} seeds，n = ${F[0].n}）`, '');
    const ex = F.filter(r => r.method === '精確窮舉'); L.push(`窮舉評估次數 ${ex[0].evals.toLocaleString()}，平均 ${avg(ex.map(r => r.ms)).toFixed(1)} ms。`, '');
    L.push('| 方法 | 預算 | 次數 | 最好答案=最佳 | 合法率 | 平均評估次數 | 平均時間 ms | 單次量測抽到最佳（平均） | 單次量測合法（平均） |', '|---|---|---|---|---|---|---|---|---|');
    const G = group(F.filter(r => r.budget !== 'start' && r.budget !== 'until_local_opt' && !r.start && r.method !== '精確窮舉'), r => r.method + '｜' + r.budget);
    for (const [k, g] of Object.entries(G)) { const [m, b] = k.split('｜');
      L.push(`| ${m} | ${b} | ${g.length} | ${pct(avg(g.map(r => r.hitOpt)))} | ${pct(avg(g.map(r => r.feasible)))} | ${Math.round(avg(g.map(r => r.evals))).toLocaleString()} | ${avg(g.map(r => r.ms)).toFixed(1)} | ${g[0].pOptSingleShot != null ? (100 * avg(g.map(r => r.pOptSingleShot))).toFixed(2) + '%' : '—'} | ${g[0].pFeasSingleShot != null && qubo ? (100 * avg(g.map(r => r.pFeasSingleShot))).toFixed(1) + '%' : '—'} |`); }
    L.push('', '### Warm-start 起點消融', '', '| 起點 | 步驟 | 次數 | 達最佳 | 合法率 | 平均目標值' + (qubo ? '（成本，越低越好）' : '（割值，越高越好）') + ' | 單次量測抽到最佳 | 平均評估次數 |', '|---|---|---|---|---|---|---|---|');
    const W = group(F.filter(r => r.start), r => r.start + '｜' + r.method);
    for (const s of ['random', 'greedy', 'exact_hint']) for (const m of ['起點本身', '起點＋區域搜尋', '同起點＋禁忌搜尋（同評估次數）', '同起點＋Warm-start QAOA']) { const g = W[s + '｜' + m]; if (!g) continue;
      L.push(`| ${s} | ${m} | ${g.length} | ${pct(avg(g.map(r => r.hitOpt)))} | ${pct(avg(g.map(r => r.feasible)))} | ${avg(g.map(r => qubo ? r.cost : r.value)).toFixed(2)} | ${g[0].pOptSingleShot != null ? (100 * avg(g.map(r => r.pOptSingleShot))).toFixed(2) + '%' : '—'} | ${Math.round(avg(g.map(r => r.evals))).toLocaleString()} |`); }
    L.push('');
  }
}
const cb = path.join(__dirname, 'calibration_v2.json');
if (fs.existsSync(cb)) {
  const C = JSON.parse(fs.readFileSync(cb, 'utf8'));
  L.push('# 校正 v2（' + C.protocol + '）', '', `commit ${C.commit}，${C.date}，${(C.seconds / 60).toFixed(0)} 分鐘。`, '', '| 任務／資料組／組別 | 份數 | 紅 | 黃 | 綠 |', '|---|---|---|---|---|');
  for (const [k, v] of Object.entries(C.summary)) L.push(`| ${k} | ${v.n} | ${v.red} | ${v.yellow} | ${v.green} |`);
  L.push('', '| 資料 | 組 | 集 | 燈 | 量子 | 古典 | 差（百分點） | 95% CI | p(量子較好) | 最常選量子 | 最常選古典 |', '|---|---|---|---|---|---|---|---|---|---|---|');
  for (const r of C.runs.filter(r => r.task === 'cls')) L.push(`| ${r.name} | ${r.group} | ${r.set} | ${r.level} | ${(100 * r.q).toFixed(1)} | ${(100 * r.c).toFixed(1)} | ${(100 * r.diff).toFixed(2)} | ${(100 * r.ci[0]).toFixed(1)} ～ ${(100 * r.ci[1]).toFixed(1)} | ${r.pQ.toFixed(3)} | ${r.qPicks[0][0]} ${r.qPicks[0][1]}/15 | ${r.cPicks[0][0]} ${r.cPicks[0][1]}/15 |`);
  L.push('');
}
fs.writeFileSync(path.join(root, 'results', 'summary.md'), L.join('\n')); console.log(L.join('\n'));
