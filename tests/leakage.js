// Leakage / selection-bias acceptance tests for classification protocol v2 (see 給AI的補強指令 P0).
// Usage: node tests/leakage.js   (~2 min). Exit code 1 on any failure.
const E = require('../engine.js');
const { fitPre, transformPre } = E._cls;
let fails = 0;
const check = (name, ok, info) => { console.log((ok ? 'PASS ' : 'FAIL ') + name + (info ? '  ' + info : '')); if (!ok) fails++; };
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const csv = (h, rows) => [h.join(',')].concat(rows.map(r => r.join(','))).join('\n');

// small mixed-type data set: numeric, categorical, a column constant in training, a column missing in training
const r = E.rng(5); const rows = [];
for (let i = 0; i < 60; i++) {
  const a = (r() * 4 - 2).toFixed(3), b = (r() * 10).toFixed(2), c = ['red', 'green', 'blue'][Math.floor(r() * 3)];
  const y = Number(a) + (c === 'red' ? 1 : 0) + 0.3 * (r() - 0.5) > 0.4 ? 'yes' : 'no';
  rows.push([a, b, c, '7', '', y]);
}
const base = E.parseCSV(csv(['a', 'b', 'color', 'const_in_train', 'empty_in_train', 'label'], rows));
const P = E.prepareCls(base, 5);
const n = P.y.length; const te = []; for (let i = 0; i < n; i++) if (i % 5 === 0) te.push(i);
const teSet = new Set(te); const tr = P.y.map((_, i) => i).filter(i => !teSet.has(i));
const split = [{ tr, te }];

// perturb only the TEST rows: extreme value, missing, unseen category, values in the train-constant / train-empty columns
function perturbed(labelsToo) {
  const t2 = { header: base.header, rows: base.rows.map(rw => rw.slice()), truncated: false };
  const P2 = E.prepareCls(t2, 5);
  te.forEach((i, k) => {
    const rw = P2.raw[i];
    if (k % 4 === 0) rw[0] = '1e9';            // extreme value
    if (k % 4 === 1) rw[1] = '';               // missing
    if (k % 4 === 2) rw[2] = 'purple';         // category never seen in training
    rw[3] = String(100 + k); rw[4] = String(k); // test rows vary in columns that are constant / empty in training
    if (labelsToo) P2.y[i] = 1 - P2.y[i];
  });
  return P2;
}
const strip = pre => ({ feats: pre.feats, names: pre.names, mu: pre.mu, sd: pre.sd, W: pre.W, zmu: pre.zmu, zsd: pre.zsd, q: pre.q });

// 1. preprocessing fitted on training rows only
const pre0 = fitPre(P, tr, 2), P2 = perturbed(false), pre1 = fitPre(P2, tr, 2);
check('測試列的數值／缺值／新類別不改變訓練端前處理（補值、字典、平均、尺度、PCA）', same(strip(pre0), strip(pre1)));
check('訓練時常數欄、全缺欄被丟掉', !pre0.feats.some(f => f.name === 'const_in_train' || f.name === 'empty_in_train'), pre0.names.join('|'));
check('類別字典只來自訓練列', same(pre0.feats.find(f => f.name === 'color').levels.slice().sort(), ['blue', 'green', 'red']));
const T0 = transformPre(pre0, P, tr), T1 = transformPre(pre1, P2, tr);
check('訓練列轉換結果不受測試列影響', same(T0, T1));
const Tte = transformPre(pre1, P2, te);
const unseen = te.filter((i, k) => k % 4 === 2).map(i => te.indexOf(i));
const colorCols = pre1.names.map((nm, k) => nm.startsWith('color=') ? k : -1).filter(k => k >= 0);
check('未知類別編成全 0（標準化前），沒有新增欄位', Tte.X[0].length === pre0.names.length && unseen.every(k => colorCols.every(c => Math.abs(Tte.X[k][c] * pre1.sd[c] + pre1.mu[c]) < 1e-12)));
check('缺值用訓練平均補', (() => { const k = te.findIndex((i, kk) => kk % 4 === 1); const j = pre1.names.indexOf('b'); return Math.abs(Tte.X[k][j] * pre1.sd[j] + pre1.mu[j] - pre1.feats.find(f => f.name === 'b').fill) < 1e-9; })());
check('極端值只影響自己那一列', Tte.X.every(row => row.every(v => isFinite(v))) && Math.abs(pre1.mu[0]) < 5);

// 2. selection and fitting never read outer-test rows; inner validation rows never enter an inner fit
const fits = []; const opts = { splits: split, innerFolds: 3, seed: 9, onFit: (a, b) => fits.push([a, b]) };
const R0 = E.analyzeCls(P, () => {}, opts);
check('所有前處理擬合都不含外層測試列', fits.every(([a]) => a.every(i => !teSet.has(i))), fits.length + ' 次擬合');
check('內層擬合不含內層驗證列', fits.slice(0, 3).every(([a, b]) => a.every(i => !b.includes(i))));
check('外層重新訓練用整個外層訓練集', same(fits[3][0], tr) && same(fits[3][1], te));

// 3. changing only outer-test features (and then labels) leaves every selection identical
const sig = R => ({ sel: R.selection.map(s => [s.quantum, s.classical, s.innerQ, s.innerC]), chosen: R.models.map(m => m.chosen) });
const R1 = E.analyzeCls(P2, () => {}, { splits: split, innerFolds: 3, seed: 9 });
check('只改外層測試特徵：選出的模型、超參數、內層分數完全不變', same(sig(R0), sig(R1)));
const P3 = perturbed(true); const R3 = E.analyzeCls(P3, () => {}, { splits: split, innerFolds: 3, seed: 9 });
check('只改外層測試標籤：選模與訓練不變', same(sig(R0), sig(R3)));
check('只改外層測試標籤：評估分數會改變', !same(R0.models.map(m => m.scores), R3.models.map(m => m.scores)));

// 4. same seed → same splits and predictions
const Pc = E.prepareCls(E.parseCSV(E.samples.cloudflare(3)), E.parseCSV(E.samples.cloudflare(3)).header.length - 1, { maxN: 80 });
const A = E.analyzeCls(Pc, () => {}, { seed: 4, repeats: 1 }), B = E.analyzeCls(Pc, () => {}, { seed: 4, repeats: 1 });
check('同 seed 重跑：切分與分數完全相同', same(A.models.map(m => m.scores), B.models.map(m => m.scores)) && same(A.diffs, B.diffs));

// 5. the hypothesis test is the single pre-selected pair, not the best-of-outer-scores
check('主要比較的量子分數 = 各折內層選出模型的外層分數', A.selection.every((s, f) => { const m = A.models.find(mm => s.quantum.startsWith(mm.name)); return m && m.scores[f] === s.qScore; }));
console.log(fails ? fails + ' 項失敗' : '全部通過'); process.exit(fails ? 1 : 0);
