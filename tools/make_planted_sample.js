// Positive-control demo: classification data whose labels come from a ZZ quantum kernel (same generator as tests/calibrate_v2.js, seed 2).
// The tool should give green on this file. Usage: node tools/make_planted_sample.js → samples/quantum/planted_zz.csv
const E = require('../engine.js'); const fs = require('fs'); const path = require('path');
const gauss = r => { let u = 0; while (!u) u = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r()); };
const s = 2, r = E.rng(300 + s), N = 200, A = 24, X = [];
for (let i = 0; i < N + A; i++) X.push(Array.from({ length: 6 }, () => gauss(r)));
const st = X.map(x => E._zzState(x, 0.4)); const alpha = Array.from({ length: A }, () => gauss(r));
const f = X.slice(0, N).map((_, i) => { let s2 = 0; for (let j = 0; j < A; j++) { const a = st[i], b = st[N + j]; let re = 0, im = 0; for (let k = 0; k < a.re.length; k++) { re += a.re[k] * b.re[k] + a.im[k] * b.im[k]; im += a.re[k] * b.im[k] - a.im[k] * b.re[k]; } s2 += alpha[j] * (re * re + im * im); } return s2; });
const md = E.stats.median(f);
const lines = ['f1,f2,f3,f4,f5,f6,label'].concat(X.slice(0, N).map((x, i) => x.map(v => v.toFixed(4)).concat([f[i] > md ? 1 : 0]).join(',')));
fs.writeFileSync(path.join(__dirname, '..', 'samples', 'quantum', 'planted_zz.csv'), lines.join('\n') + '\n'); console.log('planted_zz.csv', N, 'rows');
