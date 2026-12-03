// Inline engine.js and the demo data sets (samples/real/*.csv, samples/quantum/*.csv, samples/kaggle/*.csv) into template.html → index.html (single-file page). Usage: node build.js
const fs = require('fs'); const path = require('path'); const t = fs.readFileSync(__dirname + '/template.html', 'utf8'); const e = fs.readFileSync(__dirname + '/engine.js', 'utf8');
if (e.includes('</script')) throw new Error('engine.js must not contain </script');
const real = {};
for (const sub of ['real', 'quantum', 'kaggle']) {
  const dir = path.join(__dirname, 'samples', sub);
  if (!fs.existsSync(dir)) continue;
  for (const f of fs.readdirSync(dir).filter(f => f.endsWith('.csv')).sort()) real[f.replace(/\.csv$/, '')] = fs.readFileSync(path.join(dir, f), 'utf8').replace(/\r\n/g, '\n');
}
const realJs = JSON.stringify(real).replace(/</g, '\\u003c');
fs.writeFileSync(__dirname + '/index.html', t.replace('/*__ENGINE__*/', () => e).replace('/*__REAL__*/{}', () => realJs)); console.log('index.html built');
