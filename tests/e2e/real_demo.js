// Click each real-data demo button in the actual page (installed Chrome, headless) and record verdicts → results/ui_real/
// Usage: cd tests/e2e && node real_demo.js
const puppeteer = require('puppeteer-core'); const fs = require('fs'); const path = require('path');
const root = path.resolve(__dirname, '..', '..'); const out = path.join(root, 'results', process.env.OUT || 'ui_real'); fs.rmSync(out, { recursive: true, force: true }); fs.mkdirSync(out, { recursive: true });
const CHROME = process.env.CHROME || ['C:/Program Files/Google/Chrome/Application/chrome.exe', '/usr/bin/google-chrome'].find(p => fs.existsSync(p));
(async () => {
  const browser = await puppeteer.launch({ executablePath: CHROME, headless: true }); const log = []; let fails = 0;
  for (const key of (process.env.KEYS || 'karate_club,iris,wine,breast_cancer,iqp_counts,tfim_critical_shots,tfim_phase').split(',')) {
    const page = await browser.newPage(); await page.setViewport({ width: 1280, height: 900 }); const errs = [];
    page.on('pageerror', e => errs.push(e.message)); page.on('console', m => { if (m.type() === 'error') errs.push(m.text()); });
    await page.goto('file:///' + path.join(root, 'index.html').split(path.sep).join('/'));
    const t0 = Date.now(); await page.click(`[data-sample="${key}"]`);
    await page.waitForFunction(() => document.querySelector('#repBody .verdict') || !document.getElementById('err').hidden, { timeout: 300000 });
    const r = await page.evaluate(() => ({ err: document.getElementById('err').hidden ? '' : document.getElementById('err').textContent, verdict: (document.querySelector('#repBody .verdict h2') || {}).textContent, note: document.getElementById('suggest').textContent.slice(0, 60), info: document.getElementById('dataInfo').textContent,
      history: Array.from(document.querySelectorAll('#repBody .panel h3')).some(h => h.textContent.includes('歷史')) ? Array.from(document.querySelectorAll('#repBody .panel')).find(p => p.textContent.includes('歷史')).querySelector('tbody').innerText : '' }));
    r.key = key; r.seconds = (Date.now() - t0) / 1000; r.errors = errs; log.push(r);
    await page.screenshot({ path: path.join(out, key + '.png'), fullPage: true });
    const ok = !r.err && r.verdict && !errs.length && (key !== 'karate_club' || /32／34/.test(r.history)); if (!ok) fails++;
    console.log((ok ? 'PASS ' : 'FAIL ') + key, r.seconds.toFixed(1) + 's', r.verdict || r.err, r.history ? '| ' + r.history.replace(/\s+/g, ' ') : '');
    await page.close();
  }
  await browser.close(); fs.writeFileSync(path.join(out, 'real_demo.json'), JSON.stringify(log, null, 1)); process.exit(fails ? 1 : 0);
})();
