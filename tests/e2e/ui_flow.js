// Real-browser flow test of index.html (給AI的補強指令 P1「真正的使用流程」).
// Drives the locally installed Chrome (headless) through the actual page: choose task → pick a CSV file in the file input →
// check the detected columns → run → read verdict and recommendation → download the report (Markdown + JSON).
// Then compares the downloaded JSON with the engine run directly in Node on the same CSV, and checks error paths
// (empty file, header only, non-numeric value, single-class label, conflicting constraints) do not silently change the problem.
// Usage: cd tests/e2e && npm install && node ui_flow.js   [CHROME=path/to/chrome]
// Output: results/ui/ (screenshots, downloads, ui_flow.json). File selection uses the input element's file chooser
// (puppeteer uploadFile), i.e. the same change event a user triggers; the OS dialog itself is not opened.
const puppeteer = require('puppeteer-core'); const fs = require('fs'); const path = require('path'); const { execSync } = require('child_process');
const root = path.resolve(__dirname, '..', '..'); const E = require(path.join(root, 'engine.js'));
const out = path.join(root, 'results', 'ui'); fs.rmSync(out, { recursive: true, force: true }); fs.mkdirSync(path.join(out, 'downloads'), { recursive: true });
const CHROME = process.env.CHROME || ['C:/Program Files/Google/Chrome/Application/chrome.exe', '/usr/bin/google-chrome', '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'].find(p => fs.existsSync(p));
let commit = ''; try { commit = execSync('git rev-parse HEAD', { cwd: root }).toString().trim(); } catch (e) {}
const log = { commit, chrome: CHROME, date: new Date().toISOString(), flows: [] }; let fails = 0;
const check = (flow, name, ok, info) => { flow.checks.push({ name, ok: !!ok, info: info == null ? '' : String(info) }); console.log((ok ? 'PASS ' : 'FAIL ') + '[' + flow.name + '] ' + name + (info != null ? '  ' + info : '')); if (!ok) fails++; };
const write = (name, text) => { const p = path.join(out, name); fs.writeFileSync(p, text); return p; };

(async () => {
  const browser = await puppeteer.launch({ executablePath: CHROME, headless: true, args: ['--no-sandbox'] });
  const version = await browser.version(); log.browser = version;
  const url = 'file:///' + path.join(root, 'index.html').replace(/\\/g, '/');
  async function openPage(flow) {
    const page = await browser.newPage(); await page.setViewport({ width: 1280, height: 900 });
    page.on('console', m => { if (m.type() === 'error') flow.consoleErrors.push(m.text()); });
    page.on('pageerror', e => flow.consoleErrors.push('pageerror: ' + e.message));
    const cdp = await page.target().createCDPSession(); await cdp.send('Browser.setDownloadBehavior', { behavior: 'allow', downloadPath: path.join(out, 'downloads'), eventsEnabled: true });
    await page.goto(url, { waitUntil: 'load' }); return page;
  }
  async function pickFile(page, file) { const input = await page.$('#file'); await input.uploadFile(file); await page.waitForFunction(() => document.getElementById('dataInfo').textContent.length > 0 || !document.getElementById('err').hidden, { timeout: 10000 }); }
  const text = (page, sel) => page.$eval(sel, el => el.textContent.trim());
  const visible = (page, sel) => page.$eval(sel, el => !el.hidden);

  // ---------- flow A: main path on the demo CSV ----------
  { const flow = { name: 'A 主要流程（訂單排產線 CSV）', checks: [], consoleErrors: [] }; log.flows.push(flow); const t0 = Date.now();
    const csv = E.samples.schedule(21); const file = write('demo-input.csv', csv);
    const page = await openPage(flow);
    await page.screenshot({ path: path.join(out, 'A0_opened.png') });
    await page.click('#t-opt'); // 1. choose the task first (the tool may re-suggest after reading the file; checked below)
    await pickFile(page, file);
    check(flow, '讀入檔案並顯示筆數', /已載入「demo-input\.csv」/.test(await text(page, '#dataInfo')), await text(page, '#dataInfo'));
    const header = await page.$$eval('#preview th', ths => ths.map(t => t.textContent));
    check(flow, '欄位預覽與 CSV 表頭一致', JSON.stringify(header) === JSON.stringify(E.parseCSV(csv).header), header.join(','));
    check(flow, '任務判斷為最佳化', await page.$eval('#t-opt', el => el.checked));
    const mode = await page.$eval('#c-mode', el => el.value); check(flow, '資料形式判斷為 0/1 規格表', mode === 'spec', mode);
    await page.screenshot({ path: path.join(out, 'A1_loaded_columns.png'), fullPage: true });
    const tRun = Date.now(); await page.click('#runBtn');
    await page.waitForSelector('#repBody .verdict', { timeout: 180000 }); const runMs = Date.now() - tRun;
    check(flow, '執行完成並顯示燈號', true, '執行 ' + (runMs / 1000).toFixed(1) + ' 秒；' + await text(page, '#estMsg'));
    const verdict = await text(page, '#repBody .verdict h2'); const rec = await text(page, '#repBody .rec-h').catch(() => '');
    flow.verdict = verdict; flow.recommendation = rec;
    check(flow, '顯示古典建議', rec.length > 0, rec);
    check(flow, '錯誤區塊沒有出現', !(await visible(page, '#err')));
    await page.screenshot({ path: path.join(out, 'A2_report.png'), fullPage: true });
    await page.click('#dlJson'); await page.click('#dlMd');
    const t1 = Date.now(); let files = []; while (Date.now() - t1 < 10000) { files = fs.readdirSync(path.join(out, 'downloads')).filter(f => !f.endsWith('.crdownload')); if (files.length >= 2) break; await new Promise(r => setTimeout(r, 200)); }
    const jf = files.find(f => f.endsWith('.json')), mf = files.find(f => f.endsWith('.md'));
    check(flow, '下載 JSON 與 Markdown 報告', jf && mf, files.join(', '));
    if (jf) {
      const ui = JSON.parse(fs.readFileSync(path.join(out, 'downloads', jf), 'utf8')).result;
      const eng = E.analyzeOpt(E.buildQubo(E.parseCSV(csv), { mode: 'spec' }), () => {}); write('A_engine_result.json', JSON.stringify(eng, null, 1));
      check(flow, '匯出燈號與 Node 引擎一致', ui.verdict.level === eng.verdict.level && ui.verdict.title === eng.verdict.title, ui.verdict.level + ' / ' + eng.verdict.level);
      // tabu search runs for a fixed wall time, so its count of iterations is machine dependent; every method's best cost must still agree
      const pairs = eng.methods.map(m => { const u = ui.methods.find(x => x.name === m.name); return [m.name, u && u.cost, m.cost, u && u.feasible, m.feasible]; });
      write('A_method_compare.json', JSON.stringify(pairs, null, 1));
      check(flow, '每種方法的最低成本與合法性與引擎一致', pairs.every(p => p[1] === p[2] && p[3] === p[4]), pairs.map(p => p[0] + ' ' + p[1] + '/' + p[2]).join('；'));
      const exact = ui.methods.find(m => m.name.startsWith('精確')); check(flow, '精確窮舉最低成本 = 11', exact && exact.cost === 11, exact && exact.cost);
    }
    if (mf) { const md = fs.readFileSync(path.join(out, 'downloads', mf), 'utf8'); check(flow, 'Markdown 報告含結論與方法表', md.includes('結論：') && md.includes('| 方法 |'), md.split('\n')[2]); }
    check(flow, '沒有 console 錯誤', flow.consoleErrors.length === 0, flow.consoleErrors.join(' | '));
    flow.totalMs = Date.now() - t0; await page.close(); }

  // ---------- error paths ----------
  const errFlow = async (name, fileName, content, task, expect, after) => {
    const flow = { name, checks: [], consoleErrors: [] }; log.flows.push(flow); const t0 = Date.now();
    const file = write(fileName, content); const page = await openPage(flow); await pickFile(page, file);
    if (task) { await page.click('#t-' + task); if (after) await after(page); if (!(await page.$eval('#runBtn', b => b.disabled))) { await page.click('#runBtn'); await page.waitForFunction(() => !document.getElementById('err').hidden || document.querySelector('#repBody .verdict'), { timeout: 180000 }); } }
    const err = await visible(page, '#err') ? await text(page, '#err') : ''; const verdict = await page.$('#repBody .verdict') ? await text(page, '#repBody .verdict') : '';
    flow.error = err; flow.verdict = verdict;
    await page.screenshot({ path: path.join(out, fileName.replace(/\.csv$/, '') + '.png'), fullPage: true });
    expect(flow, err, verdict); check(flow, '沒有未處理的頁面錯誤', !flow.consoleErrors.some(e => e.startsWith('pageerror')), flow.consoleErrors.join(' | '));
    flow.totalMs = Date.now() - t0; await page.close();
  };
  await errFlow('B 空檔案', 'B_empty.csv', '', null, (f, err) => check(f, '顯示讀不到資料，不能執行', /讀不到資料/.test(err), err.slice(0, 60)));
  await errFlow('C 只有表頭', 'C_header_only.csv', 'kind,a,b,value,penalty\n', null, (f, err) => check(f, '顯示讀不到資料', /讀不到資料/.test(err), err.slice(0, 60)));
  await errFlow('D 規格表 value 不是數字', 'D_bad_value.csv', 'kind,a,b,value\nlinear,x,,abc\nlinear,y,,1\npair,x,y,2\n', 'opt', (f, err, v) => check(f, '明確報錯，不把 abc 當 0', /非數字/.test(err) && !v, err.slice(0, 60)), async page => { await page.select('#c-mode', 'spec'); });
  await errFlow('E 分類目標只有一種值', 'E_one_class.csv', 'x1,x2,label\n' + Array.from({ length: 30 }, (_, i) => i + ',' + (i % 7) + ',yes').join('\n'), 'cls', (f, err, v) => check(f, '明確報錯，不硬做分類', /只有一種值/.test(err) && !v, err.slice(0, 60)), async page => { await page.select('#c-label', '2'); });
  await errFlow('F 限制互相衝突', 'F_conflict.csv', 'kind,a,b,value,penalty\nlinear,x,,1,\nlinear,y,,2,\nlinear,z,,1,\nchoose,g1,1,,\nmember,g1,x\nmember,g1,y\nchoose,g2,2,,\nmember,g2,x\nmember,g2,y\nchoose,g3,0,,\nmember,g3,x\nmember,g3,y\n', 'opt',
    (f, err, v) => check(f, '報告明講限制無法同時滿足，不把違規答案當方案', /限制條件/.test(v) && /衝突/.test(v), v.slice(0, 80)), async page => { await page.select('#c-mode', 'spec'); });
  await browser.close();
  log.fails = fails; fs.writeFileSync(path.join(out, 'ui_flow.json'), JSON.stringify(log, null, 1));
  console.log(fails ? fails + ' 項失敗' : '全部通過', '→ results/ui/'); process.exit(fails ? 1 : 0);
})().catch(e => { console.error(e); process.exit(2); });
