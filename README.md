# 量子適用性健檢（Quantum Fit Check）

> 2026 全國智慧運算與量子資訊創新應用競賽決賽佳作（量子計算｜創意構想組），2026-12-04 於中原大學決賽。

企業放一小份 CSV，系統在同一份資料上讓量子方法和強的古典方法正面比，用統計檢定判斷輸贏，給紅／黃／綠燈；古典贏的時候，推薦該用哪個古典方法和現成工具。

- **網頁版**：https://johnny-0120.github.io/quantum-fit-check/ （`index.html` 單一檔案，全部在瀏覽器內計算，資料不上傳；下載後直接用瀏覽器打開也可以）。
- **Colab／Python 版**：`colab/qfc_colab.py`（腳本）與 `colab/quantum_fit_check_colab.ipynb`（筆記本），可跑更大的資料。

## 能檢查的問題

| 問題 | 量子方法（無雜訊精確模擬） | 古典方法 |
|---|---|---|
| 最佳化 | QAOA p=1/p=2、CVaR-QAOA、Warm-start QAOA、RQAOA、量子退火、VQE、Grover 適應性搜尋 | 精確窮舉、貪婪／多起點區域搜尋、模擬退火、禁忌搜尋、GW 半定規劃 |
| 分類 | ZZ 量子核函數、投影量子核函數、變分量子分類器 VQC | 邏輯回歸、線性核、RBF 核、k 近鄰、隨機森林、神經網路 |
| 分布學習 | IQP 量子生成模型、硬體高效 QCBM | 各欄獨立、Chow-Liu 樹、伯努利混合、平滑直方圖 |

## 量子原生資料示範

網頁上的「量子原生資料示範」按鈕載入量子態的量測紀錄（說明與結果見 `samples/quantum/README.md`，由 `tools/make_quantum_samples.py` 精確模擬產生）。你也可以直接放自己的量子實驗結果：Qiskit `get_counts()` 存成 `bitstring,count` 兩欄 CSV，或每列一個 bitstring，系統會自動展開成每個量子位元一欄（最右邊的位元是 q0）。目前結果：量子相變分類黃燈（打平）；兩份分布學習紅燈。其中 IQP 線路資料本來應該是量子模型的主場，量子模型卻訓練不起來，所以分布學習模組還不能證明量子資料適合量子模型。重跑：`node tests/run_quantum_samples.js`。

## 真實資料示範

網頁上的「真實資料示範」按鈕直接載入公開研究資料（出處與處理見 `samples/real/SOURCES.md`，由 `tools/make_real_samples.py` 產生）：鳶尾花品種、乳癌腫瘤良惡性、葡萄酒產地（分類），以及空手道社分裂成兩派（最佳化，報告會和歷史上的實際分裂比對）。本機實測：三個分類皆黃燈；空手道社紅燈，最好的古典分法和實際分裂 34 人中 32 人一致。重跑：`node tests/run_real_samples.js`、`cd tests/e2e && node real_demo.js`。

最佳化可讀三種格式：邊清單（分兩組）、QUBO 方陣、0/1 問題規格表（`kind,a,b,value,penalty`，可含「剛好選 k 個」限制）。範例在 `samples/`。

## 怎麼判斷輸贏

- 最佳化：隨機方法各跑 3 次取最好；量子參數最佳化是確定性的，重複的是 1024 次量測。
- 分類（協定 `cls-v2-nested-2026-11-21`）：補缺值、類別字典、標準化、主成分分析都只用每一折的訓練資料擬合。外層 5 折 × 3 次；每個外層訓練集內再做 3 折交叉驗證，選出各模型的參數，以及代表量子和古典的模型。選好的兩個模型用整個外層訓練集重新訓練，在外層測試折上評分一次。只檢定這一組事先定好的比較（Nadeau–Bengio 修正 t 檢定，附 95% 信賴區間與效應量）；綠燈要求單尾 p < 0.05 且差距 ≥ 1 個百分點。各模型分數只供參考。分類燈號目前標為探索性。
- 分布學習：3 次不同切分，逐筆配對比較測試資料的對數概似；綠燈用 Bonferroni 門檻且差距 ≥ 0.02 bits。方法本輪未修改，仍是實驗性。

## 校正實驗（`node tests/calibrate_v2.js`，約 35 分鐘，結果在 `tests/calibration_v2.json`）

| 問題 | 資料 | 份數 | 紅 | 黃 | 綠 |
|---|---|---|---|---|---|
| 分類 | 古典規則（原本 8 份） | 8 | 3 | 5 | 0 |
| 分類 | 古典規則（保留資料，新 seed） | 8 | 4 | 4 | 0 |
| 分類 | 量子核函數植入標籤（原本 4 份） | 4 | 0 | 0 | 4 |
| 分類 | 量子核函數植入標籤（保留資料） | 4 | 0 | 2 | 2 |
| 分布學習 | 古典規則 | 4 | 3 | 1 | 0 |
| 分布學習 | IQP 線路取樣 | 4 | 4 | 0 | 0 |

樣本數少，只代表大致趨勢；植入組刻意對量子模型有利。舊版校正（`tests/calibration.json`，前處理在切分前用全部資料）只當歷史紀錄。

## 其他驗證

```bash
node tests/leakage.js        # 分類防洩漏驗收（改測試列特徵／標籤不影響前處理與選模、同 seed 可重現），約 1 分鐘
node tests/opt_budget.js     # 最佳化同預算比較與 Warm-start 起點消融（30 個實例 × 5 seeds），約 20 分鐘 → results/
node tests/summarize_results.js   # 整理成 results/summary.md
cd tests/e2e && npm install && node ui_flow.js   # 用本機 Chrome 實際操作網頁（選檔→執行→下載報告），約 30 秒 → results/ui/
```

## 已知限制

- 量子部分全部是古典電腦上的無雜訊模擬；綠燈代表值得再測，不代表量子優勢。
- 完整量子模擬上限 14 個變數（網頁）／20 個（Colab），這個規模古典窮舉一定解得出，所以小規模最佳化幾乎都是紅燈。這是篩檢工具，主要功能是排除不需要量子的情況。
- 分布學習的量子模型目前訓練不起來，偵測力為 0。
- 最佳化同預算比較（`results/summary.md`）：以目標函數評估次數計，QAOA 訓練加量測約用 28–30 萬次評估，是 13–14 個變數窮舉（4,096–8,192 次）的 35–70 倍；同樣次數下所有古典方法 100% 找到最佳。
- 資料體檢的門檻（關係強弱差距 10 倍、幾何差距比值 0.3 等）是經驗規則，只用來解釋結果，不決定燈號。
- 所有範例都是合成資料，尚未用真實企業資料驗證。

## 開發

網頁版（`engine.js`）和 Colab 版（`colab/qfc_colab.py`）是同一套演算法的兩份實作。改了其中一邊，請同步改另一邊；GitHub Actions 每次推送都會自動跑下列檢查，兩邊結果不一致就會失敗。

```bash
node tests/verify.js      # 公式、梯度、QUBO 轉換、t 分布檢查
python tests/crosscheck.py   # 網頁版（JS）和 Colab 版（Python）在同一份範例上的結果是否一致
node tests/calibrate.js   # 校正實驗（約 3 分鐘）
node build.js             # template.html + engine.js → index.html
python colab/build_notebook.py   # qfc_colab.py → .ipynb
python colab/qfc_colab.py samples/cloudflare.csv cls   # 需要 numpy scipy pandas scikit-learn（qiskit 選用）
```

## 授權

MIT License，見 `LICENSE`。範例資料皆為程式合成。
