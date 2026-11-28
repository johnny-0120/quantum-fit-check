# 真實資料示範：出處與處理方式

所有檔案由 `tools/make_real_samples.py` 從 scikit-learn 與 networkx 內附的副本產生（不需要另外下載），欄位改成中文名稱，數值未修改。只作方法比較示範，不能用於醫療或其他實際決策。

| 檔案 | 資料 | 出處 | 授權 | 處理 |
|---|---|---|---|---|
| `iris.csv` | 150 朵鳶尾花的花萼、花瓣長寬（公分）與品種 | Fisher, R. A. (1936). The use of multiple measurements in taxonomic problems. *Annals of Eugenics*, 7(2), 179–188。UCI Machine Learning Repository, Iris, https://doi.org/10.24432/C56C76 | CC BY 4.0 | 無 |
| `breast_cancer.csv` | 569 個乳房腫瘤的細胞核測量與診斷（良性／惡性） | Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1995). Breast Cancer Wisconsin (Diagnostic). UCI Machine Learning Repository, https://doi.org/10.24432/C5DW2B | CC BY 4.0 | 只保留 10 項「平均值」特徵，數值取 4 位有效數字 |
| `wine.csv` | 義大利同一地區 3 個酒莊、178 支葡萄酒的 13 項化學分析 | Aeberhard, S., & Forina, M. (1991). Wine. UCI Machine Learning Repository, https://doi.org/10.24432/C5PC7J | CC BY 4.0 | 無 |
| `karate_club.csv` | 空手道社 34 名成員、78 段友誼（權重為共同參加活動次數） | Zachary, W. W. (1977). An information flow model for conflict and fission in small groups. *Journal of Anthropological Research*, 33(4), 452–473。networkx `karate_club_graph()` | 學術公開資料 | 轉成 0/1 問題規格表：x=1 代表屬於派系 A；每段被拆開的友誼成本 = 權重；限制「派系 A 剛好 17 人」 |
| `karate_club_truth.csv` | 歷史上的實際分裂（跟教練 Mr. Hi 或社長 John A.） | 同上，networkx 節點屬性 `club` | 同上 | 只用來在報告中比對，不參與計算 |

## 本機實測結果（`node tests/run_real_samples.js` → `results/real_samples.json`）

| 資料 | 燈號 | 量子（各折內層選出） | 古典（各折內層選出） | 時間 |
|---|---|---|---|---|
| 鳶尾花 | 黃燈 | 96.2% | 96.9% | 約 30 秒 |
| 葡萄酒 | 黃燈 | 97.1% | 98.2% | 約 80 秒 |
| 乳癌腫瘤（分層抽樣 240 筆） | 黃燈 | 94.7% | 94.5% | 約 80 秒 |

空手道社（34 個變數，超過完整量子模擬上限 14，所以量子只跑 RQAOA）：禁忌搜尋與 GW 半定規劃找到被拆開友誼強度 23 的分法，和歷史上的實際分裂 34 人中 32 人一致（成員 9、10 不同）；RQAOA 只找到 146，燈號紅燈。
