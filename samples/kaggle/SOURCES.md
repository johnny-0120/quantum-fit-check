# Kaggle 公開資料示範：出處與處理方式

所有檔案取自公開學術與經典競賽資料集之原始公開來源（與 Kaggle 上同源熱門公開資料集一致），欄位轉為繁體中文名稱、目標預測欄置於最後一欄，數值未修改。僅供量子與古典演算法比較示範，**特別注意：`heart_disease.csv` 僅供演算法測試，絕不可用於任何醫療診斷或健康決策**。

| 檔案 | 筆數 | 資料說明 | 原始出處與 Kaggle 對應來源 | 授權 | 處理方式 |
|---|---|---|---|---|---|
| `titanic.csv` | 891 | 鐵達尼號乘客資料（艙等、性別、年齡、同行親屬數、票價、登船港口）與是否生還 | Encyclopedia Titanica / seaborn-data (`titanic.csv`)，對應 Kaggle 經典入門賽 Titanic - Machine Learning from Disaster | 公開教學資料 | 選出主要人口統計特徵欄，轉換性別與是否生還為中文標籤，保留缺值供引擎處理 |
| `penguins.csv` | 344 | 南極帕爾默群島 3 種企鵝（阿德利、帽帶、巴布亞）的島嶼與身體測量數據 | Gorman, K. B., Williams, T. D., & Fraser, W. R. (2014). *PLoS ONE* 9(3): e90081，seaborn-data (`penguins.csv`)，對應 Kaggle Palmer Archipelago (Antarctica) Penguin Data | CC0 1.0 Public Domain | 轉換品種與性別為中文標籤，保留缺值供引擎處理 |
| `heart_disease.csv` | 303 | 美國克里夫蘭診所心臟病體檢資料（13 項生理與心電圖指標）與是否有心臟病 | Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1988). Heart Disease (Cleveland), UCI Machine Learning Repository, https://doi.org/10.24432/C52P4X，對應 Kaggle Heart Disease UCI | CC BY 4.0 | `?` 轉為空白缺值；目標欄 `0` →「無」、`1~4` →「有」（僅作方法比較示範，不可作醫療判斷） |

## 本機實測結果（`engine.js` 分類檢驗，網頁版超過 240 筆會先分層抽樣）

| 資料 | 燈號 | 量子（各折內層選出） | 古典（各折內層選出） | 時間 |
|---|---|---|---|---|
| 鐵達尼號生還預測 (`titanic.csv`) | 黃燈 | 78.5% | 76.7% | 約 50 秒（49.8s） |
| 南極企鵝品種分類 (`penguins.csv`) | 黃燈 | 98.9% | 99.0% | 約 50 秒（49.6s） |
| 心臟病風險預測 (`heart_disease.csv`) | 黃燈 | 81.7% | 81.6% | 約 50 秒（50.0s） |
