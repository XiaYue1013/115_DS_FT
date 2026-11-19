# 機器學習期末專題：真實髒資料版

本專題兩個主題使用 **Ames 房價迴歸**與 **UCI Adult 收入分類／分群**。清理的是原始檔實際存在的問題，沒有自行注入缺值、異常或重複列。本版取代原先 Diabetes／Wine 的簡易版本。

## 快速開始

需要 Python 3.11 以上與網路（只有首次安裝套件需要）。**原始資料已附在 `data/raw/`**，分析可離線重跑。

```bash
git clone https://github.com/XiaYue1013/115_DS_FT.git
cd 115_DS_FT
```

### 一鍵執行

clone 後直接執行，腳本會自動建立虛擬環境、安裝套件，並重現完整專題（分析、報告、驗證）：

| 系統 | 指令 |
|---|---|
| macOS／Linux | `./run_all.sh` |
| Windows PowerShell | `.\run_all.ps1` |
| Windows cmd（或雙擊） | `run_all.bat` |

完整執行約數分鐘。腳本後面的參數會傳給 `run_all.py`，例如 `./run_all.sh --skip-pdf`（見下方「一鍵重現」）。沒有 LibreOffice 時會自動跳過 PDF，其餘照常完成。每個作業系統都需各自建立虛擬環境；若 `.venv` 是別的系統建立的，腳本會改用 `.venv-unix`／`.venv-win`。

### 手動安裝

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell：.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python run_all.py
```

repo 只保存原始碼與原始資料；`run_all.py` 會依序重新產生清理後資料、模型、圖表、Word／PPT／Excel／PDF 報告、驗證結果與完整繳交 ZIP。

## 執行後產生的文件

以下檔案不納入版本控制，執行 `run_all.py` 後會出現在 `deliverables/`：

- `期末專題報告.docx`（23 頁）：兩個主題、清理規則與真實異動數、資料字典、關聯性、縮放、模型、清理策略消融、限制與來源。
- `期末專題簡報.pptx`（32 頁，含逐頁講者備忘稿）。
- `期末專題簡報_上台版.pptx`（10 頁，約 8 分鐘）與 `上台講稿.md`：精簡版，每頁一個重點、大字體，講者備忘稿附建議秒數。
- `期末專題報告.pdf`、`期末專題簡報.pdf`：需 LibreOffice。
- `資料清理前後對照.xlsx`：9 個工作表，可篩選重大清理事件的列號、欄位、原值、新值、規則，並檢查消融結果。
- `資料清理摘要.md`、`簡報講稿.md`（完整版，約 20–25 分鐘）、`報告文字版.md`。

封面沒有杜撰姓名、學號或課程名稱，可自行加入個人資訊。原始作業要求 `readme.pptx` 未納入 repo。

## 資料真的清理了什麼？

| 問題 | Ames Housing | UCI Adult |
| --- | --- | --- |
| 原始規模 | 2,930 筆、82 欄；79 個模型輸入 | 48,842 筆；14 個模型輸入 |
| 原始特殊標記 | `NA` 13,278 格、空白 719 格 | `?` 6,465 格 |
| 語意修正 | 13,276 個標記依字典及設施數量改為明確的「無設施」 | `?` 轉真正缺值，保留待訓練流程處理 |
| 格式修正 | 保留合法 `None`；欄位名正規化；數字型名目代碼統一為字串 | 首尾空白修正 683,788 格；16,281 個測試收入標籤移除句點 |
| 年份規則 | 2 個年份超出 `[1800, 交易年+1]`，改為缺值，包括車庫年 `2207` | 不適用 |
| 重複處理 | 沒有重複 PID；未刪除交易 | 訓練完全重複 24、測試完全重複 5；另排除與訓練 14 欄輸入相同的 26 筆測試紀錄 |
| 後續補值 | 語意與年份規則後 723 格待補值；每折內數值中位數＋缺失指標、類別 Unknown | 原始全集 6,465 格未知類別；比較刪訓練列、眾數與 Unknown |

注意：**Ames 的 `NA` 多半是資料字典明確定義的「沒有設施」，不能把 13,278 格都稱為真正觀測遺失。** 地下室以面積 0 核對，車庫同時核對面積及車位數；不一致的標記保持未知。Ames 另外一筆可疑值是翻修年 2009、交易年 2007：這是依預定範圍規則標記，並非已查證的正確年份。沒有把 2207 擅自猜成 2007。

Adult 完全相同的欄位不能證實同一個人；去重是重複觀測敏感性處理。仍保留相同輸入但標籤不同的案例。跨集合比對不用測試收入標籤。去重後的測試筆數與官方原始基準不同，不能直接當作原排行榜比較。

### 清理證據在哪裡？

除 `data/raw/` 外，以下皆為執行 `run_all.py` 後產生的檔案。

- `data/raw/`：來源原檔、資料字典及下載資訊。原始內容與下載 SHA-256 核對；Adult 解壓後也逐檔比對原 ZIP。
- `data/cleaned/`：套用固定語意／格式規則後的資料，**仍保留缺值**，避免在切分前學習補值。
- `outputs/cleaning_audit.json`：清理前後數量、排除數、列數及規則摘要。
- `outputs/tables/ames_cleaning_events.csv`：每個原始缺失標記、異常年份的逐筆重大異動。
- `outputs/tables/adult_cleaning_events.csv`：每個 `?`、測試標籤格式修正與列排除事件。
- `outputs/tables/adult_whitespace_audit.csv`：大量首尾空白修正依來源／欄位完整彙總。
- `data/*_split.csv`：每列的來源與訓練／測試／排除歸屬、排除原因；Adult 另保留特徵雜湊。
- `deliverables/資料清理前後對照.xlsx`：上述清理彙總、逐筆事件與消融結果的可篩選 Excel 版本。

重大事件逐筆記錄；683,788 格首尾空白不逐格展開，而以欄位彙總，避免大量格式紀錄蓋過實質問題。

## 研究設計與難度提升

**Ames：**2006–2009 年 2,589 筆訓練；2010 年全部 341 筆測試。訓練資料依月份做五折前向擴展驗證，同月不跨訓練／驗證。Order、PID、SalePrice 不作輸入，其餘 34 個數值＋45 個類別特徵保留。名目型的 `MS SubClass` 與月份視為類別。

- 基準：原尺度房價平均值。
- Ridge：α = 1、10、100。
- KNN 迴歸：k = 5、15、31；uniform / distance。
- Random Forest：180 棵樹；min_samples_leaf = 1、3。
- 主模型以 log1p(y) 訓練、expm1 回轉，CV 與測試 RMSE 皆以美元計算。
- 清理對照固定 Ridge α=10，比較通用補值、語意清理、語意清理＋面積等長尾欄 1%/99% 截尾。截尾只改值、不刪樣本；界線只由訓練折估計。

**Adult：**保留官方切分並排除重複，最終訓練 32,537、測試 16,250。採五折 StratifiedGroupKFold，同一完整輸入特徵雜湊不跨訓練／驗證。

- 多數類別基準、Logistic C=0.1/1/10、KNN k=15/31/61 與兩種權重。
- 數值分支：合理範圍檢查、三個長尾欄 log1p、中位數與缺失指標、StandardScaler。
- 類別分支：`?`→缺值、Unknown、one-hot；未知類別可推論。
- 固定 Logistic C=1，比較完整案例訓練、眾數補值、Unknown。完整案例方案**只刪訓練列，驗證／測試分母保持一致**。
- 固定 KNN k／權重／類別前處理，比較原始數值不縮放與 log1p＋StandardScaler；這是組合效果，不能全歸因於單一標準化步驟。
- KNN CV 快取每折最大 k 的距離，重用於六個候選；驗證程式比對所選參數與原生 sklearn 的整個第一驗證折分數。
- K-means 比較 k=2…6，全訓練特徵建模；k 以固定抽樣 2,000 筆的訓練 silhouette 選擇，不使用收入標籤。PCA 也只 fit 訓練資料。
- 報告 Accuracy、macro F1、正類 F1、ROC AUC、AP 與分組表現，處理類別不平衡及平均分數的侷限。

### 不只保留好看的結果

Ames 的語意清理在測試集有改善，但單獨在時間 CV 不一定勝過通用補值；截尾消融有較明顯改善。依主模型 CV 選出的模型與 2010 年測試最好的模型也可能不同，報告不因測試排名改選。Adult 缺值策略差距較小，KNN 數值轉換較敏感；無監督群集並沒有自然等同收入類別。完整實際數字見 `outputs/results.json` 與報告，CSV 保留完整精度。

CV 的 ± 是折間標準差，不是信賴區間。Ames 的 RMSE 區間為固定預測 2,000 次配對 bootstrap；分類 Accuracy 使用 Wilson 區間，都不涵蓋模型重訓與外部族群變異。沒有巢狀 CV 或外部城市／新年份人口資料驗證。

## 一鍵重現

Python 3.11 以上；本次實際環境記錄在 `outputs/results.json`。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_all.py
```

Windows 啟用改為 `.venv\Scripts\activate`。首次安裝套件需要網路；**原始資料已附，之後分析可離線重跑**。本次完整版本在 `requirements-lock.txt`；相容平台可用 `pip install -r requirements-lock.txt`。跨 Python／平台可先用 `requirements.txt` 的相容範圍，結果仍應以自己的執行紀錄為準。

完整實驗在本機約數分鐘，視處理器而異。入口依序完成分析、文件、推論範例、清理 Excel、可用時 PDF 轉檔、驗證、SHA-256 與 ZIP。產生檔會以相同名稱更新，原始來源不修改。

```bash
# 無 LibreOffice：仍完成必繳 DOCX、PPTX 與所有分析
python run_all.py --skip-pdf

# 分析已完成，只更新文件、附錄、驗證與 ZIP
python run_all.py --documents-only

# 單獨步驟
python src/datasets.py
python src/analysis.py
python src/documents.py
python src/verify.py
```

有 `libreoffice` 或 `soffice` 時自動轉 PDF；沒有則跳過 PDF。中文字型為 Droid Sans Fallback，其他電腦可用思源黑體／Noto Sans CJK 替代；隨附 PDF 可穩定閱讀。模型在目前 sklearn 版本保存，跨版本建議重新訓練。

## 用保存模型預測 CSV

需先執行 `run_all.py`（或至少 `python src/analysis.py`）產生模型與範例資料。

```bash
python src/predict.py --task ames \
  --input data/examples/ames_new.csv \
  --output outputs/examples/ames_predictions.csv

python src/predict.py --task adult \
  --input data/examples/adult_new.csv \
  --output outputs/examples/adult_predictions.csv

python src/predict.py --task adult-cluster \
  --input data/examples/adult_new.csv \
  --output outputs/examples/adult_clusters.csv

# 獨立的截尾 Ridge 消融模型，與主要 CV 勝出模型分開
python src/predict.py --task ames-clipped \
  --input data/examples/ames_new.csv \
  --output outputs/examples/ames_clipped_predictions.csv
```

CSV 使用同一原始量測尺度，需包含該主題全部輸入欄；可加 `row_id`、`target`、`income`、`SalePrice`、`Order`、`PID` 作中繼資料，這些不作模型特徵。欄位名會正規化、欄序會對齊；缺少必要欄或出現無限值會報錯。保留 `NA`／`None`／空白讓清理器依來源判讀，不要先對全資料做補值或縮放。範例是固定測試集前五筆，示範格式，並非額外蒐集的新案例。群集編號不等於收入類別。

若自行讀 CSV，請保留 `keep_default_na=False`，由清理器判斷 `None` 和 `NA` 的語意。數字型名目代碼會統一為字串，避免 CSV 型態推斷導致不同編碼。

## 檔案結構

```text
以下為執行後的完整樣貌；repo 內只有 run_all.*、requirements*.txt、README.md、src/ 與 data/raw/。

run_all.py / .sh / .ps1 / .bat                   分析、文件、清理 Excel、驗證與打包
requirements.txt               相容版本範圍
requirements-lock.txt          實際套件版本
src/
  datasets.py                  原始資料、清理事件、切分與稽核
  preprocessing.py             語意清理、數值轉換與混合 Pipeline
  analysis.py                  CV、清理消融、模型、分群與 15 組圖表
  layout.py / documents.py     23 頁 Word、32 頁 PPT 與逐頁講稿
  predict.py                   CSV 推論與欄位檢查
  verify.py                    原檔、清理、分割、模型與文件驗證
data/                          除 raw/ 外皆由 run_all.py 產生
  raw/                         原始來源、原字典、下載 SHA-256（唯一納入版本控制的資料）
  cleaned/                     固定規則清理後資料，仍保留缺值
  ames.csv / adult.csv         正規化欄名的原始特徵與 target
  *_split.csv                  每筆訓練／測試／排除與原因
  *_dictionary.csv             模型欄名、原始欄名與型態
  examples/                    五筆推論格式範例
  source_checksums.json        原始檔校驗值
outputs/                       全部由 run_all.py 產生
  results.json                 完整結果與環境
  cleaning_audit.json           真實清理前後數量
  verification.json             驗證結果
  figures/                     15 張 PNG 與 SVG
  tables/                      清理事件、CV、預測、消融、分組等 CSV
  models/                      含前處理的完整模型、PCA
  examples/                    範例推論結果
  previews/                    本機版面檢查用，不納入交付 ZIP
deliverables/                  由 run_all.py 產生：Word、PPT、PDF、Excel、Markdown 與講稿
SHA256SUMS.json                交付檔案校驗值（產生）
期末專題完整繳交.zip            完整繳交包（產生）
```

## 驗證項目

驗證原始下載 SHA-256 與解壓來源一致、清理前後真實數量、無設施判讀、異常年份、逐筆重大事件、測試標籤去句點與實際 55 筆排除。核對時序／群組切分不洩漏、相同特徵不跨測試、補值與尺度及截尾只由訓練資料估計。

另檢查保存模型與 CSV 全部主要測試指標相符、欄序／CSV 型態不改變推論、未知類別可處理、KNN 快取 CV 等價、各消融測試分母一致、K-means／PCA 只 fit 訓練、圖表完整、Word 22 個章節與 32 張投影片均有講稿且物件不越界。PDF 存在時核對 23／32 頁且無空白頁；版面另以渲染預覽人工檢查。

## 來源與署名

- De Cock, D. (2011). *Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project*. Journal of Statistics Education, 19(3)。[原始資料](https://jse.amstat.org/v19n3/decock/AmesHousing.txt)、[資料字典](https://jse.amstat.org/v19n3/decock/DataDocumentation.txt)。本專題保留原檔，另轉存欄位正規化與清理版本。
- Becker, B. & Kohavi, R. (1996). *Adult* [Dataset]. UCI Machine Learning Repository. [資料頁](https://archive.ics.uci.edu/dataset/2/adult)、[DOI 10.24432/C5XW20](https://doi.org/10.24432/C5XW20)、[原始 ZIP](https://archive.ics.uci.edu/static/public/2/adult.zip)。CC BY 4.0；本專題正規化標籤、缺值、格式並依上述規則排除重複觀測。
- [scikit-learn：避免資料洩漏](https://scikit-learn.org/stable/common_pitfalls.html)
- [scikit-learn：模型評估指標](https://scikit-learn.org/stable/modules/model_evaluation.html)

圖表與分數由隨附程式實際產生。相關性、係數、重要性與分組差異不當作因果結果。
