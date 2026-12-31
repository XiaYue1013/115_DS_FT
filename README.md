# 資料科學期末專題：迴歸、KNN 與 K-means 的五個應用

## 五個主題

| 主題 | 方法 | 資料 | 主要結果（比較基準） |
|---|---|---|---|
| 一、筆電價格預測 | 迴歸 | Kaggle *Laptop Price*，1,303 筆 | 誤差中位數 12.6%（猜平均 36.1%） |
| 二、手機價格預測與分群 | 迴歸、K-means | Kaggle *Real World Smartphone's Dataset*，980 筆 | 誤差中位數 12.1%（猜平均 53.6%），分 3 群 |
| 三、共享單車租借量預測 | 迴歸 | UCI *Bike Sharing*，17,379 筆 | RMSE 52.4、R² 0.91（猜平均 RMSE 176.9） |
| 四、網購訪客會不會下單 | KNN 分類 | UCI *Online Shoppers Purchasing Intention*，12,330 筆 | F1 0.43（Logistic 迴歸 0.52，全部猜不買 0） |
| 五、批發客戶分群 | K-means | UCI *Wholesale Customers*，440 筆 | 分 2 群，silhouette 0.29 |

## 執行方式

需要 Python 3.11 以上。只有第一次安裝套件需要網路；原始資料已附在 `data/raw/`。

| 系統 | 指令 |
|---|---|
| Windows PowerShell | `.\run_all.ps1` |
| Windows 命令提示字元（或雙擊） | `run_all.bat` |
| macOS／Linux | `./run_all.sh` |

手動執行：

```bash
python -m venv .venv
source .venv/bin/activate          # Windows：.venv\Scripts\activate
pip install -r requirements.txt    # 要用相同版本可改裝 requirements-lock.txt
python run_all.py                  # 分析 → 報告與簡報 → 驗證 → 打包
python run_all.py --documents-only # 只重做報告與簡報
```

加上 `--skip-pdf` 可略過 PDF；沒有安裝 LibreOffice 時也會自動略過。

## 資料整理與切分

| 主題 | 資料整理 | 訓練／測試切分 |
|---|---|---|
| 筆電 | 移除重複 28 筆；`8GB`、`1.37kg`、儲存與 CPU 字串轉成數值 | 同一產品線只出現在其中一邊 |
| 手機 | 沒有快充的空白瓦數補 0；解析度寬高顛倒修正；晶片名稱合併 | 同一產品線只出現在其中一邊 |
| 單車 | 移除加起來就是答案的 `casual`、`registered`；濕度 0 視為缺值 | 以整天為單位 |
| 網購 | 移除重複 125 筆；類別欄位做 one-hot | 分層抽樣 |
| 批發 | 金額取 log 後標準化；通路與地區不放入分群 | 分群沒有標準答案，不切分 |

補值與標準化只用訓練資料學習。

## 主題一、二的延伸分析

用不含品牌的規格模型估價，再和實際售價比較，找出售價偏高或偏低的機型。

| | 筆電 | 手機 |
|---|---|---|
| 預測誤差在 ±20% 內 | 69% | 72% |
| 售價高於規格估價 25% 以上 | 214 款 | 144 支 |
| 售價低於規格估價 20% 以上 | 141 款 | 117 支 |

手機另用 9 個規格做 K-means（不含價格與品牌），三群的價格中位數為 INR 9,589／16,592／34,999。

## 繳交內容與產生的檔案

| 位置 | 內容 |
|---|---|
| `deliverables/期末專題報告.docx` | 書面報告 |
| `deliverables/期末專題簡報.pptx` | 簡報 19 頁，含備忘稿 |
| `deliverables/簡報講稿.md` | 講稿 |
| `deliverables/資料清理前後對照.xlsx` | 逐筆清理紀錄 |
| `outputs/` | 圖表、結果表與模型 |

`deliverables/` 與 `outputs/` 由程式產生，沒有放在版本控制中。

## 程式結構

```text
run_all.py               一鍵重現
src/
  preprocessing.py       主題一、二：規格字串解析與前處理
  datasets.py            主題一、二：讀檔、清理紀錄、切分
  analysis.py            主題一、二：模型、比較、分群、圖表
  extra_topics.py        主題三～五的分析
  documents.py           Word 報告
  extra_docs.py          主題三～五的報告章節
  layout.py              報告版面
  slides.py              簡報
  predict.py             用訓練好的模型預測新資料
  verify.py              自動檢查結果是否一致
  assets/                簡報背景圖
data/raw/                原始資料與下載紀錄
```

## 預測新資料

CSV 欄位與格式需和原始檔相同。

```bash
python src/predict.py --task laptop        --input data/examples/laptop_new.csv --output out/laptop_price.csv
python src/predict.py --task phone         --input data/examples/phone_new.csv  --output out/phone_price.csv
python src/predict.py --task phone-segment --input data/examples/phone_new.csv  --output out/phone_segment.csv  # 0=入門 1=中階 2=高階
```

`--task` 也可用 `laptop-value`、`phone-value`，輸出規格估價與溢價百分比。

## 限制

- 筆電（約 2017–18 年歐元價格）與手機（約 2023 年盧比價格）年份和幣別不同，分開建模，也不代表今日行情。
- 促銷、保固、材質等資料中沒有，價格差異也包含這些因素。
- 網購主題很依賴 `PageValues` 欄位，拿掉後 F1 只剩 0.02。
- 批發客戶兩群的界線不清楚。
- 圖表與分數由程式實際產生；相關性不代表因果。

## 資料來源

- [Laptop Price](https://www.kaggle.com/datasets/muhammetvarli/laptop-price)（Muhammet Varlı，Kaggle）
- [Real World Smartphone's Dataset](https://www.kaggle.com/datasets/abhijitdahatonde/real-world-smartphones-dataset)（Abhijit Dahatonde，Kaggle）
- [Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)、[Online Shoppers Purchasing Intention](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset)、[Wholesale Customers](https://archive.ics.uci.edu/dataset/292/wholesale+customers)（UCI Machine Learning Repository）

下載網址與檔案 SHA-256 記錄在 `data/raw/downloads.json`。
