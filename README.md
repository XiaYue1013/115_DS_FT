# 機器學習期末專題：科技產品規格與定價關係預測

以**筆電**與**智慧型手機**的硬體規格（處理器等級、記憶體、儲存容量、螢幕尺寸／解析度／更新率、重量、品牌）預測售價，再把「實際售價」與「只看規格的預估價」相比，找出**售價高於／低於規格**的機型，畫成市場定位圖，並估計品牌溢價。手機另以 K-means 只用規格切出市場區隔。

兩份資料都是公開的原始檔。文字規格、空白、重複列與命名不一致都來自原檔，沒有人為注入雜訊。

> 舊版（Ames 房價 × Adult 收入）完整保存在 git tag `v2-ames-adult`，本機另有備份 `.archive/v2_ames_adult/`。

## 主題三～五

| 主題 | 方法 | 資料（UCI，原始檔在 `data/raw/`） |
|---|---|---|
| 三、共享單車租借量預測 | 迴歸 | Bike Sharing |
| 四、網購訪客會不會下單 | KNN 分類 | Online Shoppers Purchasing Intention |
| 五、批發客戶分群 | K-means | Wholesale Customers |

程式在 `src/extra_topics.py`（分析）與 `src/extra_docs.py`（報告與簡報），結果在 `outputs/extra_results.json`。下方其餘章節說明主題一、二（筆電與手機定價）。

## 快速開始

需要 Python 3.11 以上。只有首次安裝套件需要網路；**原始資料已附在 `data/raw/`**，之後可以離線重跑。

| 系統 | 指令 |
|---|---|
| macOS／Linux | `./run_all.sh` |
| Windows PowerShell | `.\run_all.ps1` |
| Windows cmd（或雙擊） | `run_all.bat` |

手動執行：

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python run_all.py              # 完整重跑：分析 → 文件 → Excel → PDF → 驗證 → ZIP
python run_all.py --skip-pdf   # 沒有 LibreOffice 時
python run_all.py --documents-only
```

在 4 核 ARM（Raspberry Pi）上完整執行約 3–4 分鐘。

## 資料

| | 筆電 `laptop_price.csv` | 手機 `smartphones.csv` |
|---|---|---|
| 來源 | Kaggle *Laptop Price*（Muhammet Varlı），原始 13 欄版本 | Kaggle *Real World Smartphone's Dataset*（Abhijit Dahatonde） |
| 規模 | 1,303 筆；去重後 1,275 | 980 筆 |
| 價格 | EUR（約 2017–18 年歐洲零售價） | INR（約 2023 年印度市場價） |
| 下載紀錄 | `data/raw/downloads.json`（網址、SHA-256，筆電另經第二個鏡像比對內容一致） | 同左 |

兩份資料的年份與幣別不同，因此分開建模，不直接比價。

## 真實清理了什麼？

| 問題 | 筆電 | 手機 |
|---|---|---|
| 文字規格 | `8GB`、`1.37kg`、`128GB SSD +  1TB HDD`、螢幕字串、CPU／GPU 名稱 → 數值與等級；7 個欄位解析失敗 0 筆 | 已為數值 |
| 重複 | 檔尾 14 款機型被重複收錄，移除 28 筆完全相同列（含價格） | 無完全重複 |
| 名稱變體 | 50 筆：`GTX 960<U+039C>`（希臘字母 Μ 的轉義殘留）、誤標 `GTX 940MX/930MX`、`GTX1080`、尾端空白、`Mac OS X`／`macOS`、`Portégé`／`Portege` | 31 筆晶片名稱合併（`tiger`／`spreadtrum`／`sc9863a` → unisoc） |
| 空白語意 | — | 快充瓦數空白且標示「無快充」→ 0 W（143）；有快充但瓦數不明 → 缺值（68） |
| 格式錯置 | — | 39 支解析度寬高對調 → 統一為長邊／短邊 |
| 非規格欄 | `Product` 只作分組與標示 | `avg_rating` 不是硬體規格，排除 |

每筆重大異動都記在 `outputs/tables/*_cleaning_events.csv`，`deliverables/資料清理前後對照.xlsx` 可篩選查看。

## 研究設計

- **依產品線切分**：同一產品線常有多種配置，價格高度相關。以「品牌＋產品名（去括號配置）」為群組，GroupShuffleSplit 留出 20% 產品線測試，GroupKFold 五折選模。對照實驗顯示，隨機 KFold 的誤差明顯偏低（筆電 0.193 vs 0.216），也就是隨機切分會過度樂觀。
- **目標**：log(價格)；選模指標為 log 價格 RMSE（≈ 相對誤差），另報 MdAPE、±20% 命中率、幣值 MAE。
- **模型**：平均值基準、Ridge（α）、KNN（k、權重）、隨機森林（葉節點、特徵比例）；所有補值、標準化、one-hot 只在訓練折內學。
- **消融**（每次只改一個因素）：清理政策（原始字串／只解析單位／完整解析；手機為通用／語意）、特徵縮放、切分方式、有無品牌。
- **市場定位**：同一演算法、**不含品牌**的規格模型，以 GroupKFold 對全部機型做跨折預估，溢價％ = 實際 ÷ 規格預估 − 1；品牌溢價為中位數，附 bootstrap 95% 區間。
- **K-means**：手機只用 9 個核心規格（不含價格與品牌），比較 k=2…7。k=2 只把 4G 和 5G 分開，所以依預先宣告的規則，在 k≥3 中取 silhouette 最高者（k=3）。

## 主要結果（`outputs/results.json`）

| | 筆電 | 手機 |
|---|---|---|
| CV 選出 | 隨機森林 | 隨機森林 |
| 留出測試 MdAPE | 12.8% | 12.1% |
| 誤差 ±20% 內 | 70% | 72% |
| 高於規格 ≥25% | 213 款（HP EliteBook／ZBook 等商務、工作站線） | 144 支（Vertu、Signature、Porsche Design 等奢華版） |
| 低於規格 ≥20% | 140 款 | 117 支（Pixel 2 XL、Poco F1 等舊旗艦） |

手機 K-means 三個區隔的中位價為 INR 9,589／16,592／34,999。分群時沒有使用價格，但區隔可解釋約 48% 的 log 價格變異。

**誠實呈現**：
- 筆電清理政策在 CV 上「完整解析」最佳，但在測試集上「只解析單位」較低，差距在折間誤差內。
- 移除品牌對誤差影響很小，表示大部分價格可由規格解釋。
- 手機留出集抽到 Vertu 等極端案例，因此測試誤差高於 CV。
- 手機的 iOS／晶片類別會透露品牌，所以品牌溢價估計偏保守。

## 產生的檔案

- `deliverables/期末專題報告.docx`／`.pdf`：30 節，約 35 頁。
- `deliverables/期末專題簡報.pptx`／`.pdf`：19 頁，含講者備忘稿；另有 `簡報講稿.md`。
- `deliverables/資料清理前後對照.xlsx`：11 個工作表，包含清理事件、解析稽核、消融、市場定位、品牌溢價與區隔。
- `outputs/figures/`：27 張圖（PNG＋SVG）；`outputs/tables/`：所有 CSV；`outputs/verification.json`：22 項驗證。

## 用保存的模型預測新 CSV

CSV 使用與原始檔相同的欄位與格式（例如 `Ram=8GB`、`Weight=1.37kg`）；可額外附 `price`、`product`／`model`、`row_id`。

```bash
python src/predict.py --task laptop        --input data/examples/laptop_new.csv --output out/laptop_price.csv
python src/predict.py --task laptop-value  --input data/examples/laptop_new.csv --output out/laptop_value.csv   # 規格預估價與溢價％
python src/predict.py --task phone         --input data/examples/phone_new.csv  --output out/phone_price.csv
python src/predict.py --task phone-value   --input data/examples/phone_new.csv  --output out/phone_value.csv
python src/predict.py --task phone-segment --input data/examples/phone_new.csv  --output out/phone_segment.csv  # 0=入門 1=中階 2=高階
```

## 檔案結構

```text
run_all.py / .sh / .ps1 / .bat   一鍵重現
src/
  preprocessing.py   規格字串解析、語意規則、訓練折內 Pipeline
  datasets.py        讀原檔、清理事件紀錄、產品線分組切分
  analysis.py        模型、消融、市場定位、品牌溢價、K-means、圖表
  layout.py / documents.py   Word／PPT 與講稿
  predict.py         CSV 推論
  verify.py          22 項驗證
data/raw/            原始 CSV 與 downloads.json（唯一納入版本控制的資料）
```

## 限制

- 筆電與手機的年份、幣別不同，結果也不代表今日行情。
- 發表日期、促銷、保固、材質不在資料中，所以溢價殘差也包含這些因素。
- 手機資料可能收錄傳聞或預估價機型，例如 iPhone 7s。
- 處理器等級是預先設定的粗分類，不是跑分。
- 沒有做巢狀 CV。

## 來源

- Muhammet Varlı, *Laptop Price*, Kaggle. https://www.kaggle.com/datasets/muhammetvarli/laptop-price
- Abhijit Dahatonde, *Real World Smartphone's Dataset*, Kaggle. https://www.kaggle.com/datasets/abhijitdahatonde/real-world-smartphones-dataset
- [scikit-learn：避免資料洩漏](https://scikit-learn.org/stable/common_pitfalls.html)、[交叉驗證](https://scikit-learn.org/stable/modules/cross_validation.html)、[分群](https://scikit-learn.org/stable/modules/clustering.html)

資料授權以 Kaggle 原頁面標示為準，本專題僅作課堂研究用途。圖表與分數均由隨附程式實際產生；相關性、重要性與溢價不代表因果。
