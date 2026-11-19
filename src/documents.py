"""Traditional Chinese report, slides and script generated from measured dirty-data experiments."""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
from layout import Report,Deck,INK,TEAL,GRAY,WHITE,BLUE,ORANGE

ROOT=Path(__file__).resolve().parents[1];TAB=ROOT/'outputs'/'tables';DEL=ROOT/'deliverables'
SOURCES=[
 ('[1] De Cock (2011), Ames Housing 原始資料','https://jse.amstat.org/v19n3/decock/AmesHousing.txt'),
 ('[2] Ames 官方資料字典與研究背景','https://jse.amstat.org/v19n3/decock/DataDocumentation.txt'),
 ('[3] Becker & Kohavi (1996), UCI Adult；DOI 10.24432/C5XW20','https://archive.ics.uci.edu/dataset/2/adult'),
 ('[4] UCI Adult 原始下載','https://archive.ics.uci.edu/static/public/2/adult.zip'),
 ('[5] scikit-learn：資料洩漏與 Pipeline','https://scikit-learn.org/stable/common_pitfalls.html'),
 ('[6] scikit-learn：模型評估指標','https://scikit-learn.org/stable/modules/model_evaluation.html'),
]


def read(name):return pd.read_csv(TAB/(name+'.csv'))
def winner(topic):return next(row for row in topic['metrics'] if row['model']==topic['selected_model'])
def count(n):return f'{n:,}'
def f(n,d=3):return f'{n:.{d}f}'
def regrows(rows):return [[z['model'],f"{z['cv_rmse']:,.0f} ± {z['cv_sd']:,.0f}",f"{z['test_rmse']:,.0f}",f"{z['test_mae']:,.0f}",f"{z['test_r2']:.3f}"] for z in rows]
def clsrows(rows):return [[z['model'],f"{z['cv_macro_f1']:.3f} ± {z['cv_sd']:.3f}",f"{z['test_accuracy']:.2%}",f"{z['test_macro_f1']:.3f}",f"{z['test_roc_auc']:.3f}"] for z in rows]


def report(r):
    a=r['ames'];b=r['adult'];qa=a['audit'];qb=b['audit'];wa=winner(a);wb=winner(b);cl=b['clustering'];d=Report()
    for _ in range(3):d.p('')
    d.doc.add_heading('從原始髒資料\n到可驗證的模型',0)
    d.doc.add_heading('Ames 房價迴歸 × Adult 收入分類與分群',2)
    d.p('機器學習期末專題｜完整實證報告','Subtitle')
    d.p('真實缺值、語意辨識、重複紀錄、異常年份、混合型態與清理消融。')
    d.p('RIDGE / KNN / RANDOM FOREST / LOGISTIC / K-MEANS')
    d.p('所有缺值與異常均來自原始公開檔案，未人為注入雜訊；所有分數均由隨附程式實際計算。')
    d.p('新版以真實資料清理為研究核心，包含原始資料、清理事件、學習式前處理、基準模型、獨立測試與可重現交付。')
    d.p('固定 random_state = 42；保留來源原檔；補值、尺度與類別字典只從訓練折學習。')

    d.page('01  研究摘要與問題定義')
    d.p(f"本研究選擇 Ames Housing（{count(qa['raw_rows'])} 筆、82 欄）與 UCI Adult（{count(qb['raw_rows'])} 筆、14 個輸入），分別研究房價迴歸與收入分類，並以 K-means 延伸探索無監督分群。[1–4] 與已清理的套件教學資料不同，這兩份原始檔包含實際缺失標記、格式差異、混合欄位及重複／不合理紀錄。")
    d.p(f"Ames 原始特徵共有 {count(qa['raw_marker_cells'])} 個空白或 NA 標記，其中 {count(qa['documented_absence_cells'])} 格依字典與物理數量確認為無設施；另將 {qa['invalid_year_cells']} 個超出預定合理範圍的年份改為待補值。Adult 有 {count(qb['missing_cells'])} 個 ? 缺值、{count(qb['test_labels_normalized'])} 個帶句點的測試標籤，以及 {qb['removed_rows']} 筆依規則排除的重複／跨集合相同紀錄。")
    d.p(f"Ames 以 2006–2009 年交易訓練，2010 年 {qa['n_test']} 筆交易測試；CV 選出 {a['selected_model']}，測試 RMSE = {wa['test_rmse']:,.0f} 美元、R² = {wa['test_r2']:.3f}。Adult 保留官方切分並清除重複，測試 {count(qb['n_test'])} 筆；CV 選出 {b['selected_model']}，測試 macro F1 = {wb['test_macro_f1']:.3f}。結果限制與清理策略效果另作獨立討論。")
    d.table(['研究問題','可檢驗方式'],[['清理規則有沒有實際執行？','保存重大事件逐筆紀錄、欄位彙總與前後數量。'],['語意清理是否優於通用補值？','相同 Ridge α=10、相同 CV 與測試樣本做三方案對照。'],['缺值該刪除、眾數補值或保留未知類別？','相同 LR C=1；只改訓練處理，測試分母固定。'],['距離模型是否需要前處理？','相同 KNN k、權重與編碼，對照數值轉換與縮放。']])

    d.page('02  整體流程與避免資料洩漏')
    d.p('原始檔 → 保留列號與來源 → 按資料字典正規化 → 清理重複／不可比較紀錄 → 固定訓練及測試歸屬 → 每折內補值、縮放、編碼 → CV 選參數／模型 → 完整訓練重訓 → 一次固定測試評估 → 圖表與文件。')
    d.table(['可事先確定的規則','只能由訓練資料學習的參數'],[['去除首尾空白、? 轉缺值、標籤去句點','數值中位數、類別眾數'],['資料字典定義的 No_Basement 等語意','StandardScaler 均值與標準差'],['交易年＋1 的預定年份檢查規則','1%／99% 分位數截尾界線'],['訓練／測試原始欄位相同的重複稽核','One-hot 類別字典、模型參數、PCA、群心']])
    d.p('字典規則不需要目標值，可一致套用到訓練與測試；學習式轉換全部放入 Pipeline，在各 CV 訓練折內 fit。測試集只 transform / predict。Ames 的折依交易月份前後分開；Adult 以完整輸入特徵雜湊為群組，避免同一特徵組合在同個 CV 折的訓練及驗證中重複。[5]')
    d.p('清理消融不以測試成績反向挑選處理方案；主模型的搜尋範圍與選模指標均固定。報告同時呈現改善與退步的結果。CV 的 ± 為折間標準差，不是信賴區間。')
    d.table(['任務','主選模指標','獨立測試指標'],[['房價迴歸','時間順序五折 RMSE 最小','RMSE、MAE、R²；固定預測 bootstrap 區間'],['收入分類','分層群組五折 macro F1 最大','Accuracy、macro F1、正類 F1、ROC AUC、AP'],['無監督分群','訓練特徵抽樣 silhouette 最大','測試 silhouette、ARI；群集輪廓與收入比例']])

    d.page('03  原始髒資料的實際規模')
    d.table(['項目','Ames Housing','Adult'],[['原始筆數',count(qa['raw_rows']),count(qb['raw_rows'])],['輸入欄位',f"{qa['input_features']}（34 數值＋45 類別）",'14（6 數值＋8 類別）'],['原始特殊標記',f"NA {qa['raw_na_tokens']:,}；空白 {qa['raw_blank_cells']}",f"? {qb['missing_cells']:,}"],['實際語意修正',f"無設施 {qa['documented_absence_cells']:,} 格",f"測試標籤 {qb['test_labels_normalized']:,} 格去句點"],['異常／重複處理',f"{qa['invalid_year_cells']} 個超範圍年份 → 缺值",f"訓練重複 {qb['train_duplicate_rows']}；測試重複 {qb['test_duplicate_rows']}"],['跨集合相同輸入','PID 皆唯一',f"排除 {qb['cross_split_overlap_removed']} 筆測試紀錄"],['清理後待補值格數',count(qa['remaining_missing_cells']),f"原始全集 {qb['missing_cells']:,}；建模集合另見明細"]])
    d.p('Ames 的 NA 多半是合法的「沒有某項設施」，不能把 13,278 個 NA 都宣稱為觀測遺失。真正的空白、與物理數量矛盾的 NA、及超範圍年份，才保留為待補值的缺失值。Adult 的 ? 則代表未知類別，與真正零資本利得、零資本損失不同。')
    d.p('清理前後數量存於 outputs/cleaning_audit.json。重大事件逐筆存於 ames_cleaning_events.csv、adult_cleaning_events.csv；大量首尾空白修正以 adult_whitespace_audit.csv 按來源及欄位完整彙總，沒有把格式修正誤稱為刪除資料。')
    d.p('此專題沒有為了展示清理而加入人造缺值、異常值或重複列；原始檔逐位元組保留在 data/raw/，並附來源與 SHA-256 校驗資訊。')

    d.page('04  主題一｜Ames 房價資料與特徵')
    d.p('Ames Housing 由 De Cock 整理，來源為美國 Iowa 州 Ames 市 2006–2010 年住宅交易與估價資訊，原始檔 2,930 筆、82 欄。目標 SalePrice 是當時成交美元價格。本研究估計在交易相關特徵已知時的價格，不把結果當作今日房市行情或純粹以交易前資訊進行的估價。[1–2]')
    d.table(['特徵群組','代表欄位','處理重點'],[['土地與位置','Lot Area、Lot Frontage、Neighborhood','面寬有真實空白；地段為類別。'],['房屋規格','MS SubClass、Overall Qual、Gr Liv Area','房屋類型雖是數字代碼，仍視為名目類別。'],['時間','Year Built、Year Remod/Add、Yr Sold','相對交易年份檢查合理性；月份視為類別。'],['地下室','Bsmt Qual、Total Bsmt SF 等','NA 必須與地下室面積 0 核對。'],['車庫','Garage Type、Garage Yr Blt、Garage Area','分辨無車庫與未知年份；檢查 2207。'],['其他設施','Alley、Pool QC、Fireplace Qu、Fence','依字典保留明確的無設施類別。'],['交易條件','Sale Type、Sale Condition','只適用於已知這些條件的情境。']])
    d.p('Order 僅作原始列號，PID 僅作地產識別與唯一性稽核；兩者都不進模型。目標也不作輸入，餘下 79 個特徵，其中 34 個數值、45 個類別。完整逐欄對照在 data/ames_dictionary.csv，原始語意在 data/raw/AmesDocumentation.txt。')
    d.p('所有 PID 唯一，未刪除任何 Ames 交易；沒有目標缺值或非正房價。高價與大面積本身不構成資料錯誤，故主分析保留全部觀測，再另外測試截尾策略。')

    d.page('05  主題一｜缺值與無設施的辨識')
    d.pic('ames_missing_target','圖 1　特殊標記數量、語意處理後剩餘缺值與訓練房價分布。',6.4)
    top=read('ames_missingness').head(10)
    d.table(['欄位','原始標記','確認無設施','待補值'],top[['feature','raw_marker_cells','documented_absence_cells','remaining_missing']].values.tolist())
    d.p(f"共 {qa['raw_marker_cells']:,} 個特殊標記中，{qa['documented_absence_cells']:,} 個被重編為 No_*，這是依語意改碼，不是估計補值。加上 {qa['invalid_year_cells']} 個超範圍年份後，尚有 {qa['remaining_missing_cells']} 格缺失、涉及 {qa['rows_with_remaining_missing']} 筆交易。地下室／車庫的少數不一致標記不強行改成無設施。")

    d.page('06  主題一｜可追溯的清理規則')
    d.table(['原始情況','固定規則','清理結果'],[['Alley / Fence / Misc Feature = NA','資料字典明確表示沒有此設施','No_Alley / No_Fence / No_Misc_Feature'],['地下室品質等 = NA','僅在 Total Bsmt SF = 0 時確認無地下室','No_Basement；不一致則保留未知'],['車庫類別 = NA','僅在 Garage Cars = 0 且 Garage Area = 0','No_Garage；不一致則保留未知'],['Fireplace Qu / Pool QC = NA','分別核對 Fireplaces / Pool Area = 0','No_Fireplace / No_Pool'],['空白或 ?','不能推知實際值','保留缺失，交由訓練折內補值'],['Mas Vnr Type = None','None 是原資料的合法類別','No_Veneer，不讓 pandas 誤當 NaN'],['建造／翻修／車庫年份','低於 1800 或高於交易年＋1','改為未知；不猜測正確年份']])
    d.h('實際超範圍紀錄')
    d.table(['原始 row_id','欄位','原值','處理'],[[e['row_id'],e['column'],e['before'],'改為缺值'] for e in qa['invalid_year_examples']])
    d.p('row_id 2261 的車庫年為 2207、交易年為 2007，明顯不合理；沒有證據可直接改成 2007，所以轉缺值。另一筆翻修年 2009、交易年 2007，超過預定容許範圍，屬研究規則判定的可疑值，不能宣稱已證實正確值。交易年＋1 的容許設定用來避免把預售或隔年完工全當錯誤。')
    d.p('無車庫的 Garage Yr Blt 不創造一個虛構建造年份；其缺失由數值補值器處理，並保留缺失指標，且 Garage Type 仍有 No_Garage 類別。這是為建模建立完整矩陣，不代表恢復了真實年份。')

    d.page('07  主題一｜時間切分與前向交叉驗證')
    d.p(f"主測試集固定為 2010 年全部 {qa['n_test']} 筆；2006–2009 年 {qa['n_train']:,} 筆為訓練。這比把所有年份隨機混合更接近用過去交易預測後續交易的情境。所有交易均保留，沒有依價格或模型殘差刪除測試樣本。")
    periods=read('ames_cv_periods')
    d.table(['折','訓練最晚月','驗證起月','驗證迄月','訓練數','驗證數'],periods[['fold','train_month_max','validation_month_min','validation_month_max','n_train','n_validation']].astype(int).values.tolist())
    d.p('以年月組合排序，再以五折擴展視窗建立驗證。每一折訓練最晚月份都早於驗證最早月份；同一月份不跨越訓練與驗證界線。早期折可用資料較少，跨折標準差也反映時間與樣本量差異，不適合當作獨立同分布資料下的標準誤。')
    d.h('每折內完整估計')
    d.p('數值：固定清理規則 → 可選的分位數截尾 → 中位數補值＋缺失指標 → StandardScaler。類別：固定語意改碼 → Unknown 或對照眾數補值 → OneHotEncoder。遇到訓練未見類別以 handle_unknown=ignore 處理。')
    d.p('房價模型以 log(1 + SalePrice) 訓練，預測再用 expm1 還原美元；CV 與測試 RMSE 都在還原後的美元尺度計算。回轉不保證無偏估計原尺度條件平均值，這是模型限制之一。')

    d.page('08  主題一｜訓練相關性與探索分析')
    d.pic('ames_correlation','圖 2　僅用 2006–2009 訓練資料；前八個數值相關特徵與目標。',5.8)
    d.table(['數值特徵','Pearson r'],[[k,f(v)] for k,v in list(a['top_correlations'].items())[:4]])
    d.p('先在訓練資料計算數值相關，再選前八欄繪圖；選擇只用於展示，所有模型仍使用全部 79 個特徵。缺值以可用配對計算相關，沒有先用測試資料補值。品質與面積等變數的關聯可支持解釋，但不能當成因果影響；名目類別不以任意整數編碼計算 Pearson。')

    d.page('09  主題一｜模型與預定搜尋範圍')
    d.pic('ames_log_target','圖 3　右偏的原始房價與 log1p 轉換。',6.2)
    d.table(['模型','參數與共同設定'],[['Mean baseline','直接預測該訓練折原尺度房價平均值。'],['Ridge log-price','α ∈ {1, 10, 100}；lsqr；訓練 log1p(y)。'],['KNN log-price','k ∈ {5, 15, 31}；uniform / distance，共 6 組。'],['Forest log-price','180 棵樹；min_samples_leaf ∈ {1, 3}。']])
    d.p('除平均值基準外，各模型共用語意清理、數值中位數與缺失指標、StandardScaler、Unknown 類別與 one-hot 編碼。森林本身不需要縮放，但保留共同前處理以利比較。所有主模型不使用截尾；截尾另外做固定模型對照，不事後依測試結果加到冠軍模型。')
    d.p('選模以時間 CV 的美元 RMSE 最低為準。所有候選的測試數字都在方案固定後列出作比較，不拿測試集重新選參數。完整網格與每折分數在 outputs/tables/ames_cv_*.csv。')

    d.page('10  主題一｜清理策略消融實驗')
    d.pic('ames_cleaning_ablation','圖 4　固定 Ridge α=10、同樣資料切分與測試筆數。',6.3)
    d.table(['策略','CV RMSE ± SD','測試 RMSE','測試 MAE'],[[z['strategy'],f"{z['cv_rmse']:,.0f} ± {z['cv_sd']:,.0f}",f"{z['test_rmse']:,.0f}",f"{z['test_mae']:,.0f}"] for z in a['cleaning_ablation']])
    d.p('通用方案把所有 NA 當未知、類別以訓練眾數填補；語意方案分開無設施與未知，處理超範圍年份並保留 Unknown。這是兩套處理政策的整體比較，同時改變數個步驟，不能把差異歸因於其中單一規則。')
    d.p('第三方案只在語意方案上增加面積等長尾數值的 1%／99% 截尾，界線由每折訓練資料估計，樣本數不變。它測試抑制極端值是否有用，不把大型或昂貴住宅當錯誤直接刪除。截尾可能損失真實訊號，改善與否必須看實際表格，不能預設一定較好。')

    d.page('11  主題一｜固定 2010 測試結果')
    d.table(['模型','CV RMSE ± SD','測試 RMSE','測試 MAE','測試 R²'],regrows(a['metrics']))
    d.pic('ames_model_comparison','圖 5　時間順序 CV 與獨立 2010 年測試誤差，單位美元。',6.4)
    d.p(f"依 CV 選出 {a['selected_model']}；測試 RMSE = {wa['test_rmse']:,.0f}、MAE = {wa['test_mae']:,.0f}、R² = {wa['test_r2']:.3f}。相對原尺度平均值基準，測試 RMSE 改善 {a['test_rmse_improvement_pct']:.2f}%。超參數為 {json.dumps(wa['best_params'],ensure_ascii=False)}。")
    d.p('本次 Ridge 的測試誤差低於 Forest，仍保留依訓練 CV 選出的 Forest，不因測試排名反向選模。截尾另列為預定消融，不在看過測試後併入候選重新挑選。CV 與測試資料來自不同年份範圍，不應要求兩者數字完全一致。由同一份 CV 選出的最佳分數仍可能偏樂觀；年份間交易組合、價格環境與可用樣本量也會影響表現。')

    d.page('12  主題一｜誤差診斷與特徵解釋')
    d.pic('ames_predictions_residuals','圖 6　實際／預測房價與殘差；測試集完全保留。',6.2)
    d.p(f"固定已訓練模型、固定 2010 年預測，對測試配對抽樣 2,000 次所得 RMSE 95% 百分位區間為 [{a['rmse_bootstrap_ci'][0]:,.0f}, {a['rmse_bootstrap_ci'][1]:,.0f}] 美元；不含選模、重訓、不同年份或地區變動的不確定性。")
    d.pic('ames_importance','圖 7　事後 permutation importance；誤差線為三次置換的標準差。',5.3)
    d.p('置換某欄後 RMSE 增加越多，表示此模型較依賴該欄；相關特徵可能分攤重要性。這張圖僅事後解釋，沒有再用測試重要性篩選特徵或重訓模型，亦不代表因果效果。')

    d.page('13  主題二｜Adult 資料與分類目標')
    d.p('Adult 來自 1994 年人口普查資料的既有萃取檔，研究年收入是否超過 50,000 美元。原始官方訓練檔 32,561 筆、測試檔 16,281 筆，共 48,842 筆；每筆含 14 個輸入與收入標籤。這是歷史資料的二元分類問題，不是估計今日實際收入。[3–4]')
    d.table(['型態','欄位與語意'],[['數值（6）','age、fnlwgt、education_num、capital_gain、capital_loss、hours_per_week'],['類別（8）','workclass、education、marital_status、occupation、relationship、race、sex、native_country'],['目標','<=50K → 0；>50K → 1；測試檔尾端句點先移除。'],['fnlwgt','原資料最終人口權重欄；此處依常見原始特徵設定納入輸入，評估不使用人口加權。'],['education / education_num','保留文字學歷與教育年數；資訊有重疊，是模型解釋限制。']])
    d.p('資料含性別與族群欄位，模型可能學到歷史差異。主要指標描述這份資料上的分類能力，不能推成因果差異；本報告另呈現分組觀察，避免平均分數掩蓋誤差分布。沒有以分組測試表現回頭改閾值。')
    d.p('capital_gain 與 capital_loss 的 0 是合法零值，不能像缺值一樣刪除。? 僅出現在工作類型、職業與原籍國家等類別欄；所有缺值保留到每折訓練流程處理。')

    d.page('14  主題二｜實際清理與格式正規化')
    d.pic('adult_missing_balance','圖 8　原始缺值分布與去重後訓練集類別不平衡。',6.3)
    d.table(['規則','實際處理量'],[['首尾空白去除',f"{qb['trimmed_cells']:,} 格；依欄位完整彙總"],['測試標籤去句點',f"{qb['test_labels_normalized']:,} 筆；例如 >50K. → >50K"],['? → 缺失值',f"workclass {qb['missing_by_feature']['workclass']:,}；occupation {qb['missing_by_feature']['occupation']:,}；native_country {qb['missing_by_feature']['native_country']:,}"],['同來源完全重複列',f"訓練移除 {qb['train_duplicate_rows']}；測試移除 {qb['test_duplicate_rows']}"],['測試輸入與訓練完全相同',f"排除 {qb['cross_split_overlap_removed']} 筆；判定不使用測試收入標籤"]])
    d.p('將 ? 當成普通字串不會讓一般 isna() 找到缺值；訓練與測試標籤格式不一致也可能造成類別對不上，因此必須先做解析與標籤正規化。實際輸入型態、合理範圍與缺值數均輸出稽核，不只是宣告一個補值器。')

    d.page('15  主題二｜去重與分組驗證')
    d.p(f"去除來源內完全相同的整筆紀錄，再排除測試中與訓練 14 個原始輸入完全相同的紀錄；共排除 {qb['removed_rows']} 筆，得到 {qb['n_train']:,} 筆訓練與 {qb['n_test']:,} 筆獨立測試。測試收入沒有參與跨集合判定。未因缺值、少數類別或模型錯誤刪除測試案例。")
    d.p('完全相同欄位不等於能證實為同一個人；本研究把這些觀測視為重複敏感性處理。因為排除規則改變官方測試筆數，結果不與原始官方測試排行榜直接比較。每個排除列號、原來源與原因都保存在 data/adult_split.csv。')
    d.p(f"原始全集仍存在 {qb['conflicting_feature_profiles_all']} 組相同輸入但不同標籤的特徵輪廓。這可能反映資訊不足、不同個體或標記問題，沒有證據可替換其收入，所以保留衝突，而非偷偷挑掉難分類資料。")
    d.h('StratifiedGroupKFold：避免重複輪廓跨折')
    fold=read('adult_cv_assignments').groupby('validation_fold').size()
    d.table(['驗證折','驗證筆數'],[[int(i),int(n)] for i,n in fold.items()])
    d.p('對訓練集以 14 欄輸入雜湊作群組，進行五折分層群組 CV。相同輸入輪廓只能分配到同一折，避免一份近乎相同案例既是訓練又是驗證。雜湊不當作模型特徵；並以實際欄位核對跨集合重複。')

    d.page('16  主題二｜缺值策略與尺度對照')
    d.pic('adult_cleaning_scaling','圖 9　左：同一 Logistic C=1 的缺值策略；右：固定 KNN 的數值轉換對照。',6.4)
    d.table(['缺值策略','使用訓練數','CV F1','測試 Macro F1'],[[z['strategy'],count(z['n_training_used']),f(z['cv_macro_f1']),f(z['test_macro_f1'])] for z in b['cleaning_ablation']])
    d.p('Complete-case 只在各訓練折刪除缺值列；驗證與測試仍評估同一組全部樣本，缺值由該折完整資料所學的前處理處理。另兩方案使用全部訓練樣本，分別以眾數或明確 Unknown 類別處理。不能在每種策略各刪一次測試資料後直接比較分數。')
    d.p('KNN 對照固定相同 k、距離、權重、類別補值與 one-hot，只比較「原始數值不縮放」與「對 fnlwgt／capital_gain／capital_loss 做 log1p 後 StandardScaler」。這是兩個數值轉換的組合效果，不能全歸因於單獨標準化。log1p 保留合法零值，不把高資本利得一律當錯誤。')

    d.page('17  主題二｜混合資料 Pipeline 與 KNN 調參')
    d.p('數值分支：範圍檢查 → 三個長尾欄 log1p → 中位數補值與缺失指標 → StandardScaler。類別分支：首尾空白正規化、? 轉缺值 → Unknown → one-hot。兩分支串接後提供給分類器；編碼字典只由該訓練折估計，未知類別不造成推論失敗。')
    d.table(['模型','預定候選與規則'],[['Majority baseline','永遠預測訓練集多數類別。'],['Logistic regression','C ∈ {0.1, 1, 10}；max_iter=1500；固定機率閾值 0.5。'],['KNN classifier','k ∈ {15, 31, 61}；uniform / distance；歐氏距離。']])
    d.pic('adult_knn_tuning','圖 10　分層群組五折 CV；誤差線為折間標準差。',6.0)
    k=b['best_knn'];d.p(f"KNN 最佳 k = {k['k']}、weights = {k['weights']}，CV macro F1 = {k['cv_macro_f1']:.3f} ± {k['cv_sd']:.3f}。每折先求最大 k 的近鄰，再重用距離計算六個候選的投票，減少重複距離運算；精確平手選較小類別，與 sklearn 規則一致。驗證程式另外比對兩種權重的原生 sklearn 預測。")

    d.page('18  主題二｜分類測試結果')
    d.table(['模型','CV F1 ± SD','Accuracy','Macro F1','ROC AUC'],clsrows(b['metrics']))
    d.pic('adult_classification','圖 11　主要模型比較與勝出模型的測試混淆矩陣。',6.4)
    d.p(f"訓練正類比例 {qb['positive_rate_train']:.2%}，測試正類比例 {qb['positive_rate_test']:.2%}；只猜多數類別也可能有高 Accuracy，因此以 macro F1 選模。CV 選出 {b['selected_model']}，測試 macro F1 = {wb['test_macro_f1']:.3f}，正類 F1 = {wb['test_positive_f1']:.3f}。")
    d.p(f"Accuracy 的 Wilson 95% 區間為 [{b['accuracy_wilson_ci'][0]:.2%}, {b['accuracy_wilson_ci'][1]:.2%}]。此區間僅描述這個留出集合的抽樣不確定性，不涵蓋歷史資料代表性或模型重訓變異。")
    d.table(['類別','Precision','Recall','F1','測試筆數'],[[key,f(b['classification_report'][key]['precision']),f(b['classification_report'][key]['recall']),f(b['classification_report'][key]['f1-score']),int(b['classification_report'][key]['support'])] for key in ['0','1']])

    d.page('19  主題二｜ROC、PR 與分組誤差')
    d.pic('adult_roc_pr','圖 12　勝出模型的 ROC 與 Precision–Recall；虛線為正類比例參考。',6.3)
    d.p(f"ROC AUC = {wb['test_roc_auc']:.3f}，average precision（AP）= {wb['test_average_precision']:.3f}。類別不平衡時，PR 圖可補充 precision／recall 的權衡。這裡報的是 AP，而非把離散曲線梯形面積當成同一指標。分類閾值固定，未透過測試曲線挑閾值。[6]")
    sub=read('adult_subgroup_metrics')
    d.table(['欄位／群組','n','正類比例','Accuracy','正類 Recall'],[[f"{z.field}: {z.group}",count(z.n),f"{z.positive_prevalence:.1%}",f(z.accuracy),f(z.positive_recall)] for z in sub.itertuples()])
    d.p('分組表是事後描述，不是已完成公平性認證。各組樣本量與正類比例不同，平均正確率不能單獨證明同等表現；小組估計亦較不穩定。沒有依這張表改輸入欄位、閾值或重訓模型。')

    d.page('20  主題二｜K-means 與 PCA 延伸')
    d.pic('adult_cluster_selection','圖 13　全訓練特徵分群；以固定抽樣 silhouette 選 k。',6.1)
    d.pic('adult_pca_clusters','圖 14　同一批 1,000 筆隨機測試樣本在訓練 PCA 空間中的收入與群集。',6.1)
    d.p(f"K-means 使用相同混合特徵前處理，完全不輸入 income。比較 k=2…6，n_init=10，以訓練資料固定抽樣 2,000 筆的 silhouette 選出 k={cl['selected_k']}；測試抽樣 silhouette={cl['test_sample_silhouette']:.3f}、全測試 ARI={cl['test_ari']:.3f}。PCA 前兩維只保留 {sum(cl['pca_variance_explained']):.2%} 訓練變異。")
    d.p('群集幾何分離度與收入標籤吻合度衡量不同問題；即使 silhouette 較高，也可能只是年齡、工時或編碼後人口結構，並不等於收入分類成功。群心與 PCA 都只 fit 訓練資料；完整群集數值中位數及收入比例另輸出 CSV，群集編號沒有高低收入意義。')

    d.page('21  研究限制與跨主題結論')
    d.table(['議題','本研究的可支持結論與界線'],[['真實清理','原始資料確有問題且已依規則處理；不能把所有 NA 都當成錯誤。'],['清理效果','用相同模型與相同測試分母比較；語意清理與截尾不保證每次都提升分數。'],['Ames 外推','只測同一城市的後續年份；不能當作其他城市或今日行情。'],['Adult 外推','資料為歷史人口萃取、未做人口加權；去重後測試數亦不同於官方原始基準。'],['選模偏差','最佳 CV 分數受調參影響，未做巢狀 CV；保留獨立測試仍不能取代外部驗證。'],['資料語意','無設施、未知、零值與可疑值分開處理；補值不是恢復真相。'],['分群解釋','one-hot 與標準化影響距離權重；群集不一定對應目標類別。']])
    d.p('缺值可能不是隨機發生。Unknown 保留缺失狀態，但不保證消除缺失機制偏差；完整案例刪除也可能改變族群組成。Adult 去重是重複觀測敏感性處理，不能由相同特徵斷言同一個人。Ames 的合理年份界線是預先定義的研究規則，不代表已人工查證所有物件歷史。')
    d.p('下一步可使用巢狀／重複群組 CV、更晚年份或外部地區資料；對語意規則逐項做更細的消融；比較適合混合資料的距離與分群方法；另以保留的驗證集研究閾值。這些是後續方向，不宣稱本次已執行。')

    d.page('22  重現、檔案與參考資料')
    d.p('建立 Python 3.11+ 虛擬環境後：')
    d.p('python -m pip install -r requirements.txt\npython run_all.py')
    d.p('原始檔已隨附，重跑實驗不需要外部下載。run_all.py 依序完成分析、文件、推論範例、可用時轉 PDF、驗證與 ZIP。requirements-lock.txt 記錄實際套件版本；初版備份留在 .archive/，不混入新版繳交包。')
    d.table(['位置','內容'],[['data/raw/、data/cleaned/','原始檔、字典與固定規則處理後的資料；補值仍只在訓練 Pipeline 內。'],['outputs/tables/','逐筆重大清理事件、空白彙總、缺值表、CV、預測與消融。'],['src/','資料清理、前處理、分析、文件、推論與驗證原始碼。'],['outputs/models/、outputs/results.json','完整 Pipeline 模型、最終指標與稽核。'],['deliverables/','可編輯 Word／PPT、PDF、Markdown 與逐頁講稿。']])
    d.p('環境：'+'；'.join(f'{k} {v}' for k,v in r['environment'].items())+'。')
    for name,url in SOURCES:
        d.p(name);p=d.p(url)
        for run in p.runs:run.font.size=__import__('docx').shared.Pt(8)
    d.p('Ames 來源署名：De Cock, D. (2011), Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project, Journal of Statistics Education 19(3)。Adult：Becker, B. & Kohavi, R. (1996)，UCI，CC BY 4.0。所有圖表為本專題程式繪製。')
    d.save()


def slides(r):
    a=r['ames'];b=r['adult'];qa=a['audit'];qb=b['audit'];wa=winner(a);wb=winner(b);cl=b['clustering'];p=Deck()
    def slide(title,section,note):return p.slide(title,section,note)
    def image_slide(title,section,figure,note,foot):
        s=slide(title,section,note);p.pic(s,figure,.85,1.95,11.65,3.85);p.text(s,1,6.02,11.1,.65,foot,18,GRAY);return s
    s=p.slide('從原始髒資料到可驗證的模型','cover','本次期末專題從真正有問題的原始資料開始。第一主題是 Ames 房價，第二主題是 Adult 收入分類並延伸分群。除了模型，我會說明缺值的語意、異常年份、重複紀錄、混合型態，以及比較不同清理策略後的實際結果。所有數據由原始檔執行產生，沒有刻意注入髒資料。',True)
    p.text(s,.95,.95,11.5,.45,'DIRTY DATA  /  MACHINE LEARNING FINAL PROJECT',15,'7FD3C8',True)
    p.text(s,.95,2,11.7,1.7,'從原始髒資料\n到可驗證的模型',43,WHITE,True)
    p.text(s,1,4.25,11,1.1,'Ames 房價迴歸 × Adult 收入分類與分群\n真實清理・策略消融・獨立測試・可重現交付',22,'C8D8E2')
    p.rect(s,1,5.9,10.8,.6,TEAL,radius=True);p.text(s,1.2,6.03,10.3,.3,'RIDGE  /  KNN  /  RANDOM FOREST  /  LOGISTIC  /  K-MEANS',16,WHITE,True)

    s=slide('研究重點：清理不是附帶步驟','01 / research questions','這次不只問模型能不能預測，也問資料清理規則是否真的被執行，以及是否有實際幫助。Ames 比較通用補值、語意清理與截尾；Adult 比較完整案例刪除、眾數與未知類別。所有方案使用固定測試樣本，避免因為刪掉難案例而得到看似較好的分數。')
    p.bullets(s,1,2,11.4,[('01｜辨識問題，而非全部叫缺值','沒有設施、未知、合法零值、異常年份必須分開。'),('02｜固定模型做清理對照','記錄清理前後數量，驗證策略效果，不預設一定改善。'),('03｜完成兩主題與全部交付','原始檔、清理紀錄、CV、逐筆預測、Word、PPT 與程式。')],23,1.43)

    s=slide('資料規模與問題都比套件範例更完整','02 / raw datasets','Ames 原始兩千九百三十筆、八十二欄，扣掉識別欄及目標後使用七十九個輸入。Adult 近四萬九千筆、十四個混合特徵。兩個來源都保留原檔，資料問題是從實際內容辨識，而不是為了期末展示自行製造。NA 在 Ames 常是合法無設施，問號在 Adult 才是未知欄位。')
    p.table(s,.85,2,11.65,['項目','Ames Housing','UCI Adult'],[['原始筆數','2,930','48,842'],['欄位','82 欄；79 個輸入','14 個輸入＋收入標籤'],['問題','NA 語意、空白、超範圍年份','? 缺值、空白、重複、標籤句點'],['主要任務','成交房價迴歸','收入分類與分群'],['獨立測試','2010 年全部交易','官方測試去重後保留']],col_widths=[2.0,4.82,4.83],row_h=.65,size=18)
    p.text(s,1,6.32,11.1,.3,'來源：De Cock (2011) Ames 原檔與字典；Becker & Kohavi (1996) UCI Adult。',13,GRAY)

    s=slide('先定規則與切分，再學補值與縮放參數','03 / experimental design','清理有兩類。第一類是可以依字典事先確定的規則，例如去空白、問號轉缺值、沒有地下室。第二類需要學習資料分布，例如中位數、眾數、標準差、分位數與類別字典。第二類全部放入每一折訓練 Pipeline，不使用驗證或測試統計。Ames 採時間順序，Adult 採群組分層。')
    p.table(s,.85,2,11.65,['固定規則','每折訓練才估計'],[['空白、?、測試標籤句點正規化','中位數／眾數補值'],['字典與物理零值確認無設施','均值、標準差、one-hot 類別'],['交易年＋1 的年份合理範圍','1%／99% 截尾界線'],['重複與跨集合相同輸入稽核','模型參數、PCA 與 K-means 群心']],col_widths=[5.82,5.83],row_h=.7,size=19)
    p.text(s,1,6.1,11,.55,'所有清理對照使用同一測試分母；測試成績不反向決定處理政策。',19,TEAL,True)

    s=p.slide('主題一：真實混合資料的房價迴歸','ames','Ames 的目標是成交美元價格。研究使用過去二零零六到二零零九年交易，測試二零一零年交易。住宅品質、面積、地下室、車庫與地段共同影響模型，但本次重點是先正確區分無設施與未知，再比較迴歸模型。這不是今日房價行情預測。',True)
    p.text(s,1,1,11,.5,'TOPIC 01  /  AMES HOUSING REGRESSION',16,'7FD3C8',True)
    p.text(s,1,2.1,11.5,1.6,'一個 NA，\n可能是「沒有」，也可能是「未知」。',35,WHITE,True)
    p.text(s,1,4.65,11,1,'2,930 筆原始交易 × 79 個混合輸入\n時間順序 CV → 2010 年獨立測試',23,'C8D8E2')

    image_slide('13,997 個特殊標記，不能全部當遺失','ames / missingness','ames_missing_target','左圖藍色是原始 NA 或空白，橘色是語意規則處理後仍待補值的格數。泳池品質、巷道、圍籬等大量 NA 是沒有這項設施。若通通用眾數補值，可能把沒有泳池的房子填成某種泳池品質。右圖顯示原始房價右偏，這也影響後續模型設計。',f"{qa['raw_marker_cells']:,} 個原始標記 → {qa['documented_absence_cells']:,} 個明確無設施；剩餘 {qa['remaining_missing_cells']} 格待補值。")

    s=slide('用資料字典與數量欄位確認「無設施」','ames / semantic rules','地下室與車庫不能只看到 NA 就直接推論不存在，還要核對面積與數量欄位。例如地下室面積為零時，品質 NA 才改成沒有地下室；車庫同時要求面積與車位數都是零。對無對應數量欄的巷道與圍籬，則依資料字典定義。空白與不一致標記仍保留為未知。')
    p.table(s,.85,2,11.65,['原始情況','確認條件','結果'],[['Bsmt Qual 等 = NA','Total Bsmt SF = 0','No_Basement'],['Garage Type 等 = NA','Garage Cars = 0 且 Area = 0','No_Garage'],['Fireplace Qu = NA','Fireplaces = 0','No_Fireplace'],['Pool QC = NA','Pool Area = 0','No_Pool'],['Alley / Fence = NA','字典明確定義沒有設施','No_Alley / No_Fence'],['空白／矛盾標記','沒有足夠資訊','保留缺失']],col_widths=[3.9,4.6,3.15],row_h=.58,size=17)
    p.text(s,1,6.35,11,.3,'Mas Vnr Type 的字串 None 是合法類別，不能讓預設讀檔當作 NaN。',15,GRAY)

    s=slide('異常年份：不猜測答案，留下處理證據','ames / anomalies','原始列二二六一的車庫建造年是二二零七，但交易年是二零零七，顯然不合理。我們沒有直接猜成二零零七，而是依預定規則改成未知，再由訓練補值器處理。另外一筆翻修年二零零九、交易年二零零七也超過允許的交易年加一，屬規則判定可疑值，不能說已人工證實正確年份。')
    p.table(s,.85,2.1,11.65,['row_id','欄位','原值','交易年','處理'],[['2261','garage_yr_blt','2207','2007','改為缺值'],['2181','year_remod_add','2009','2007','超出預定界線，改為缺值']],col_widths=[1.0,3.0,1.3,1.3,5.05],row_h=.74,size=18)
    p.bullets(s,1,4.65,11,[('規則：1800 ≤ 年份 ≤ 交易年＋1','允許少量預售／隔年完工情況；規則不代表逐筆歷史查證。'),('每一筆重大異動都可追查','ames_cleaning_events.csv 保留列號、欄位、原值、新值與規則。')],20,1.06)

    s=slide('時間切分：過去訓練，後續年份測試','ames / temporal validation','Ames 不是把所有年份隨機切開，而是保留二零一零年三百四十一筆作測試。前四年兩千五百八十九筆用於訓練，五折驗證依月份擴展，每折訓練月份都嚴格早於驗證月份。同月份不跨訓練與驗證，避免知道同時期答案後再測同時期。')
    p.card(s,.85,1.95,5.6,count(qa['n_train']),'2006–2009 年訓練交易');p.card(s,6.85,1.95,5.6,count(qa['n_test']),'2010 年全部測試交易')
    per=read('ames_cv_periods')
    p.table(s,.9,3.55,11.5,['折','訓練最晚月','驗證起月','驗證迄月','驗證筆數'],per[['fold','train_month_max','validation_month_min','validation_month_max','n_validation']].astype(int).values.tolist(),col_widths=[.8,2.8,2.8,2.8,2.3],row_h=.46,size=15)

    image_slide('訓練資料顯示品質與面積的重要關聯','ames / exploratory analysis','ames_correlation','相關矩陣只用訓練期間。圖中選出與房價相關較強的八個數值特徵展示，但不是依此刪選模型欄位，模型仍用七十九欄。名目類別不拿任意數字編碼算 Pearson，缺值也沒有用測試資料先補。品質和面積的關聯不是因果估計。','只用 2006–2009 訓練資料；相關排名僅供繪圖，模型保留 79 個輸入。')

    image_slide('右偏房價：模型在 log1p 目標上學習','ames / target transform','ames_log_target','房價右偏，少數高價物件可能對平方誤差有很大影響。除平均基準外，模型使用 log 一加價格來訓練，再用 expm1 還原美元。評估仍用美元計算，所以各模型與基準能比較。回轉不保證是原尺度條件平均值的無偏估計，報告保留這項限制。','先訓練 log(1 + price)，預測再 expm1；RMSE 與 MAE 仍以美元計算。')

    s=slide('主模型搜尋：把規則固定，再看測試結果','ames / model candidates','我們預先比較平均值、Ridge、KNN 與隨機森林。三個主要模型使用同一套語意清理、補值、標準化與 one-hot。所有超參數由時間 CV 的美元 RMSE 選擇；截尾另作固定模型對照，不在看完測試結果後回頭套到冠軍。這讓模型選擇與測試評估分開。')
    p.table(s,.85,2.05,11.65,['模型','搜尋範圍'],[['平均值基準','預測該訓練折原尺度平均值'],['Ridge log-price','α = 1、10、100'],['KNN log-price','k = 5、15、31；uniform / distance'],['Forest log-price','180 棵樹；葉節點最小樣本 1 或 3']],col_widths=[3.3,8.35],row_h=.72,size=19)
    p.text(s,1,6.1,11,.55,'同一前處理與時間 CV；主選模指標：RMSE 越低越好。',20,TEAL,True)

    image_slide('清理消融：改善不能只靠口頭宣稱','ames / cleaning ablation','ames_cleaning_ablation','這張圖固定 Ridge alpha 等於十、資料切分與測試分母。語意清理在測試集略有改善，但時間 CV 沒有單獨勝過通用眾數補值。加入訓練折內的一到九十九百分位截尾後，CV 與測試誤差都降低。第一組與第二組是整套處理政策比較，不能把差異全歸因於一個步驟；第三組則只額外加入截尾。','相同 Ridge α=10；截尾界線只從訓練折估計，不刪除大面積住宅。')

    s=slide('依 CV 選 Forest；不因測試排名換冠軍','ames / held-out results','主模型時間 CV 選出隨機森林。測試集的 Ridge 誤差其實比森林低，但我們不在看到測試結果後改選模型。截尾 Ridge 是另外預定的消融，不把它事後混入主模型候選後重新挑最好看的測試數字。這同時說明 CV 與後續年份的排名可能不同。')
    p.card(s,.85,1.95,3.65,f"{wa['test_rmse']:,.0f}",'CV 勝出模型：測試 RMSE / USD');p.card(s,4.84,1.95,3.65,f"{wa['test_r2']:.3f}",'CV 勝出模型：測試 R²');p.card(s,8.83,1.95,3.65,f"−{a['test_rmse_improvement_pct']:.1f}%",'相對平均值基準 RMSE')
    p.pic(s,'ames_model_comparison',.85,3.35,11.65,2.95)
    p.text(s,1,6.45,11,.3,'測試 Ridge 較好，仍保留依訓練 CV 選出的 Forest；測試集不反向選模。',14,GRAY)

    image_slide('保留全部測試案例，檢查殘差與不確定性','ames / diagnostics','ames_predictions_residuals','我們保留所有二零一零年測試案例，沒有把大誤差刪掉。左圖比較實際價格與預測，右圖看預測與殘差。固定模型與預測下，對測試配對重抽樣兩千次，可以得到 RMSE 區間，但這不涵蓋重訓、模型選擇或跨城市的不確定性。逐筆預測與重要性均有 CSV 可查。',f"RMSE 95% bootstrap 區間：[{a['rmse_bootstrap_ci'][0]:,.0f}, {a['rmse_bootstrap_ci'][1]:,.0f}] 美元。\n固定預測重抽樣，並非外部城市驗證。")

    s=p.slide('主題二：未知類別、重複紀錄與不平衡分類','adult','第二主題是 Adult 的歷史收入分類。資料量接近五萬筆，真實缺值是問號字串，官方測試標籤又多了句點。還需要處理重複觀測與訓練測試相同輸入，並且考慮多數類別比例高，所以不能只用 Accuracy 判斷。後面也比較不同缺值策略。',True)
    p.text(s,1,1,11,.5,'TOPIC 02  /  ADULT CLASSIFICATION + CLUSTERING',16,'7FD3C8',True)
    p.text(s,1,2.1,11.5,1.6,'原始檔不只缺值，\n連標籤格式都不一致。',37,WHITE,True)
    p.text(s,1,4.65,11,1,'48,842 筆 × 14 個輸入\n?、首尾空白、句點、重複與類別不平衡',24,'C8D8E2')

    s=slide('先修正解析與標籤，再談模型','adult / actual cleaning','空白修正有完整欄位彙總，並不等於刪掉資料。測試檔的一萬六千二百八十一個標籤移除句點後，才能與訓練的收入類別對齊。三個類別欄的問號一共六千四百六十五格，轉成真正缺失。資本利得為零是合法值，不能一併當缺失。')
    p.card(s,.85,1.95,3.65,count(qb['missing_cells']),'? → 真正缺失值');p.card(s,4.84,1.95,3.65,count(qb['test_labels_normalized']),'測試標籤移除句點');p.card(s,8.83,1.95,3.65,count(qb['trimmed_cells']),'首尾空白格式修正')
    p.table(s,.9,3.6,11.5,['欄位／問題','例子','處理'],[['occupation',' ?','去空白，再轉缺失'],['測試收入',' >50K.','→ >50K → 1'],['capital_gain','0','合法零值，保留'],['新增未知類別','訓練未見的工作類型','one-hot 不報錯；按既定規則編碼']],col_widths=[3,3,5.5],row_h=.62,size=18)

    s=slide('去重後保留官方切分，避免跨集合相同輸入','adult / duplicate control','先移除官方訓練內二十四筆完全重複與測試內五筆完全重複，再排除二十六筆與訓練十四個輸入完全相同的測試紀錄。跨集合判定沒有使用測試標籤。相同特徵不保證是同一個人，所以這是重複敏感性處理；新測試筆數也不能直接當作官方原始基準排行榜。')
    p.table(s,.85,2,11.65,['項目','訓練','測試'],[['原始官方筆數','32,561','16,281'],['移除來源內完全重複',str(qb['train_duplicate_rows']),str(qb['test_duplicate_rows'])],['排除與訓練相同輸入','—',str(qb['cross_split_overlap_removed'])],['最終筆數',count(qb['n_train']),count(qb['n_test'])]],col_widths=[5.0,3.32,3.33],row_h=.69,size=19)
    p.text(s,1,6.05,11,.62,'CV 另使用 StratifiedGroupKFold：相同輸入雜湊不跨訓練／驗證折。\n保留標籤衝突案例；不刪除難分類或缺值的測試資料。',18,GRAY)

    image_slide('缺值集中於工作、職業與原籍國家','adult / missingness and imbalance','adult_missing_balance','問號主要分布在工作類型、職業與國家，並非均勻缺失。右邊顯示正類大約只有四分之一，多數類別基準也能得到約百分之七十六正確率。因此模型以 macro F1 選擇，另外報正類 F1、ROC 與 PR，避免只拿整體 Accuracy 當成功。',f"訓練正類比例 {qb['positive_rate_train']:.2%}；少數類別表現不能只靠整體 Accuracy 判斷。")

    image_slide('缺值策略：固定 LR 與測試分母再比較','adult / cleaning ablation','adult_cleaning_scaling','左圖三個缺值策略都用 Logistic C 等於一，也使用相同驗證與測試樣本。完整案例只刪訓練列，所以不會因為把測試中的難案例排除而虛增分數。右圖固定相同 KNN 參數，只改變三個長尾數值的 log1p 與標準化；組合改善不能只歸因於其中一項。','完整案例只刪訓練列；眾數與 Unknown 使用全部訓練資料。測試分母始終相同。')

    s=slide('混合型資料：兩個前處理分支再合併','adult / mixed-type pipeline','數值欄位先做合理範圍檢查，對人口權重及兩個資本欄做 log1p，然後中位數補值、缺失指標與標準化。類別欄位將問號轉缺失，再填 Unknown 並 one-hot。這些轉換都只在訓練折估計。兩分支合併後提供給 Logistic 或 KNN，避免把類別直接硬編成有大小順序的整數。')
    p.rect(s,.9,2.1,5.55,2.65,WHITE,radius=True);p.rect(s,6.85,2.1,5.55,2.65,WHITE,radius=True)
    p.text(s,1.15,2.35,5.0,.45,'數值分支｜6 欄',24,TEAL,True);p.text(s,1.15,3,5,1.4,'範圍檢查 → 三欄 log1p\n中位數＋缺失指標\nStandardScaler',21,INK)
    p.text(s,7.1,2.35,5,.45,'類別分支｜8 欄',24,TEAL,True);p.text(s,7.1,3,5,1.4,'空白與 ? 正規化\nUnknown 類別\none-hot，未知類別不報錯',21,INK)
    p.text(s,1,5.4,11,.8,'分支合併 → Majority / Logistic / KNN\nC = 0.1、1、10；KNN k = 15、31、61，uniform / distance。',21,GRAY)

    image_slide('KNN 調參：快取近鄰，仍維持相同 CV 規則','adult / knn tuning','adult_knn_tuning','因為 Adult 較大，計算每個 k 的近鄰若全部重做會浪費時間。我們每折先求最大六十一個近鄰，再用前十五、三十一及六十一個計算 uniform 或 distance 投票。這不改變 CV 規則，並以原生 sklearn 預測做等價檢查。最佳 k 為六十一、距離權重。',f"最佳 k={b['best_knn']['k']}、{b['best_knn']['weights']}；CV macro F1={b['best_knn']['cv_macro_f1']:.3f} ± {b['best_knn']['cv_sd']:.3f}。")

    s=slide('KNN 的 Macro F1 較佳，Accuracy 並非最高','adult / model comparison','以訓練 CV 的 macro F1 選出 KNN。Logistic 的測試 Accuracy 稍高，但 KNN 的 macro F1 與正類 F1 較好，這說明不同指標看的是不同面向。多數類別基準雖有超過百分之七十六的 Accuracy，卻完全找不到正類。選模指標在看測試前已固定。')
    p.table(s,.85,2.05,11.65,['模型','CV Macro F1','Accuracy','Macro F1','正類 F1'],[[z['model'],f(z['cv_macro_f1']),f"{z['test_accuracy']:.2%}",f(z['test_macro_f1']),f(z['test_positive_f1'])] for z in b['metrics']],col_widths=[3.6,2.2,1.95,1.95,1.95],row_h=.72,size=18)
    p.text(s,1,5.65,11,.8,f"CV 選出：{b['selected_model']}\n測試 Accuracy {wb['test_accuracy']:.2%}；Macro F1 {wb['test_macro_f1']:.3f}。",23,TEAL,True)

    image_slide('錯誤不會消失：混淆矩陣揭露正類漏判','adult / test diagnostic','adult_classification','混淆矩陣顯示正類仍有漏判，不像乾淨小型教學資料容易得到百分之百。圖左同時比較 Accuracy 與 macro F1。Accuracy 的 Wilson 區間只反映留出樣本抽樣，不代表跨年份或不同人群的泛化保證。逐筆預測與機率都輸出，可追溯每個判斷。',f"Accuracy 95% Wilson 區間：{b['accuracy_wilson_ci'][0]:.2%} – {b['accuracy_wilson_ci'][1]:.2%}；並非外部驗證。")

    image_slide('ROC 與 PR：分類品質要看不只一個分數','adult / roc and precision-recall','adult_roc_pr','ROC 用來看不同閾值下真陽性與假陽性的權衡，PR 更直接關注正類的 precision 和 recall。這裡的 AP 是 average precision，沒有把它混稱成另一種梯形 PR 面積。曲線只是評估，不用測試集去挑閾值；所有分類結果仍用事先固定的機率規則。',f"ROC AUC={wb['test_roc_auc']:.3f}；AP={wb['test_average_precision']:.3f}；分類閾值固定，不在測試曲線上挑選。")

    s=slide('平均表現之外，檢查分組誤差與樣本數','adult / subgroup diagnostic','資料包含性別與族群，歷史差異可能影響模型。這張表是事後描述不同群組的樣本數與正類召回率，不是公平性認證，也不是因果分析。各組正類比例、樣本量不同，不能僅憑平均正確率判斷相同待遇；沒有依這些測試結果回頭改欄位或閾值。')
    sub=read('adult_subgroup_metrics')
    p.table(s,.85,2,11.65,['群組','n','正類比例','Accuracy','正類 Recall'],[[f'{z.field}: {z.group}',count(z.n),f"{z.positive_prevalence:.1%}",f(z.accuracy),f(z.positive_recall)] for z in sub.itertuples()],col_widths=[4.75,1.5,1.8,1.8,1.8],row_h=.47,size=14)
    p.text(s,1,6.25,11,.35,'分組結果僅事後描述；不代表已排除偏差，也不當作因果推論。',16,GRAY)

    image_slide('K-means：不輸入收入，用訓練幾何結構選 k','adult / unsupervised selection','adult_cluster_selection','K-means 用完整訓練特徵建立群集，沒有把收入放進去。比較二到六群，每個 k 做十次初始化；為降低成對距離成本，用固定種子抽兩千筆訓練樣本算 silhouette。最後選出四群，再對全部測試樣本指派群心，計算事後 ARI。',f"訓練樣本 silhouette 選 k={cl['selected_k']}；全訓練集 fit，僅 silhouette 固定抽樣 2,000 筆。")

    image_slide('群集不等於收入類別：ARI 只有有限吻合','adult / pca and clusters','adult_pca_clusters','左右是同一批隨機抽的一千筆測試樣本，左邊收入類別，右邊群集。前兩個主成分只保留約四分之一訓練變異，不能用平面圖代表全部結構。測試 ARI 約零點一一，說明幾何群集沒有自然等同高低收入，不能把無監督分群包裝成成功的收入分類。',f"測試 ARI={cl['test_ari']:.3f}；silhouette={cl['test_sample_silhouette']:.3f}；PCA 兩維保留 {sum(cl['pca_variance_explained']):.2%} 變異。")

    s=slide('結論要保留不理想的結果與研究限制','04 / limitations','本專題的結果不是所有清理都變好。語意清理單獨的時間 CV 不一定改善，截尾有幫助但也可能犧牲極端物件資訊。Adult 缺值策略差距不大，KNN 對數值轉換則敏感。K-means 與收入類別只有限吻合。歷史資料、未做巢狀 CV 以及單一來源外推限制，也都需要保留。')
    p.bullets(s,1,2,11.4,[('清理效果需實驗，沒有保證','語意規則、補值、截尾各有假設；不只報進步數字。'),('測試排名不同，不反向改選模型','Ames CV 選 Forest；測試 Ridge 較好也照實呈現。'),('外推與解釋均有限','歷史資料、同一城市／人口萃取；分群與相關不是因果。')],22,1.42)

    s=slide('完整重現：原始資料、清理證據與模型一起交付','05 / reproducibility','原始檔不修改，清理規則和重大事件另存；每筆資料都有列號與切分歸屬。程式保留 CV、預測機率、清理消融、模型和完整指標，再由同一份 JSON 製作報告與投影片。執行 run_all.py 能重新生成，首次安裝套件後不需要再連網抓資料。驗證包含清理數量、重複隔離及已保存模型的一致性。')
    p.bullets(s,1,2,5.4,[('data/raw → cleaned','來源、原值、新值、規則與列號。'),('outputs','CV、消融、預測、圖表與模型。'),('deliverables','Word、PPT、PDF、逐頁講稿。')],21,1.31)
    p.rect(s,7.0,2.2,5.3,2.5,INK,radius=True);p.text(s,7.2,2.55,4.9,1.6,'python -m pip install -r requirements.txt\n\npython run_all.py',17,WHITE)
    p.text(s,7.1,5.1,5.1,1,'來源原檔隨附，分析可離線重跑。\n初版備份保留，新版交付不混舊結果。',18,GRAY)

    s=p.slide('清理不是把資料刪乾淨，而是做可驗證的判斷','conclusion','這次升級的重點是把資料清理變成有證據的研究。知道 NA 是沒有還是未知，知道哪些觀測被移除、依據什麼規則，並用相同模型與測試分母驗證策略效果。最後仍要保留不確定性與限制。完整研究流程讓結果能被重跑、檢查與討論，才是這份專題的主要成果。',True)
    p.text(s,1,1,11,.45,'TAKEAWAYS',16,'7FD3C8',True);p.text(s,1,2,11.3,1.2,'資料清理，是一組\n有依據、可追查、能驗證的判斷。',34,WHITE,True)
    p.text(s,1,3.85,11.1,1.9,'01  無設施、未知、零值與異常分開處理。\n02  固定模型與測試分母，量化策略效果。\n03  不挑掉壞結果，留下完整重現證據。',24,'D3E0E7')
    p.text(s,1,6.2,11,.4,'兩個主題 × 真實髒資料 × 清理消融 × 監督與無監督方法',18,'7FD3C8')

    s=slide('資料與方法來源','references','資料來源為 De Cock 的 Ames Housing 原檔與資料字典，以及 UCI 的 Adult 原始訓練、測試與說明檔。Ames 的字典用來確認無設施語意，Adult 官方資料提供標籤與缺值定義。方法依 scikit-learn 文件與安裝版本驗證。所有圖表由本專題實驗產生，沒有引用網站現成結果。謝謝。')
    for i,(name,url) in enumerate(SOURCES):
        yy=1.95+i*.75;p.text(s,.95,yy,11.5,.27,name,15,INK,True);p.text(s,.95,yy+.32,11.5,.28,url,11,GRAY)
    p.save()
    return len(p.prs.slides)


def stage(r):
    """Condensed 8-minute stage deck: one message per slide, large type, short spoken notes."""
    a=r['ames'];b=r['adult'];qa=a['audit'];qb=b['audit'];wa=winner(a);cl=b['clustering'];p=Deck()
    abl={z['strategy']:z for z in a['cleaning_ablation']}
    def big(s,x,y,w,num,label,accent=TEAL,h=2.1):
        p.rect(s,x,y,w,h,WHITE,radius=True);p.text(s,x+.25,y+.25,w-.5,.9,num,46,accent,True);p.text(s,x+.25,y+1.3,w-.5,.7,label,17,GRAY)
    def figure(title,section,name,note,foot):
        s=p.slide(title,section,note);p.pic(s,name,.85,1.8,11.65,3.95);p.text(s,1,5.9,11.3,.9,foot,19,TEAL,True);return s
    s=p.slide('從原始髒資料到可驗證的模型','cover','各位好，我的專題用兩份真實的髒資料，Ames 房價和 Adult 收入。重點不只是模型準不準，而是資料裡的問題怎麼辨認、怎麼處理，以及處理有沒有真的幫助。約八分鐘。（約 20 秒）',True)
    p.text(s,.95,.95,11.5,.45,'DIRTY DATA  /  MACHINE LEARNING FINAL PROJECT',15,'7FD3C8',True)
    p.text(s,.95,2,11.7,1.7,'從原始髒資料\n到可驗證的模型',46,WHITE,True)
    p.text(s,1,4.25,11,1.1,'Ames 房價迴歸 × Adult 收入分類',26,'C8D8E2')
    p.rect(s,1,5.9,10.8,.6,TEAL,radius=True);p.text(s,1.2,6.03,10.3,.3,'8 MIN TALK  /  真實清理・策略消融・獨立測試',16,WHITE,True)

    s=p.slide('兩份真實資料，兩種髒法','01 / data','兩份資料都是公開的原始檔，沒有人為加雜訊。Ames 有一萬三千多個 NA 或空白，Adult 有六千多個問號，還有六十八萬多格多餘空白。這些問題的意義各不相同，所以不能一律叫缺值。（約 40 秒）')
    big(s,.85,2.0,3.7,count(qa['raw_marker_cells']),'Ames：NA／空白標記\n2,930 筆房屋交易');big(s,4.82,2.0,3.7,count(qb['missing_cells']),'Adult：? 缺值\n48,842 筆收入資料');big(s,8.79,2.0,3.7,count(qb['trimmed_cells']),'Adult：首尾空白\n格式不一致')
    p.text(s,1,4.7,11.3,1.5,'全部來自原始檔，沒有注入雜訊。\n先辨認「這是什麼問題」，再決定怎麼處理。',24,INK,True)

    figure('NA 不等於「遺失」','02 / ames missingness','ames_missing_target','這是 Ames 的第一個發現。圖左藍色是原始的 NA，橘色是規則處理後真正還要補的。泳池、巷道、圍籬的 NA，其實是「沒有這項設施」。如果用眾數亂補，會把沒有泳池的房子補成有泳池。一萬三千多個標記裡，一萬三千二百七十六個其實是無設施。（約 60 秒）',f"{qa['raw_marker_cells']:,} 個標記中，{qa['documented_absence_cells']:,} 個其實是「沒有設施」，只剩 {qa['remaining_missing_cells']} 格真的待補。")

    s=p.slide('規則先行，異常不猜','03 / semantic rules','做法是用資料字典加數量欄位交叉確認。地下室面積是零，品質的 NA 才改成沒有地下室。另一個例子：車庫建造年二二零七，但交易年是二零零七。我不猜它是二零零七，而是改成缺值，並把列號、原值、新值留下來可追查。（約 50 秒）')
    p.table(s,.85,2.0,11.65,['看到的情況','交叉確認','處理'],[['地下室品質 = NA','地下室面積 = 0','No_Basement'],['車庫類型 = NA','車位 0 且面積 0','No_Garage'],['車庫建造年 = 2207','交易年 2007','改缺值，不猜答案']],col_widths=[4.0,3.9,3.75],row_h=.95,size=22)
    p.text(s,1,5.9,11.3,.8,'每筆重大異動都留下列號、原值、新值與規則。',22,TEAL,True)

    s=p.slide('先切分，再學補值','04 / validation','驗證設計是先切分再學參數。Ames 用時間切分：二零零六到零九年兩千五百八十九筆訓練，二零一零年三百四十一筆全部拿來測試。中位數、縮放、截尾界線都只從訓練資料估計，驗證月份一律晚於訓練月份，避免偷看未來。（約 45 秒）')
    big(s,.85,2.0,5.6,count(qa['n_train']),'訓練：2006–2009 年交易',TEAL,2.2);big(s,6.88,2.0,5.6,count(qa['n_test']),'獨立測試：2010 年全部交易','E07A5F',2.2)
    p.text(s,1,4.6,11.3,1.9,'中位數、縮放、截尾界線，只從訓練折估計。\n驗證月份一律晚於訓練月份，不偷看未來。',24,INK,True)

    figure('清理有用嗎？固定模型來量化','05 / cleaning ablation','ames_cleaning_ablation','要證明清理有用，就固定同一個 Ridge 模型和同一批測試案例，只換清理策略。結果要誠實說：語意清理單獨在時間交叉驗證上沒有贏過通用補值；加上只用訓練資料估計的一到九十九百分位截尾後，驗證誤差和測試誤差都明顯下降。（約 60 秒）',f"截尾後 CV RMSE {abl['Generic imputation']['cv_rmse']:,.0f} → {abl['Semantic + clipping']['cv_rmse']:,.0f}；測試 {abl['Generic imputation']['test_rmse']:,.0f} → {abl['Semantic + clipping']['test_rmse']:,.0f} 美元。\n語意清理單獨在 CV 沒有勝出，照實呈現。")

    s=p.slide('CV 冠軍，不等於測試冠軍','06 / held-out result','模型選擇只看訓練期間的交叉驗證，選到隨機森林，二零一零年測試誤差大約兩萬四千六百美元，比平均值基準下降六成七。但測試集上 Ridge 其實更低。我不在看到測試結果後改選模型，因為那就等於拿測試集調參。（約 55 秒）')
    big(s,.85,2.0,3.7,f"{wa['test_rmse']:,.0f}",'Forest 測試 RMSE（美元）');big(s,4.82,2.0,3.7,f"{wa['test_r2']:.3f}",'Forest 測試 R²');big(s,8.79,2.0,3.7,f"−{a['test_rmse_improvement_pct']:.1f}%",'相對平均值基準的 RMSE')
    p.text(s,1,4.7,11.3,1.7,f"測試集上 Ridge 更低（{abl['Semantic cleaning']['test_rmse']:,.0f}），但不事後改選。\n模型只依訓練 CV 決定；測試集只用來報告。",24,INK,True)

    s=p.slide('Adult：先把標籤與缺值修對','07 / adult cleaning','換到 Adult。問號轉成真正的缺值，一共六千四百六十五格；官方測試標籤多了句點，一萬六千多個要去掉才能和訓練對齊。另外移除重複紀錄，並排除與訓練輸入完全相同的測試紀錄，共五十五筆，而且判斷時不用測試標籤。（約 50 秒）')
    excl=qb['train_duplicate_rows']+qb['test_duplicate_rows']+qb['cross_split_overlap_removed']
    big(s,.85,2.0,3.7,count(qb['missing_cells']),'? → 真正缺值');big(s,4.82,2.0,3.7,count(qb['test_labels_normalized']),'測試標籤去掉句點');big(s,8.79,2.0,3.7,str(excl),'重複／跨集合相同輸入而排除')
    p.text(s,1,4.7,11.3,1.7,f"最終訓練 {count(qb['n_train'])}、測試 {count(qb['n_test'])}。\n合法的零值（如資本利得 0）不當成缺失。",24,INK,True)

    s=p.slide('Accuracy 會騙人','08 / adult models','Adult 高收入只佔約四分之一，所以多數類別基準的 Accuracy 就有百分之七十六，卻一個高收入都抓不到，正類 F1 是零。因此我用 macro F1 選模型，選到 KNN。Logistic 的 Accuracy 稍高，但 KNN 在 macro F1 和正類 F1 較好。（約 50 秒）')
    p.table(s,.85,2.0,11.65,['模型','CV Macro F1','Accuracy','Macro F1','正類 F1'],[[z['model'],f(z['cv_macro_f1']),f"{z['test_accuracy']:.2%}",f(z['test_macro_f1']),f(z['test_positive_f1'])] for z in b['metrics']],col_widths=[3.8,2.2,1.9,1.9,1.85],row_h=.85,size=22)
    p.text(s,1,5.75,11.3,1.1,'多數類別基準 Accuracy 76%，卻完全抓不到高收入。\n依 CV 的 macro F1 選 KNN；選模指標在看測試前已固定。',22,TEAL,True)

    s=p.slide('結論：清理要有證據，結果照實說','09 / conclusion','總結三點。第一，辨認問題比盲目補值重要，沒有設施、未知、合法零值要分開。第二，清理效果要用固定模型和固定測試樣本量化，不保證一定變好。第三，限制照實說：單一城市、歷史資料，分群也不等於收入類別。程式和原始資料都附上，一行指令可重現。謝謝，歡迎提問。（約 50 秒）')
    p.bullets(s,1,2.0,11.4,[('辨認問題，而非全部叫缺值','沒有設施、未知、合法零值、異常年份分開處理。'),('清理效果要量化，不保證變好','固定模型與測試分母；語意清理單獨在 CV 並未勝出。'),('限制照實說','單一城市、歷史資料；分群 ARI 只有 %.2f，不等於收入類別。'%cl['test_ari'])],26,1.4)
    p.rect(s,1,6.15,11.3,.6,INK,radius=True);p.text(s,1.25,6.27,10.8,.4,'重現：git clone → ./run_all.sh（原始資料已附，可離線重跑）',17,WHITE,True)
    p.save('期末專題簡報_上台版.pptx','上台版講稿.md','機器學習雙主題實作｜8 分鐘上台講稿','建議時間：約 8 分鐘（各頁括號為建議秒數，合計約 7 分 40 秒），預留提問。完整版見 簡報講稿.md。')
    return len(p.prs.slides)


def main():
    r=json.loads((ROOT/'outputs'/'results.json').read_text());report(r);n=slides(r);stage(r)
    meta={'report_sections':22,'expected_report_pages':23,'slides':n,'figures':15}
    (DEL/'document_manifest.json').write_text(json.dumps(meta,indent=2))
    print(f'Generated dirty-data report, {n} slides, Markdown report and speaker notes.')

if __name__=='__main__':main()
