"""Traditional Chinese report, slides and scripts generated from measured results; no invented scores."""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
import extra_docs
import slides
from layout import Report,INK,TEAL,GRAY,WHITE,BLUE,ORANGE

ROOT=Path(__file__).resolve().parents[1];TAB=ROOT/'outputs'/'tables';DEL=ROOT/'deliverables'
SOURCES=[
 ('[1] Muhammet Varlı, Laptop Price（Kaggle，原始 13 欄、歐元價格版本）','https://www.kaggle.com/datasets/muhammetvarli/laptop-price'),
 ('[2] Abhijit Dahatonde, Real World Smartphone\'s Dataset（Kaggle）','https://www.kaggle.com/datasets/abhijitdahatonde/real-world-smartphones-dataset'),
 ('[3] 下載鏡像與 SHA-256：data/raw/downloads.json','https://huggingface.co/datasets/jason1966/abhijitdahatonde_real-world-smartphones-dataset'),
 ('[4] scikit-learn：資料洩漏與 Pipeline','https://scikit-learn.org/stable/common_pitfalls.html'),
 ('[5] scikit-learn：GroupKFold 與分組交叉驗證','https://scikit-learn.org/stable/modules/cross_validation.html'),
 ('[6] scikit-learn：K-means 與 silhouette','https://scikit-learn.org/stable/modules/clustering.html'),
]
ZH={'Mean baseline':'平均值基準','Ridge':'Ridge 迴歸','KNN':'KNN 迴歸','Random forest':'隨機森林'}
CUR={'laptop':'EUR','phone':'INR'}


def read(name):return pd.read_csv(TAB/(name+'.csv'),keep_default_na=False)
def winner(t):return next(z for z in t['metrics'] if z['model']==t['selected_model'])
def count(n):return f'{n:,}'
def f(n,d=3):return f'{n:.{d}f}'
def pct(v,d=0):return f'{v:+.{d}f}%'
def money(topic,v):return f"{CUR[topic]} {v:,.0f}"
STRAT={'Raw strings (no parsing)':'原始字串（不解析）','Units parsed only':'只解析單位','Full spec parsing':'完整規格解析',
 'Generic blanks = unknown':'通用：空白一律未知','Semantic cleaning':'語意清理','Random KFold (variants may leak)':'隨機 KFold（同款配置可能洩漏）',
 'GroupKFold by product line':'依產品線 GroupKFold','Unscaled numeric':'數值不縮放','StandardScaler':'StandardScaler 標準化',
 'Specs + brand':'規格＋品牌','Specs only (no brand)':'只用規格（不含品牌）'}
def zh(m):return ZH.get(m,STRAT.get(m,m))
def best_test(t):return min(t['metrics'][1:],key=lambda z:z['test_rmse_log'])['model']
def example(ev,rule):
    rows=ev[ev.rule==rule];better=rows[rows.before.str.strip()!=rows.after.str.strip()]
    z=(better if len(better) else rows).iloc[0];return z.before.strip(),z.after.strip()


def regrows(t):return [[zh(z['model']),f"{z['cv_rmse_log']:.3f} ± {z['cv_sd']:.3f}",f(z['test_rmse_log']),f"{z['test_mdape']:.1%}",f"{z['test_within_20pct']:.0%}",f(z['test_r2_log'])] for z in t['metrics']]
def ablrows(rows,test=True):return [[zh(z['strategy']),f"{z['cv_rmse_log']:.3f} ± {z['cv_sd']:.3f}"]+([f(z['test_rmse_log'])] if test else []) for z in rows]


def selection_note(t):
    chosen=t['selected_model'];bt=best_test(t)
    if bt==chosen:return f"CV 選出的{zh(chosen)}在留出測試也是誤差最低的模型，CV 與測試排名一致。"
    return f"留出測試中誤差最低的是{zh(bt)}，與 CV 選出的{zh(chosen)}不同；依預先規則仍保留 CV 結果，不以測試成績反向選模。"


def policy_note(topic,t):
    rows=t['cleaning_ablation'];cvbest=min(rows,key=lambda z:z['cv_rmse_log']);tebest=min(rows,key=lambda z:z['test_rmse_log'])
    cv='、'.join(f"{zh(z['strategy'])} {z['cv_rmse_log']:.3f}" for z in rows);te='、'.join(f"{z['test_rmse_log']:.3f}" for z in rows)
    text=f"固定 Ridge α={t['ridge_alpha_ablation']:g}、同一 CV 折與測試列，只改清理政策：CV RMSE(log) 依序 {cv}；測試依序 {te}。"
    if cvbest['strategy']==tebest['strategy']:text+=f"{zh(cvbest['strategy'])}在 CV 與測試都最佳。"
    else:text+=f"CV 最佳是{zh(cvbest['strategy'])}，測試最佳卻是{zh(tebest['strategy'])}；差距在折間標準差範圍內，不能宣稱某一政策在測試上必然勝出。"
    return text


def brand_note(topic,t):
    a,b=t['brand_ablation'];d=b['cv_rmse_log']-a['cv_rmse_log']
    return (f"把品牌從輸入移除，CV RMSE(log) 從 {a['cv_rmse_log']:.3f} 變為 {b['cv_rmse_log']:.3f}（差 {d:+.3f}）。"
        +("差距很小，表示大部分價格差異已由規格解釋；品牌溢價主要是少數品牌或產品線的現象，而非全面性的定價因素。" if abs(d)<.02 else "品牌確實提供規格以外的定價資訊。"))


def top_unique(topic,above=True,n=5):
    pos=read(f'{topic}_positioning');pos['premium_pct']=pos.premium_pct.astype(float)
    pos['base']=pos['name'].str.replace(r'\s*\(.*$','',regex=True);pos['key']=pos.base.str.lower()
    pos=pos.sort_values('premium_pct',ascending=not above).drop_duplicates('key')
    out=[]
    for _,z in pos.head(n).iterrows():
        k=(read(f'{topic}_positioning')['name'].str.replace(r'\s*\(.*$','',regex=True).str.lower()==z.key).sum()
        out.append(f"{z.base}（{pct(z.premium_pct)}"+(f"，同線 {k} 種配置中最{'高' if above else '低'}" if k>1 else '')+"）")
    return '、'.join(out)


def significant(t):
    sig=[z for z in t['brand_premium'] if z['ci_low_pct']>0 or z['ci_high_pct']<0]
    return '、'.join(f"{z['brand']} {pct(z['median_premium_pct'],1)}" for z in sorted(sig,key=lambda z:-z['median_premium_pct'])) or '無'


def premium_text(topic,t,n=3):
    bp=t['brand_premium'];hi=bp[-n:][::-1];lo=bp[:n]
    return ('、'.join(f"{z['brand']} {pct(z['median_premium_pct'],1)}" for z in hi),'、'.join(f"{z['brand']} {pct(z['median_premium_pct'],1)}" for z in lo))


def typename_premium():
    pos=read('laptop_positioning');raw=pd.read_csv(ROOT/'data'/'laptop.csv',dtype=str,keep_default_na=False).set_index('row_id')
    pos['type']=raw.loc[pos.row_id.astype(str),'typename'].values;pos['premium_pct']=pos.premium_pct.astype(float)
    g=pos.groupby('type').premium_pct.agg(['size','median',lambda s:(s>=25).mean()]).sort_values('median',ascending=False)
    return [[k,int(r['size']),pct(r['median'],1),f"{r.iloc[2]:.0%}"] for k,r in g.iterrows()]


def report(r):
    L=r['laptop'];P=r['phone'];ql=L['audit'];qp=P['audit'];wl=winner(L);wp=winner(P);cl=P['clustering'];d=Report()
    for _ in range(3):d.p('')
    d.doc.add_heading('科技產品規格\n與定價關係預測',0);d.md.append('# 科技產品規格與定價關係預測\n')
    d.doc.add_heading('筆電 × 智慧型手機｜規格預估價、性價比殘差與市場定位',2)
    d.p('機器學習期末專題｜完整實證報告','Subtitle')
    d.p('處理器等級、記憶體、儲存容量、螢幕尺寸／解析度／更新率、重量、品牌 → 預測售價。')
    d.p('RIDGE / KNN / RANDOM FOREST / K-MEANS / 性價比殘差')
    d.p('兩份資料均為公開原始檔；文字規格、空白、重複與命名不一致都來自原檔，未人為注入雜訊。所有分數由隨附程式實際計算。')
    d.p('固定 random_state = 42；以「產品線」為單位切分，同款不同配置不會同時出現在訓練與測試。')

    d.page('01  研究摘要與問題定義')
    d.p(f"本研究以筆電（{count(ql['raw_rows'])} 筆、歐元標價）[1] 與智慧型手機（{count(qp['raw_rows'])} 筆、印度盧比標價）[2] 兩份真實規格表，研究「硬體規格能解釋多少售價」，並把模型的規格預估價與實際售價相比，找出售價高於或低於規格的機型，繪製市場定位圖。")
    d.p(f"筆電以 CV 選出{zh(L['selected_model'])}，留出產品線測試中位數絕對百分比誤差（MdAPE）{wl['test_mdape']:.1%}、{wl['test_within_20pct']:.0%} 的機型誤差在 ±20% 內。手機選出{zh(P['selected_model'])}，MdAPE {wp['test_mdape']:.1%}、±20% 內比例 {wp['test_within_20pct']:.0%}。兩者相對平均值基準的 log RMSE 分別降低 {L['baseline_improvement_pct']:.0f}% 與 {P['baseline_improvement_pct']:.0f}%。")
    a=L['positioning_counts'];b=P['positioning_counts']
    d.p(f"以「不含品牌」的規格模型做跨折預估後：筆電有 {a.get('Priced above specs (>= +25%)',0)} 款售價高出規格預估 25% 以上、{a.get('Priced below specs (<= -20%)',0)} 款低 20% 以上；手機分別為 {b.get('Priced above specs (>= +25%)',0)} 與 {b.get('Priced below specs (<= -20%)',0)} 款。另以 K-means 只用規格（不含價格與品牌）將手機分成 {cl['selected_k']} 個市場區隔。")
    d.table(['研究問題','可檢驗方式'],[['規格能預測多少價格？','產品線分組 CV 選模，留出產品線測試；報告 log RMSE、MdAPE、±20% 命中率。'],['哪些機型「貴得超出規格」或「便宜得划算」？','不含品牌的規格模型，以跨折預估價計算溢價％，畫市場定位圖。'],['品牌在規格之外加價多少？','同規格模型殘差依品牌取中位數，附 bootstrap 95% 區間。'],['清理與縮放真的有用嗎？','固定模型，只改清理政策、縮放與切分方式做消融。'],['手機市場可分成哪些規格區隔？','K-means 只用 9 個核心規格，silhouette 選 k，再看各區價格。']])

    d.p('本報告共五個主題：筆電定價（主題一）、手機定價（主題二）、共享單車租借量（主題三，迴歸）、網購成交（主題四，KNN）、批發客戶分群（主題五，K-means）。第 01–19 節為主題一、二，第 20–28 節為主題三至五。')

    d.page('02  整體流程與避免資料洩漏')
    d.p('原始檔 → 保留列號 → 規格字串解析與命名正規化 → 移除完全重複列 → 依「品牌＋產品線」分組切分 80/20 → 每折內補值、縮放、one-hot → GroupKFold 選參數 → 全訓練重訓 → 一次留出測試 → 規格模型跨折預估 → 市場定位與品牌溢價。')
    d.table(['固定規則（不看價格，逐列套用）','只能由訓練資料學習'],[['「8GB」「1.37kg」去單位轉數值','數值中位數補值'],['「128GB SSD + 1TB HDD」拆成 SSD／HDD／Flash／Hybrid','StandardScaler 均值與標準差'],['螢幕字串拆出解析度、IPS、觸控，計算 PPI','One-hot 類別字典'],['CPU 字串 → 系列、等級、時脈；GPU → 品牌與等級','模型參數、K-means 群心、PCA'],['無快充的空白瓦數 → 0 W；手機直橫解析度對調','—']])
    d.p('規格解析與語意規則只依該列內容，不需要價格，可一致套用到訓練與測試；所有學習式轉換放在 Pipeline 中，於每個 CV 訓練折內 fit。[4]')
    d.p('同一產品線常有多種配置（例如同款不同 RAM／容量），彼此價格高度相關。若隨機切分，模型可能在測試時「看過」幾乎相同的機型。因此切分與 CV 都以產品線為群組：GroupShuffleSplit 留出 20% 產品線，GroupKFold 做五折。[5]')
    d.p('價格右偏且跨越 30 倍以上，模型以 log(價格) 訓練；主選模指標為 log 價格的 RMSE，約等於相對誤差，避免少數高價機主宰評估。另報 MdAPE、±20% 命中率與幣值 MAE。CV 的 ± 為折間標準差，不是信賴區間。')

    d.page('03  兩份原始資料的實際問題')
    d.table(['項目','筆電 Laptop Price','手機 Smartphones'],[
        ['原始規模',f"{count(ql['raw_rows'])} 筆 × {ql['raw_columns']} 欄",f"{count(qp['raw_rows'])} 筆 × {qp['raw_columns']} 欄"],
        ['價格',f"EUR {ql['price_min']:,.0f} – {ql['price_max']:,.0f}（中位 {ql['price_median']:,.0f}）",f"INR {qp['price_min']:,.0f} – {qp['price_max']:,.0f}（中位 {qp['price_median']:,.0f}）"],
        ['主要問題','規格全為文字字串（單位、組合儲存、CPU／GPU 名稱）','空白欄位 309 格，語意不一；解析度直橫不一致'],
        ['重複',f"完全重複 {ql['duplicate_rows_removed']} 列（檔尾循環爬取）→ 移除",f"無完全重複；{qp['same_spec_different_name_rows']} 組規格相同但名稱不同 → 保留"],
        ['命名不一致',f"{ql['name_variant_events']} 個 CPU／GPU／OS／產品名變體",f"{qp['chip_line_merges']} 個晶片名稱合併（如 spreadtrum → unisoc）"],
        ['切分單位',f"{ql['product_groups']} 條產品線；訓練 {ql['n_train']}／測試 {ql['n_test']}",f"{qp['product_groups']} 個基本機型；訓練 {qp['n_train']}／測試 {qp['n_test']}"]])
    d.p('兩份資料都不是套件內建的乾淨教學資料：筆電幾乎沒有空白，但所有關鍵規格都是需要解析的字串；手機欄位已是數值，但空白的意義各不相同。清理事件逐筆存於 outputs/tables/*_cleaning_events.csv，可在「資料清理前後對照.xlsx」篩選。')
    d.p('筆電原始 laptop_ID 最大為 1320，但只有 1303 列，ID 有 17 個缺號；本研究保留原 ID 作為列號，不重新編號。手機原檔沒有 ID，依檔案順序編號 1–980。')

    d.page('04  主題一｜筆電資料與預測目標')
    d.p('Laptop Price 是 Kaggle 上廣泛使用的筆電規格與歐元售價資料，約為 2017–2018 年的歐洲零售標價。[1] 預測目標為 Price_euros；本研究估計的是「該資料蒐集當時、在已知規格下的標價」，不是今日行情。')
    d.table(['原始欄位','例子','用途'],[['Company','Dell、HP、Apple','品牌（類別）'],['Product','EliteBook 850','只用於分組與標示，不作輸入'],['TypeName','Notebook、Gaming、Ultrabook','機種類型（類別）'],['Inches','15.6','螢幕尺寸（數值）'],['ScreenResolution','IPS Panel Full HD / Touchscreen 1920x1080','解析度、IPS、觸控、PPI'],['Cpu','Intel Core i7 7700HQ 2.8GHz','處理器系列、等級、時脈、高效能 H 系列'],['Ram / Memory','8GB；128GB SSD +  1TB HDD','記憶體與各類儲存容量'],['Gpu','Nvidia GeForce GTX 1050','顯示晶片品牌與等級'],['OpSys / Weight','Windows 10；1.37kg','作業系統家族、重量']])
    d.p(f"模型輸入為 10 個原始欄位；解析後成為 {L['feature_counts']['numeric']} 個數值與 {L['feature_counts']['categorical']} 個類別特徵。laptop_ID 與 Product 不作輸入，避免模型記住特定型號名稱。")

    d.page('05  主題一｜把規格字串變成可計算的特徵')
    d.pic('laptop_cleaning','圖 1　左：逐筆清理事件；中：原始字串種類與解析後數值組合；右：訓練價格分布（對數軸）。',6.5)
    pa=read('laptop_parse_audit')
    d.table(['原始欄位','原始字串種類','解析成功','失敗','產生的特徵'],pa[['source_column','raw_unique_strings','cells_parsed','parse_failures','derived_features']].values.tolist())
    d.p('處理器等級採預先固定的序位規則：Celeron／Atom／AMD E 系列 = 1、Pentium／AMD A6–A9 = 2、Core i3／Core M／AMD A10–A12／FX = 3、Core i5／Ryzen = 4、Core i7 = 5、Xeon = 6。規則依產品定位而非價格制定，並另保留 CPU 系列類別與時脈，讓模型自行學習差異。')
    d.p('GPU 依名稱分成內顯、入門獨顯、遊戲中階（GTX 1050／1060、RX 560–580）、遊戲高階（GTX 1070／1080／980）與工作站（Quadro、FirePro）。AMD A 系列 APU 回報的 Radeon R2–R7（無 M 型號）是內建顯示，歸為內顯。TB 以 1000 GB 計，與廠商標示一致。')

    d.page('06  主題一｜名稱變體、重複列與可追溯規則')
    ev=read('laptop_cleaning_events');ec=ev.rule.value_counts()
    d.table(['規則','筆數','實例（原值 → 處理後）'],[[k,int(v),'{} → {}'.format(*example(ev,k))] for k,v in ec.items()])
    d.p(f"laptop_ID 1279–1292 的 14 款機型在檔尾 1293–1320 又各出現兩次（共三次），所有欄位（含價格）完全相同，判定為爬取重複，保留第一筆、移除 {ql['duplicate_rows_removed']} 筆。另有 {ql['same_spec_different_price_rows']} 列規格完全相同但價格不同，屬於正常的零售價差，予以保留；它們屬同一產品線，分組切分後不會跨越訓練與測試。")
    d.p('名稱變體包含：GPU 字串尾端多餘空白、「GTX1080」少空格、同一產品線大小寫不一（「ZBook」／「Zbook」，分組鍵已忽略大小寫）、「GTX 960<U+039C>」（希臘字母 Μ 在轉檔時殘留成轉義字串，實為 960M）、「GTX 940MX／930MX」誤標為 GTX（這兩款屬入門 GeForce，不是 GTX 遊戲卡）、「Mac OS X」與「macOS」並存、「Portégé」與「Portege」重音不一致。這些若不處理，one-hot 會把同一顆晶片當成不同類別，或把入門顯卡分到遊戲等級。')

    d.page('07  主題一｜產品線分組切分與交叉驗證')
    d.p(f"分組鍵 = 品牌 + 產品名（去重音、小寫、去除括號內配置說明）。{ql['product_groups']} 條產品線中，{ql['train_groups']} 條（{ql['n_train']} 筆）為訓練，{ql['test_groups']} 條（{ql['n_test']} 筆）為留出測試。測試是「模型從未見過的產品線」，比隨機切分更接近替新機型估價的情境。")
    sp=L['split_ablation']
    d.table(['CV 方式（相同模型與參數）','CV RMSE(log) ± SD'],ablrows(sp,False))
    d.p(f"若改用一般隨機 KFold，CV 誤差 {sp[0]['cv_rmse_log']:.3f} 明顯低於分組 CV 的 {sp[1]['cv_rmse_log']:.3f}：同一產品線的不同配置互相洩漏，使模型看起來比實際更準。這個差距就是分組切分要避免的樂觀偏差。")

    d.page('08  主題一｜相關性與特徵縮放')
    d.pic('laptop_correlation','圖 2　只用訓練資料；與 log(價格) 相關最高的 11 個數值特徵。',5.6)
    d.p('與 log 價格最相關的是：'+'、'.join(f"{k}（r = {v:.2f}）" for k,v in list(L['top_correlations'].items())[:5])+'。處理器等級、記憶體與 SSD 容量最為關鍵；HDD 容量反而呈負相關，因為大容量傳統硬碟多出現在入門機種。解析度寬與高幾乎完全共線（r≈0.99），這也是為什麼 Ridge 需要正則化。相關不代表因果。')
    sc=read('laptop_scaling').head(8)
    d.table(['數值特徵','縮放前平均','縮放前標準差','縮放後平均','縮放後標準差'],[[z.feature,f(float(z.before_mean),2),f(float(z.before_sd),2),f(float(z.after_mean),2),f(float(z.after_sd),2)] for z in sc.itertuples()])
    d.p('各規格單位差異極大（重量約 1–4 kg、儲存可達 2000 GB、解析度上千像素）。StandardScaler 只以訓練資料估計平均與標準差，使每個特徵平均 0、標準差 1；這對 KNN 的距離與 Ridge 的懲罰項都很重要（第 10 節有實測）。')

    d.page('09  主題一｜模型、搜尋範圍與留出測試')
    d.table(['模型','預定搜尋範圍'],[['平均值基準','預測訓練折 log 價格平均（幾何平均價）'],['Ridge 迴歸','α ∈ {0.1, 1, 10, 100}'],['KNN 迴歸','k ∈ {3, 5, 10, 20}；uniform / distance'],['隨機森林','300 棵樹；min_samples_leaf ∈ {1, 3}；max_features ∈ {0.33, 1.0}']])
    d.table(['模型','CV RMSE(log) ± SD','測試 RMSE(log)','測試 MdAPE','±20% 內','測試 R²(log)'],regrows(L))
    d.pic('laptop_model_comparison','圖 3　分組 CV 與留出產品線測試誤差（log 價格 RMSE）。',6.3)
    d.p(f"CV 選出{zh(L['selected_model'])}（{json.dumps(wl['best_params'],ensure_ascii=False)}）；測試 RMSE(log) = {wl['test_rmse_log']:.3f}、MdAPE = {wl['test_mdape']:.1%}、幣值 MAE = EUR {wl['test_mae']:,.0f}。"+selection_note(L))

    d.page('10  主題一｜消融實驗：解析、縮放、切分、品牌')
    d.pic('laptop_ablation','圖 4　每格只改變一個因素；誤差線為 CV 折間標準差。',6.4)
    d.table(['清理政策（Ridge 固定）','CV RMSE(log) ± SD','測試 RMSE(log)'],ablrows(L['cleaning_ablation']))
    d.p(policy_note('laptop',L)+'「原始字串」方案把 8GB、1.37kg 當成類別，無法比較大小，也無法外推到沒看過的數值；這是可解釋性與泛化上的根本限制，不只是分數問題。')
    s=L['scale_ablation'];d.p(f"縮放：固定 KNN k={s[0]['k']}（{s[0]['weights']}），不縮放 CV {s[0]['cv_rmse_log']:.3f} → 標準化 {s[1]['cv_rmse_log']:.3f}；測試 {s[0]['test_rmse_log']:.3f} → {s[1]['test_rmse_log']:.3f}。未縮放時，距離主要由儲存容量（數百到上千 GB）與解析度（約 1,900 像素）這類大數值欄位主導，重量、時脈幾乎不起作用。")
    d.p(brand_note('laptop',L))

    d.page('11  主題一｜誤差診斷與特徵重要性')
    d.pic('laptop_predictions_residuals','圖 5　留出產品線的實際與預測價格、相對誤差。',6.2)
    worst=L['largest_test_errors'][:3]
    d.p('誤差最大的留出機型：'+'；'.join(f"{z['name']}（實際 EUR {z['actual']:,.0f}，預測 {z['predicted']:,.0f}）" for z in worst)+'。大誤差多集中在商務、工作站機型與少數特殊配置，這些價格差異正是規格表沒有記錄的部分。')
    d.pic('laptop_importance','圖 6　事後 permutation importance：打亂某個原始欄位後，測試誤差增加多少。',5.2)
    d.p('重要性以原始輸入欄為單位（例如打亂整個 Cpu 字串）。相關特徵會分攤重要性；此圖只作事後解釋，未用來篩選特徵或重訓。')

    d.page('12  主題一｜市場定位圖與品牌溢價')
    d.pic('laptop_positioning','圖 7　橫軸＝不含品牌的規格預估價（跨折預估），縱軸＝實際售價。色帶內視為接近規格價。',6.5)
    up=L['positioning_top_above'];dn=L['positioning_top_below']
    d.p('規格預估價由「不含品牌」的相同演算法與參數，以產品線 GroupKFold 對全部機型做跨折預測：每款機型的估價都來自沒看過它所屬產品線的模型。溢價％ = 實際價 ÷ 規格預估價 − 1。這是市場描述，不是模型評估；模型評估以第 9 節的留出測試為準。')
    d.p('售價最高於規格的機型（同產品線只列一次）：'+top_unique('laptop',True)+'。排名前段多為商務或行動工作站產品線，可能反映耐用認證、保固、管理功能與企業通路等規格表沒有的價值——這是推論，資料中沒有這些欄位。')
    d.p('售價最低於規格的機型：'+top_unique('laptop',False)+'。這些是「以規格而言划算」的候選，但也可能是促銷價、舊款出清或規格字串截斷（部分產品名在原檔中被截斷），需要人工確認。')
    d.pic('laptop_brand_premium','圖 8　各品牌（n ≥ 10）相對規格預估價的中位溢價與 bootstrap 95% 區間。',5.4)
    hi,lo=premium_text('laptop',L)
    d.p(f"品牌中位溢價最高：{hi}；最低：{lo}。區間跨越 0 的品牌不能斷言有系統性溢價；95% 區間不含 0 的品牌為：{significant(L)}。")
    d.table(['機種類型','筆數','中位溢價','高於規格 25% 以上比例'],typename_premium())

    d.page('13  主題二｜智慧型手機資料與欄位')
    d.p('Real World Smartphone\'s Dataset 收錄印度市場約 2023 年的手機規格與盧比標價。[2] 欄位已是數值或代碼，涵蓋處理器、記憶體、儲存、螢幕尺寸、更新率、解析度、電池、快充、相機與 5G。')
    d.table(['欄位群組','欄位','處理重點'],[['處理器','processor_brand、num_cores、processor_speed','晶片名稱合併；空白保留為未知'],['記憶體／儲存','ram_capacity、internal_memory、extended_memory_available','直接數值'],['螢幕','screen_size、refresh_rate、resolution_height／width','直橫對調修正；計算 PPI'],['電池／快充','battery_capacity、fast_charging_available、fast_charging','無快充的空白 → 0 W'],['相機／通訊','num_rear_cameras、primary_camera_rear／front、5G_or_not','前鏡頭空白 → 未知'],['排除','model、price、avg_rating','型號只作分組；評分不是硬體規格且有 101 個空白']])
    d.p(f"模型輸入 19 個原始欄位，清理後 {P['feature_counts']['numeric']} 個數值與 {P['feature_counts']['categorical']} 個類別特徵（品牌、晶片系列、作業系統）。")

    d.page('14  主題二｜空白的語意與實際清理')
    d.pic('phone_cleaning','圖 9　左：原始空白與規則處理後仍未知的格數；中：清理事件；右：訓練價格分布。',6.5)
    d.table(['規則','筆數','說明'],[['快充瓦數空白且標示「無快充」',qp['fast_charging_zero_w'],'語意為「沒有快充」→ 0 W，不是未知'],['快充瓦數空白但標示「有快充」',qp['fast_charging_unknown'],'瓦數真的未知 → 缺值，由訓練折中位數補'],['解析度寬 > 高',qp['resolution_swapped_rows'],'同一資料大多以「長邊 × 短邊」記錄；改為長邊／短邊'],['晶片名稱合併',qp['chip_line_merges'],'tiger／spreadtrum／sc9863a → unisoc；fusion → Apple A 系列'],['處理器空白',qp['processor_unknown'],'保留為 Unknown 類別'],['其他空白（OS、核心數、時脈、電池、前鏡頭）',qp['event_counts'].get('blank_to_missing',0),'轉為缺值']])
    d.p(f"通用做法會把 fast_charging 的 211 個空白全部當未知並以中位數補值，等於替 {qp['fast_charging_zero_w']} 支沒有快充的手機「補上」數十瓦的快充。語意規則後，待補值格數從 {qp['generic_missing_cells']} 降為 {qp['semantic_missing_cells']}。")
    d.p('解析度方面，39 列的寬大於高（如 2400×1080 記成寬 2400）。因 PPI 只依對角線計算不受影響，但長邊與短邊作為特徵時會錯位，因此統一為長邊／短邊。另有前鏡頭 0 MP 一筆保留原值；摺疊機前鏡頭空白可能代表無前鏡頭，資料無法區分，故保留未知。')

    d.page('15  主題二｜相關性、縮放與模型結果')
    d.pic('phone_correlation','圖 10　只用訓練資料的數值特徵相關矩陣。',5.4)
    d.p('與 log 價格最相關：'+'、'.join(f"{k}（r = {v:.2f}）" for k,v in list(P['top_correlations'].items())[:5])+'。「可擴充記憶卡」呈負相關，因為高階機多半不支援記憶卡。各特徵同樣在訓練折內標準化（表格見 outputs/tables/phone_scaling.csv）。')
    d.table(['模型','CV RMSE(log) ± SD','測試 RMSE(log)','測試 MdAPE','±20% 內','測試 R²(log)'],regrows(P))
    d.pic('phone_model_comparison','圖 11　分組 CV 與留出機型測試誤差。',6.2)
    d.p(f"CV 選出{zh(P['selected_model'])}（{json.dumps(wp['best_params'],ensure_ascii=False)}），測試 MdAPE = {wp['test_mdape']:.1%}、幣值 MAE = INR {wp['test_mae']:,.0f}。"+selection_note(P))

    d.page('16  主題二｜消融實驗')
    d.pic('phone_ablation','圖 12　清理政策、縮放、切分方式與品牌的單一因素對照。',6.4)
    d.table(['清理政策（Ridge 固定）','CV RMSE(log) ± SD','測試 RMSE(log)'],ablrows(P['cleaning_ablation']))
    d.p(policy_note('phone',P))
    s=P['scale_ablation'];sp=P['split_ablation']
    d.p(f"縮放：KNN k={s[0]['k']} 不縮放 CV {s[0]['cv_rmse_log']:.3f} → 標準化 {s[1]['cv_rmse_log']:.3f}。切分：隨機 KFold {sp[0]['cv_rmse_log']:.3f}、依基本機型分組 {sp[1]['cv_rmse_log']:.3f}；同機型不同容量版本的洩漏同樣讓隨機 CV 偏樂觀。")
    d.p(brand_note('phone',P))

    d.page('17  主題二｜誤差診斷：極端奢華機與留出集')
    d.pic('phone_predictions_residuals','圖 13　留出機型的實際與預測價格、相對誤差。',6.2)
    d.p('誤差最大的留出機型：'+'；'.join(f"{z['name']}（實際 INR {z['actual']:,.0f}，預測 {z['predicted']:,.0f}）" for z in P['largest_test_errors'][:3])+'。')
    d.p(f"手機測試 RMSE(log) 高於 CV，主要因為隨機抽到的留出產品線包含 Vertu 奢華機等極端案例：只排除兩個最大誤差後，測試 RMSE(log) 為 {P['test_rmse_log_without_2_largest']:.3f}（僅作敏感度說明，正式結果仍包含全部測試機型）。這類價格由材質、品牌與收藏價值決定，規格無法解釋——也正是下一節要找出的「高於規格」機型。")

    d.page('18  主題二｜市場定位圖與品牌溢價')
    d.pic('phone_positioning','圖 14　不含品牌的規格預估價 vs 實際售價；跨折預估。',6.5)
    up=P['positioning_top_above'];dn=P['positioning_top_below']
    names=[z['name'] for z in up]
    odd='其中 Vivo Y71 與 Apple iPhone 7s 並非奢華版：前者是較舊的入門機卻標示高價，後者疑似尚未上市的傳聞機型預估價，較可能是資料標價問題，而非真實溢價。' if 'Vivo Y71' in names and 'Apple iPhone 7s' in names else ''
    d.p('售價最高於規格：'+top_unique('phone',True)+'。前段是奢華版與聯名版（Vertu、Signature Edition、Porsche Design），溢價來自材質與品牌而非硬體。'+odd)
    d.p('售價最低於規格：'+top_unique('phone',False)+'。多為推出已久、價格已大幅下修的舊旗艦（如 Pixel 2 XL、Poco F1）或低價品牌：規格表上的旗艦晶片仍在，但售價反映的是上市時間。資料沒有發表日期，這是模型無法控制的重要變因。')
    d.pic('phone_brand_premium','圖 15　品牌（n ≥ 15）相對規格預估價的中位溢價與 95% 區間。',5.4)
    hi,lo=premium_text('phone',P)
    d.p(f"中位溢價最高：{hi}；最低：{lo}。95% 區間不含 0 的品牌為：{significant(P)}，其餘不能斷言有系統性溢價。注意 iOS、Apple A 系列、Google Tensor、Exynos 等晶片／作業系統類別本身會透露品牌，規格模型已部分吸收這些品牌的溢價，因此 Apple 等品牌的估計偏保守。")

    d.page('19  主題二｜K-means：只用規格切出的市場區隔')
    d.pic('phone_cluster_selection','圖 16　K-means 肘部圖與 silhouette；只用 9 個核心規格。',6.1)
    d.pic('phone_segments','圖 17　左：PCA 平面上的區隔；右：各區實際價格（價格未參與分群）。',6.3)
    prof=cl['profile']
    d.table(['區隔','機型數','RAM','儲存','更新率','時脈','快充 W','5G 比例','中位價'],[[f"S{int(z['segment'])}",int(z['n']),f"{z['ram_gb']:.0f} GB",f"{z['storage_gb']:.0f} GB",f"{z['refresh_hz']:.0f} Hz",f"{z['processor_speed']:.2f}",f"{z['fast_charging_w']:.0f}",f"{z['share_5g']:.0%}",f"INR {z['price']:,.0f}"] for z in prof])
    d.p(f"特徵：{', '.join(cl['features'])}；log1p → 中位數補值 → 標準化。比較 k=2…7，k=2 的 silhouette 最高（{cl['silhouette_k2']:.3f}），但只把市場分成 4G／5G 兩類；依事先宣告的規則在 k ≥ 3 中取 silhouette 最高，得 k = {cl['selected_k']}（silhouette {cl['silhouette']:.3f}）。區隔依中位價排序為入門、中階、高階。")
    d.p(f"分群完全沒有使用價格，但各區價格明顯分層；區隔可解釋約 {cl['price_eta_squared']:.0%} 的 log 價格變異（η²）。這說明規格本身就形成市場分層，但同一區隔內的價格仍有相當差異，需要迴歸模型與品牌來細分。分群為描述性分析，fit 於全部手機，不作為預測模型的輸入。")

    extra_docs.report_sections(d)
    d.page('29  研究限制與結論')
    d.table(['議題','可支持的結論與界線'],[['時間與幣別','筆電約 2017–18 年歐元、手機約 2023 年印度盧比；兩者不可直接比價，也不代表今日行情。'],['未觀測變因','發表日期、促銷、保固、材質、通路都不在資料中；溢價殘差包含這些因素。'],['品牌代理','手機的 OS 與晶片系列會透露品牌，品牌溢價估計偏保守。'],['資料可信度','手機資料可能包含傳聞或預估價機型（如 iPhone 7s），無法逐筆查證。'],['處理器等級','序位規則為研究者預先設定的粗分類，不是跑分；另保留系列與時脈供模型修正。'],['選模偏差','未做巢狀 CV；留出測試為單次分組切分，產品線組成會影響分數。'],['分群','silhouette 偏低（約 0.3），區隔邊界並不清晰；群集是描述工具，不是自然類別。']])
    d.p('結論：一、規格字串必須先解析成可比較的數值，並統一名稱變體，模型才可能外推到新機型。二、同款多配置的資料必須依產品線切分，否則誤差會被低估。三、規格可解釋大部分價格，殘差則形成有用的市場定位：商務筆電與奢華手機售價遠高於規格，舊旗艦與部分品牌則以規格而言較划算。')
    d.p('後續方向：加入發表日期與跑分資料、做巢狀或重複分組 CV、以分位數迴歸估計合理價格區間。這些尚未執行。')

    d.page('30  重現、檔案與參考資料')
    d.p('建立 Python 3.11+ 虛擬環境後：')
    d.p('python -m pip install -r requirements.txt\npython run_all.py')
    d.p('原始檔已隨附於 data/raw/，並以 downloads.json 記錄來源網址與 SHA-256；重跑不需連網。run_all.py 依序完成分析、文件、推論範例、清理 Excel、可用時轉 PDF、驗證與 ZIP。舊版（Ames／Adult）保存在 GitHub 的 git tag v2-ames-adult。')
    d.table(['位置','內容'],[['data/raw/','兩份原始 CSV 與下載紀錄'],['data/cleaned/','固定規則解析後的特徵（仍保留缺值）'],['outputs/tables/','清理事件、解析稽核、CV、預測、消融、市場定位、品牌溢價、分群'],['outputs/models/','完整 Pipeline：價格模型、規格估價模型、手機區隔模型'],['deliverables/','Word、PPT、PDF、Excel 與逐頁講稿']])
    d.p('環境：'+'；'.join(f'{k} {v}' for k,v in r['environment'].items())+'。')
    for name,url in SOURCES:
        d.p(name);p=d.p(url)
        for run in p.runs:run.font.size=__import__('docx').shared.Pt(8)
    d.p('資料授權以 Kaggle 原頁面標示為準；本專題僅作課堂研究用途並保留原檔與出處。所有圖表由本專題程式繪製。')
    d.save()
    return 30


def main():
    r=json.loads((ROOT/'outputs'/'results.json').read_text(encoding='utf-8'));sections=report(r);n=slides.build(r)
    meta={'report_sections':sections,'slides':n,'figures':len(list((ROOT/'outputs'/'figures').glob('*.png')))}
    (DEL/'document_manifest.json').write_text(json.dumps(meta,indent=2), encoding='utf-8')
    print(f'Generated report ({sections} sections), {n} slides and speaker notes.')

if __name__=='__main__':main()
