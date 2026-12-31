"""Report sections and slides for topics 3-5, written from outputs/extra_results.json."""
from __future__ import annotations
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
def load():return json.loads((ROOT/'outputs'/'extra_results.json').read_text(encoding='utf-8'))
def pick(rows,name):return next(z for z in rows if z.get('model',z.get('setting'))==name)
def scale_rows(rows):return [[c,f'{a:,.2f}',f'{b:,.2f}',f'{m:.2f}',f'{s:.2f}'] for c,a,b,m,s in rows]
SCALE_HEAD=['特徵','縮放前平均','縮放前標準差','縮放後平均','縮放後標準差']
def bike_rows(r):return [[z['model'],f"{z['cv_rmse']:.1f}",f"{z['test_rmse']:.1f}",f"{z['test_mae']:.1f}",f"{z['test_r2']:.3f}"] for z in r['metrics']]
BIKE_HEAD=['模型','CV RMSE','測試 RMSE','測試 MAE','測試 R²']
def shop_rows(r):return [[z['model'],f"{z['cv_ap']:.3f}",f"{z['precision']:.2f}",f"{z['recall']:.2f}",f"{z['f1']:.2f}",f"{z['auc']:.3f}"] for z in r['metrics']]
SHOP_HEAD=['模型','CV AP','Precision','Recall','F1','ROC AUC']
def seg_rows(r):return [[f"S{z['segment']}",z['n'],*[f"{z[c]:,.0f}" for c in ['Fresh','Milk','Grocery','Frozen','Detergents_Paper']],f"{z['horeca_share']:.0%}"] for z in r['profile']]
SEG_HEAD=['群','戶數','生鮮','乳品','雜貨','冷凍','清潔用品','餐旅通路占比']


def text():
    """Shared statements so the report, slides and notes say the same thing."""
    r=load();b,s,w=r['bike'],r['shopper'],r['wholesale']
    rf=pick(b['metrics'],b['selected']);knn=pick(s['metrics'],'KNN 分類');lr=pick(s['metrics'],'Logistic 迴歸')
    full,raw,nopv=s['ablation'];m0,m1,m2=w['methods']
    return r,{
     'bike_topic':'能否用時間與天氣預測每小時的共享單車租借量？用途是車輛調度與人力安排。',
     'bike_data':f"UCI Bike Sharing（美國華盛頓特區，2011–2012 年，每小時一筆）：{b['audit']['rows']:,} 筆、{b['audit']['columns']} 欄、{b['audit']['days']} 天。",
     'bike_clean':f"casual＋registered 在全部 {b['audit']['leak_rows']:,} 列都恰好等於目標 cnt，屬資料洩漏，移除；濕度為 0 的 {b['audit']['zero_humidity']} 列視為感測錯誤改為缺值；兩年間缺少 {b['audit']['missing_hours']} 個小時（保留現狀，不補造）；atemp 與 temp 相關 {b['temp_atemp']:.3f}，只保留 temp。",
     'bike_result':f"CV 選出{b['selected']}：留出日期的 RMSE {rf['test_rmse']:.1f} 輛、MAE {rf['test_mae']:.1f} 輛、R² {rf['test_r2']:.3f}。",
     'bike_limit':f"切分以「整天」為單位，評估的是同一期間內沒看過的日子。若改成用前 80% 日期預測最後 20%，RMSE 升為 {b['time_split_rmse']:.1f}，代表預測未來比表中數字困難。",
     'shop_topic':'能否從一次瀏覽行為判斷訪客會不會下單？用途是決定要對誰推送優惠。',
     'shop_data':f"UCI Online Shoppers Purchasing Intention：{s['audit']['rows']:,} 次瀏覽、{s['audit']['columns']} 欄，目標 Revenue（是否成交）。",
     'shop_clean':f"移除完全重複 {s['audit']['duplicates']} 列，剩 {s['audit']['clean_rows']:,} 列；成交僅 {s['audit']['buy_rate']:.1%}，類別不平衡，所以分層切分，並以 average precision 選參數，不只看準確率。",
     'shop_result':f"KNN（k={s['knn_params']['model__n_neighbors']}）測試 precision {knn['precision']:.2f}、recall {knn['recall']:.2f}、F1 {knn['f1']:.2f}、AUC {knn['auc']:.3f}。猜「都不買」也有 {pick(s['metrics'],'多數類基準')['accuracy']:.1%} 準確率。作為對照的 Logistic 迴歸 F1 {lr['f1']:.2f}，表現比 KNN 好。",
     'shop_limit':f"預測成交時 KNN 多半正確，但漏掉約 {1-knn['recall']:.0%} 的買家。移除 PageValues 後 F1 由 {full['f1']:.2f} 掉到 {nopv['f1']:.2f}；此欄位由成交相關的頁面價值算出，實際上線時未必能即時取得，因此結果偏樂觀。",
     'shop_scale':f"不縮放時 F1 {raw['f1']:.2f}，標準化後 {full['f1']:.2f}。",
     'seg_topic':'批發客戶可以依採購結構分成哪些類型？用途是分群訂定配送與行銷方式。',
     'seg_data':f"UCI Wholesale Customers（葡萄牙批發商）：{w['audit']['rows']} 個客戶、{w['audit']['columns']} 欄，六類商品的年度採購金額。",
     'seg_clean':f"缺值 {w['audit']['missing']}、重複 {w['audit']['duplicates']}；主要問題是金額極度右偏（最大偏態 {w['audit']['max_skew']:.1f}），先取 log 再標準化。Channel 與 Region 不參與分群，Channel 只在事後用來檢查。",
     'seg_result':f"silhouette 選出 k={w['k']}（{w['silhouette']:.2f}）。一群以生鮮、冷凍為主，多為餐旅通路；另一群以雜貨、乳品、清潔用品為主，多為零售通路。",
     'seg_limit':f"與真實通路的一致度（ARI）：原始金額 {m0['ari_channel']:.2f}、只標準化 {m1['ari_channel']:.2f}、log 後標準化 {m2['ari_channel']:.2f}。silhouette 偏低，兩群邊界並不清楚。"}


def report_sections(d):
    r,t=text();b,s,w=r['bike'],r['shopper'],r['wholesale']
    d.page('20  主題三｜共享單車租借量：定義、資料與整理')
    d.h('定義主題');d.p(t['bike_topic']+'目標 cnt（每小時租借輛數），方法為迴歸。')
    d.h('資料集');d.p(t['bike_data']);d.table(['欄位','說明'],[['yr、mnth、hr、weekday','時間'],['holiday、workingday、season','日期性質'],['weathersit、temp、hum、windspeed','天氣（原檔已正規化）'],['cnt','目標：租借輛數']])
    d.h('資料整理');d.p(t['bike_clean'])
    d.page('21  主題三｜相關性與特徵縮放')
    d.pic('bike_correlation','主題三相關矩陣（只用訓練資料）。',5.6)
    d.table(SCALE_HEAD,scale_rows(b['scaling']));d.p('中位數補值與標準化只在訓練折內估計；類別欄位做 one-hot。hr 與租借量並非直線關係，所以另以類別方式輸入。')
    d.page('22  主題三｜預測結果與視覺化')
    d.table(BIKE_HEAD,bike_rows(b));d.p(t['bike_result']);d.pic('bike_prediction','實際與預測值，以及各模型 RMSE。')
    d.pic('bike_demand','左：工作日與假日的逐時需求；右：留出日期的實際與預測。');d.p('工作日在上下班時段有兩個高峰，假日則集中在中午到下午。'+t['bike_limit'])
    d.page('23  主題四｜網購成交預測：定義、資料與整理')
    d.h('定義主題');d.p(t['shop_topic']+'目標 Revenue，方法為 K 近鄰分類。')
    d.h('資料集');d.p(t['shop_data']);d.table(['欄位','說明'],[['Administrative／Informational／ProductRelated 及 Duration','各類頁面的瀏覽數與停留時間'],['BounceRates、ExitRates、PageValues、SpecialDay','網站分析指標'],['Month、OperatingSystems、Browser、Region、TrafficType、VisitorType、Weekend','情境（類別）'],['Revenue','目標：是否成交']])
    d.h('資料整理');d.p(t['shop_clean'])
    d.page('24  主題四｜相關性與特徵縮放')
    d.pic('shopper_correlation','主題四相關矩陣（只用訓練資料）。',5.8)
    d.table(SCALE_HEAD,scale_rows(s['scaling']));d.p('停留時間以秒計，可達數萬；跳出率介於 0 到 0.2。KNN 依距離判斷，必須縮放。'+t['shop_scale'])
    d.page('25  主題四｜預測結果與視覺化')
    d.table(SHOP_HEAD,shop_rows(s));d.p(t['shop_result']);d.pic('shopper_results','左：KNN 混淆矩陣；右：各月份成交率。');d.pic('shopper_ablation','縮放與 PageValues 的單一因素對照。',5.4);d.p(t['shop_limit'])
    d.page('26  主題五｜批發客戶分群：定義、資料與整理')
    d.h('定義主題');d.p(t['seg_topic']+'沒有預設標籤，方法為 K-means。')
    d.h('資料集');d.p(t['seg_data']);d.table(['欄位','說明'],[['Fresh、Milk、Grocery、Frozen','生鮮、乳品、雜貨、冷凍的年採購額'],['Detergents_Paper、Delicassen','清潔紙類、熟食的年採購額'],['Channel、Region','通路（1 餐旅、2 零售）與地區，不參與分群']])
    d.h('資料整理');d.p(t['seg_clean'])
    d.page('27  主題五｜相關性與特徵縮放')
    d.pic('wholesale_correlation','六類採購金額的相關矩陣。',5.4)
    d.table(SCALE_HEAD,scale_rows(w['scaling']));d.p('上表為原始金額直接標準化的數字；實際分群流程是 log(1+x) 後再標準化。'+t['seg_limit'])
    d.page('28  主題五｜分群結果與視覺化')
    d.pic('wholesale_selection','k 值選擇：silhouette 與 inertia。');d.pic('wholesale_segments','左：PCA 投影；右：各群採購中位數。')
    d.table(SEG_HEAD,seg_rows(w));d.p(t['seg_result'])


