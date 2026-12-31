"""Two restyled versions of the deck (A: dark, C: colour blocks). Writes to drafts/, leaves deliverables/ untouched.

Usage: python src/themes.py   (run slides.py first: speaker notes are copied from its deck)
"""
from __future__ import annotations
import json
import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.oxml.ns import qn
import slides as S
from slides import In, RGBColor, MSO_SHAPE, XL_CHART_TYPE, ROOT, TAB, ASSETS

DRAFTS = ROOT / 'drafts'
P = ['4B3F9E', '2FA4A0', 'F4B942', 'E9664A', '3B7DD8']          # C: one colour per topic
CHART_P = ['4B3F9E', '1F8A87', 'C98A10', 'D4502F', '2F6DB5']    # darker shades that read on white
NO_GRID = '{2D5ABB26-0587-4C30-8999-92F81FD0307C}'
rgb = RGBColor.from_string


def on(color):
    return '1F1D36' if color == 'F4B942' else 'FFFFFF'


class Themed(S.Deck):
    def __init__(self, key, notes):
        super().__init__()
        self.key, self.source_notes, self.topic = key, notes, 0
        dark = key == 'A'
        self.bg = '0E1A24' if dark else 'F6F4EF'
        self.ink = 'F5F7F8' if dark else '1F1D36'
        self.mute = '93A7B4' if dark else '6B6880'
        self.panel = '162736' if dark else 'FFFFFF'
        self.head = '1F3648' if dark else 'E8E5F2'

    # colours of the current topic
    @property
    def acc(self):
        return '4FD1C5' if self.key == 'A' else P[max(self.topic, 1) - 1]

    @property
    def main(self):
        return '4FD1C5' if self.key == 'A' else CHART_P[max(self.topic, 1) - 1]

    @property
    def second(self):
        return 'F2A65A' if self.key == 'A' else ('E9664A' if self.topic not in (3, 4) else '4B3F9E')

    def box(self, s, x, y, w, h, color, shape=None):
        if shape is None:
            shape = MSO_SHAPE.RECTANGLE if self.key == 'A' else MSO_SHAPE.ROUNDED_RECTANGLE
        b = s.shapes.add_shape(shape, In(x), In(y), In(w), In(h))
        b.shadow.inherit = False
        b.fill.solid()
        b.fill.fore_color.rgb = rgb(color)
        b.line.fill.background()
        if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
            b.adjustments[0] = min(.5, .14 / min(w, h))
        return b

    def page(self, title='', topic=0, size=32):
        self.topic = topic
        s = self.prs.slides.add_slide(self.prs.slide_layouts[6])
        fill = s.background.fill
        fill.solid()
        fill.fore_color.rgb = rgb(self.bg)
        n = len(self.prs.slides)
        s.notes_slide.notes_text_frame.text = self.source_notes[n - 1]
        if title:
            self.text(s, .6, .42, 10.6, .8, title, size, self.ink, True)
            self.text(s, 12.1, 7.0, .9, .35, str(n), 11, self.mute)
        if topic:
            if self.key == 'A':
                self.text(s, 11.3, .58, 1.6, .4, f'主題 {topic} / 5', 15, self.acc)
            else:
                self.box(s, 11.35, .52, 1.35, .52, self.acc)
                self.text(s, 11.68, .57, .9, .4, f'{topic} / 5', 16, on(self.acc), True)
        return s

    def grid(self, s, x, y, widths, rows, size=14, row_h=.45, first=None):
        t = s.shapes.add_table(len(rows), len(rows[0]), In(x), In(y), In(sum(widths)), In(row_h * len(rows))).table
        t._tbl.tblPr.find(qn('a:tableStyleId')).text = NO_GRID
        for col, w in zip(t.columns, widths):
            col.width = In(w)
        for i, row in enumerate(rows):
            for j, value in enumerate(row):
                c = t.cell(i, j)
                fill, color = (self.head if i == 0 else self.panel), self.ink
                if first and j == 0 and i:
                    fill = first[i - 1]
                    color = on(fill)
                c.fill.solid()
                c.fill.fore_color.rgb = rgb(fill)
                c.vertical_anchor = 3  # middle
                c.margin_left = In(.14)
                c.text = ''
                run = c.text_frame.paragraphs[0].add_run()
                run.text = str(value)
                S.font(run, size, color, i == 0)

    def recolor(self, chart, title=True):
        chart.font.color.rgb = rgb(self.mute)
        if title:
            for p in chart.chart_title.text_frame.paragraphs:
                for run in p.runs:
                    run.font.color.rgb = rgb(self.ink)
        else:
            chart.has_title = False
        for axis in (chart.category_axis, chart.value_axis):
            axis.format.line.color.rgb = rgb('4A6172' if self.key == 'A' else 'C9C6D6')
            if axis.has_title:
                for p in axis.axis_title.text_frame.paragraphs:
                    for run in p.runs:
                        S.font(run, 13, self.mute)
            if axis.has_major_gridlines:
                axis.major_gridlines.format.line.color.rgb = rgb('27404F' if self.key == 'A' else 'E4E2EC')

    def bars(self, s, x, y, w, h, cats, series, title, fmt='0.00', line=False):
        """Native chart on a panel. Returns the chart."""
        if self.key == 'C':
            self.box(s, x, y, w, h, self.panel)
        before = len(s.shapes)
        kind = XL_CHART_TYPE.LINE if line else XL_CHART_TYPE.COLUMN_CLUSTERED
        self.chart(s, kind, x + .15, y + .15, w - .3, h - .3, cats, series, title, fmt, not line)
        c = s.shapes[before].chart
        self.recolor(c)
        for ser, color in zip(c.series, [self.main, self.second]):
            target = ser.format.line if line else ser.format.fill
            if not line:
                target.solid()
            (target.color if line else target.fore_color).rgb = rgb(color)
        if not line:
            c.plots[0].gap_width = 60
            labels = c.plots[0].data_labels
            labels.font.size = S.Pt(11)
            labels.font.color.rgb = rgb(self.ink)
        return c

    def points(self, s, x, y, w, h, actual, predicted):
        if self.key == 'C':
            self.box(s, x, y, w, h, self.panel)
        before = len(s.shapes)
        self.scatter(s, x + .2, y + .15, w - .4, h - .3, actual, predicted, ' ')
        c = s.shapes[before].chart
        self.recolor(c, title=False)
        dots, diagonal = list(c.series)
        dots.marker.size = 6
        dots.marker.format.fill.fore_color.rgb = rgb(self.main)
        diagonal.format.line.color.rgb = rgb(self.second)

    def stats(self, s, items, note=''):
        """Big numbers in the right-hand column."""
        if self.key == 'A':
            y = 1.55
            for number, label in items:
                self.text(s, 9.6, y, 3.4, .9, number, 48, self.acc, True)
                self.text(s, 9.65, y + .92, 3.2, .4, label, 15, self.mute)
                y += 1.55
        else:
            y = 1.5
            colors = [self.acc, 'F4B942' if self.topic != 3 else '4B3F9E', 'FFFFFF']
            for (number, label), color in zip(items, colors):
                ink = '1F1D36' if color == 'FFFFFF' else on(color)
                self.box(s, 9.55, y, 3.15, 1.42, color)
                self.text(s, 9.75, y + .06, 2.9, .8, number, 40, ink, True)
                self.text(s, 9.78, y + .9, 2.8, .4, label, 14, ink)
                y += 1.54
        if note:
            self.text(s, 9.6, 6.12, 3.3, .9, note, 12, self.mute)

    def code(self, s, name, y, w, max_h):
        path = ASSETS / f'code_{name}.png'
        px, py = Image.open(path).size
        w = min(w, max_h * px / py)
        s.shapes.add_picture(str(path), In((13.333 - w) / 2), In(y), width=In(w))

    # page types
    def cover(self):
        s = self.page()
        if self.key == 'A':
            for x, y, z, color in [(8.3, 1.05, 4.9, '14323F'), (9.15, 1.9, 3.2, '18485A'), (10.05, 2.8, 1.4, '4FD1C5')]:
                self.box(s, x, y, z, z, color, MSO_SHAPE.OVAL)
            self.text(s, .9, 2.2, 8, 1.1, '機器學習期末專題', 52, self.ink, True)
            sub, name = self.mute, self.mute
        else:
            fill = s.background.fill
            fill.solid()
            fill.fore_color.rgb = rgb('4B3F9E')
            for x, y, w, h, color in [(8.7, .7, 1.9, 2.9, 'F4B942'), (10.8, .7, 1.9, 1.8, '2FA4A0'),
                                      (10.8, 2.7, 1.9, 4.1, 'F6F4EF'), (8.7, 3.8, 1.9, 3.0, 'E9664A')]:
                self.box(s, x, y, w, h, color)
            self.text(s, .8, 1.7, 7.8, 2.4, '機器學習\n期末專題', 60, 'FFFFFF', True)
            sub, name = 'D9D6F5', 'FFFFFF'
        self.text(s, .95 if self.key == 'A' else .85, 3.6 if self.key == 'A' else 4.7, 7.8, .6,
                  '迴歸、K 鄰近演算法與 K-means 的五個應用', 21, sub)
        self.text(s, .95, 6.2, 6, .5, '組別／姓名：', 16, name)

    def overview(self, title, header, rows, widths, size, row_h):
        s = self.page(title, size=36)
        self.topic = 0
        self.grid(s, (13.333 - sum(widths)) / 2, 1.6, widths, [header] + rows, size, row_h,
                  first=P if self.key == 'C' else None)
        return s

    def intro(self, topic, title, goal, data, clean, code):
        s = self.page(title, topic, 36)
        colors = [P[(topic - 1 + k) % 5] for k in range(3)]
        for i, (head, body) in enumerate([('定義主題', goal), ('資料集', data), ('資料集整理', clean)]):
            x = .6 + i * 4.1
            if self.key == 'C':
                self.box(s, x, 1.5, 3.9, 2.05, colors[i])
                head_color = body_color = on(colors[i])
            else:
                head_color, body_color = self.acc, self.ink
            self.text(s, x + .22, 1.62, 3.5, .4, head, 15, head_color, True)
            self.text(s, x + .14, 2.08, 3.72, 1.4, body, 15, body_color)
        self.code(s, code, 3.75, 11.9, 3.22)

    def relation(self, topic, title, corr, scaling, finding, name):
        s = self.page(title, topic)
        top = list(corr.items())[:5]
        self.bars(s, .6, 1.45, 6.6, 4.65, [name(k) for k, _ in top], [('相關係數', [v for _, v in top])], '與預測目標的相關係數')
        self.text(s, 7.6, 1.55, 5, .4, '特徵縮放（StandardScaler）', 16, self.acc if self.key == 'A' else self.main, True)
        rows = [['特徵', '原平均', '原標準差', '縮放後']] + [[name(c), f'{m:,.1f}', f'{sd:,.1f}', '平均0／標準差1'] for c, m, sd in scaling]
        self.grid(s, 7.6, 2.05, [1.45, 1.0, 1.05, 1.6], rows, 12)
        self.text(s, .7, 6.3, 11.3, .6, finding, 17, self.ink)


def build(key, r, notes):
    ex = json.loads((ROOT / 'outputs' / 'extra_results.json').read_text(encoding='utf-8'))
    L, Ph = r['laptop'], r['phone']
    b, sh, w = ex['bike'], ex['shopper'], ex['wholesale']
    d = Themed(key, notes)
    read = lambda n: pd.read_csv(TAB / (n + '.csv'), encoding='utf-8-sig')
    name = lambda k: S.ZH.get(k, k)
    best = lambda t: next(z for z in t['metrics'] if z['model'] == t.get('selected_model', t.get('selected')))

    def scaled(topic, cols):
        t = read(f'{topic}_scaling').set_index('feature')
        return [[c, t.before_mean[c], t.before_sd[c]] for c in cols]

    def picked(t, cols):
        return [[c, m, sd] for c, m, sd, *_ in t['scaling'] if c in cols]

    d.cover()
    d.overview('報告大綱', ['主題', '方法', '資料'], [
        ['1. 筆電價格預測', '迴歸', 'Kaggle Laptop Price'], ['2. 手機價格預測與分群', '迴歸、K-means', 'Kaggle Smartphones'],
        ['3. 共享單車租借量預測', '迴歸', 'UCI Bike Sharing'], ['4. 網購成交預測', 'KNN', 'UCI Online Shoppers'],
        ['5. 批發客戶分群', 'K-means', 'UCI Wholesale Customers']], [4.5, 2.8, 4.2], 19, .78)

    # 1 laptop
    q, win = L['audit'], best(L)
    d.intro(1, '筆電價格預測', '由硬體規格預測筆電售價（歐元）。',
            f"{q['raw_rows']:,} 筆、{q['raw_columns']} 欄：品牌、CPU、記憶體、儲存、螢幕、重量等。",
            f"移除重複 {q['duplicate_rows_removed']} 筆。\n文字規格（8GB、1.37kg）轉成數值。\n同一產品線不同時出現在訓練與測試。", 'laptop')
    d.relation(1, '筆電：相關性與特徵縮放', L['top_correlations'], scaled('laptop', ['ram_gb', 'ssd_gb', 'weight_kg', 'cpu_ghz']),
               '處理器等級、記憶體和 SSD 容量與價格關係最大。', name)
    s = d.page(f"一半的筆電，預測誤差在 {win['test_mdape']:.1%} 以內", 1)
    pr = read('laptop_predictions')
    d.points(s, .6, 1.45, 8.7, 5.55, pr.actual, pr[L['selected_model']])
    d.stats(s, [(f"{win['test_mdape']:.1%}", '誤差中位數'), (f"{win['test_within_20pct']:.0%}", '誤差在 20% 以內'),
                (f"{win['test_r2_log']:.2f}", 'R²（log）')], '比較 Ridge、KNN、隨機森林後，以交叉驗證選出。單位 EUR。')

    # 2 phone
    q, win, cl = Ph['audit'], best(Ph), Ph['clustering']
    d.intro(2, '手機價格預測與分群', '由規格預測手機售價（印度盧比），並依規格分群。',
            f"{q['raw_rows']} 筆、{q['raw_columns']} 欄：處理器、記憶體、螢幕、電池、快充、相機、5G 等。",
            f"沒有快充的空白瓦數補 0（{q['fast_charging_zero_w']} 筆）。\n解析度寬高顛倒修正（{q['resolution_swapped_rows']} 筆）。\n其他缺值用訓練資料中位數補。", 'phone')
    d.relation(2, '手機：相關性與特徵縮放', Ph['top_correlations'], scaled('phone', ['processor_speed', 'ram_gb', 'storage_gb', 'battery_mah']),
               '處理器時脈、解析度和記憶體與價格關係最大。', name)
    s = d.page(f"一半的手機，預測誤差在 {win['test_mdape']:.1%} 以內", 2)
    pr = read('phone_predictions')
    d.points(s, .6, 1.45, 8.7, 5.55, pr.actual, pr[Ph['selected_model']])
    worst = Ph['largest_test_errors'][0]
    d.stats(s, [(f"{win['test_mdape']:.1%}", '誤差中位數'), (f"{win['test_within_20pct']:.0%}", '誤差在 20% 以內'),
                (f"{win['test_r2_log']:.2f}", 'R²（log）')],
            f"最遠的一點是 {worst['name']}：\n實際 {worst['actual']:,.0f}，預測 {worst['predicted']:,.0f}。\n奢華品牌無法用規格解釋。")
    s = d.page(f"只看規格分成 {cl['selected_k']} 群，價格自然分出高低", 2)
    prof = cl['profile']
    d.bars(s, .6, 1.45, 7.2, 3.6, [f"第 {int(z['segment']) + 1} 群" for z in prof], [('價格中位數', [z['price'] for z in prof])],
           '各群價格中位數（INR）', '#,##0')
    d.grid(s, 8.1, 1.55, [1.0, 1.2, 1.2, 1.2], [['群', '手機數', '記憶體', '5G 比例']] + [
        [int(z['segment']) + 1, int(z['n']), f"{z['ram_gb']:.0f} GB", f"{z['share_5g']:.0%}"] for z in prof], 14, .55)
    d.text(s, 8.1, 4.1, 4.6, .8, f"k = {cl['selected_k']}，silhouette = {cl['silhouette']:.2f}。\n分群沒有使用價格。", 16, d.ink)
    d.code(s, 'kmeans', 5.3, 11.9, 1.6)

    # 3 bike
    a, win = b['audit'], best(b)
    d.intro(3, '共享單車租借量預測', '用時間和天氣預測每小時租借量。', f"{a['rows']:,} 筆、{a['columns']} 欄，華盛頓特區 2011–2012 年。",
            f"casual + registered 就等於答案，移除。\n濕度為 0 的 {a['zero_humidity']} 筆視為缺值。\n以「整天」切分訓練與測試。", 'bike')
    d.relation(3, '單車：相關性與特徵縮放', b['correlations'], picked(b, ['temp', 'hum', 'windspeed', 'hr']),
               '氣溫和時段的關係最大，濕度越高租借越少。', name)
    s = d.page('預測值跟得上早晚兩個租借高峰', 3)
    raw = pd.read_csv(ROOT / 'data' / 'raw' / 'bike_hour.csv').set_index('instant')
    pr = read('bike_predictions')
    pr['hr'] = raw.hr.loc[pr.instant].values
    g = pr.groupby('hr')[['actual', 'predicted']].mean()
    d.bars(s, .6, 1.45, 8.7, 5.55, [str(i) for i in g.index], [('實際', g.actual.round(1)), ('預測', g.predicted.round(1))],
           '測試日期：各小時平均租借量', line=True)
    d.stats(s, [(f"{win['test_r2']:.2f}", 'R²（隨機森林）'), (f"{win['test_rmse']:.1f}", 'RMSE'), (f"{win['test_mae']:.1f}", 'MAE')],
            f"若用前面日期預測最後 20%，RMSE 會升到 {b['time_split_rmse']:.0f}。")

    # 4 shoppers
    a = sh['audit']
    m = {z['model']: z for z in sh['metrics']}
    knn, lr, nopv = m['KNN 分類'], m['Logistic 迴歸'], sh['ablation'][2]
    d.intro(4, '網購成交預測', '由瀏覽行為判斷訪客會不會下單。',
            f"{a['rows']:,} 筆、{a['columns']} 欄：頁面瀏覽數、停留時間、跳出率、月份等。",
            f"移除重複 {a['duplicates']} 筆。\n類別欄位做 one-hot。\n成交只占 {a['buy_rate']:.1%}，用分層抽樣。", 'shopper')
    d.relation(4, '網購：相關性與特徵縮放', sh['correlations'], picked(sh, ['ProductRelated', 'ProductRelated_Duration', 'PageValues']),
               f"不縮放時 KNN 的 F1 只有 {sh['ablation'][1]['f1']:.2f}，縮放後 {sh['ablation'][0]['f1']:.2f}。", name)
    s = d.page('KNN 猜「會買」多半準，但漏掉很多買家', 4)
    keys = ['precision', 'recall', 'f1']
    d.bars(s, .6, 1.45, 7.6, 4.75, ['Precision', 'Recall', 'F1'],
           [('KNN', [knn[k] for k in keys]), ('Logistic 迴歸', [lr[k] for k in keys])], '測試資料表現')
    pr = read('shopper_predictions')
    cm = pd.crosstab(pr.actual, pr.predicted)
    d.text(s, 8.5, 1.55, 4.4, .4, 'KNN 混淆矩陣', 16, d.main, True)
    d.grid(s, 8.5, 2.05, [1.6, 1.3, 1.3], [['', '預測沒買', '預測有買'], ['實際沒買', cm.loc[0, 0], cm.loc[0, 1]],
                                          ['實際有買', cm.loc[1, 0], cm.loc[1, 1]]], 15, .65)
    d.text(s, .7, 6.4, 11.5, .6, f"拿掉 PageValues 後 F1 降到 {nopv['f1']:.2f}，模型很依賴這個欄位。", 17, d.ink)

    # 5 wholesale
    a, prof = w['audit'], w['profile']
    d.intro(5, '批發客戶分群', '依採購金額把客戶分類。',
            f"{a['rows']} 位客戶、{a['columns']} 欄：生鮮、乳品、雜貨、冷凍、清潔用品、熟食的年採購額。",
            '沒有缺值。\n金額差距很大，先取 log 再標準化。\n通路與地區不放入分群。', 'wholesale')
    cats = ['Fresh', 'Milk', 'Grocery', 'Frozen', 'Detergents_Paper', 'Delicassen']
    corr = read('wholesale_segments')[cats].corr()
    pairs = sorted(((f'{name(x)}–{name(y)}', float(corr.loc[x, y])) for i, x in enumerate(corr) for y in list(corr)[i + 1:]),
                   key=lambda z: -abs(z[1]))
    d.relation(5, '批發：相關性與特徵縮放', dict(pairs[:4]), picked(w, ['Fresh', 'Milk', 'Grocery', 'Detergents_Paper']),
               '雜貨、清潔用品、乳品常常一起採購。（分群沒有預測目標，改看特徵之間的相關）', name)
    s = d.page('兩群客戶：一群偏生鮮，一群偏雜貨', 5)
    d.bars(s, .6, 1.45, 8.7, 5.55, [name(c) for c in cats], [(f"第 {z['segment'] + 1} 群", [z[c] for c in cats]) for z in prof],
           '各群年採購額中位數', '#,##0')
    d.grid(s, 9.55, 1.55, [.6, 1.05, 1.5], [['群', '客戶數', '餐旅占比']] + [
        [z['segment'] + 1, z['n'], f"{z['horeca_share']:.0%}"] for z in prof], 15, .6)
    d.text(s, 9.6, 3.7, 3.1, 1.2, f"silhouette = {w['silhouette']:.2f}，\n兩群的界線不是很清楚。", 15, d.mute)

    s = d.overview('總結', ['主題', '方法', '結果'], [
        ['筆電價格', '隨機森林迴歸', f"誤差中位數 {best(L)['test_mdape']:.1%}"],
        ['手機價格', '迴歸、K-means', f"誤差中位數 {best(Ph)['test_mdape']:.1%}，分 {cl['selected_k']} 群"],
        ['單車租借量', '隨機森林迴歸', f"R² {best(b)['test_r2']:.2f}"],
        ['網購成交', 'KNN', f"F1 {knn['f1']:.2f}，漏掉的買家偏多"], ['批發客戶', 'K-means', f"分 {w['k']} 群"]], [3, 3, 5.5], 17, .6)
    d.text(s, .9, 5.6, 11.5, 1.2, '做完的心得：先把資料整理好、特徵縮放到同一尺度，模型的結果才可靠。\n限制：資料年份較舊；分群沒有標準答案。', 17, d.ink)

    DRAFTS.mkdir(exist_ok=True)
    path = DRAFTS / {'A': '簡報A_深色科技.pptx', 'C': '簡報C_繽紛色塊.pptx'}[key]
    d.prs.save(path)
    return path


if __name__ == '__main__':
    results = json.loads((ROOT / 'outputs' / 'results.json').read_text(encoding='utf-8'))
    notes = [s.notes_slide.notes_text_frame.text for s in Presentation(S.DEL / '期末專題簡報.pptx').slides]
    for key in 'AC':
        print(build(key, results, notes), flush=True)
