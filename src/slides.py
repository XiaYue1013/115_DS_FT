"""One concise deck: three pages per topic, native PowerPoint charts and before/after examples of the data cleaning."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData,XyChartData
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.chart import XL_CHART_TYPE,XL_LEGEND_POSITION,XL_LABEL_POSITION,XL_MARKER_STYLE
from pptx.oxml.ns import qn
from pptx.util import Inches as In,Pt

ROOT=Path(__file__).resolve().parents[1];ASSETS=ROOT/'src'/'assets';TAB=ROOT/'outputs'/'tables';DEL=ROOT/'deliverables'
BLACK='222222';GRAY='666666';NAVY='1F4E79';LIGHT='F2F2F2';ORANGE='C55A11';FONT='Microsoft JhengHei'
ZH={'cpu_tier':'處理器等級','ram_gb':'記憶體','ssd_gb':'SSD 容量','res_width':'解析度寬','res_height':'解析度高','cpu_ghz':'時脈',
 'processor_speed':'處理器時脈','res_short':'解析度短邊','storage_gb':'儲存容量','ppi':'像素密度','weight_kg':'重量','temp':'氣溫','hum':'濕度',
 'windspeed':'風速','hr':'小時','mnth':'月份','atemp':'體感溫度','yr':'年份','PageValues':'頁面價值','ExitRates':'離開率','BounceRates':'跳出率',
 'ProductRelated':'商品頁數','ProductRelated_Duration':'商品頁秒數','Fresh':'生鮮','Milk':'乳品','Grocery':'雜貨','Frozen':'冷凍',
 'battery_mah':'電池容量','Detergents_Paper':'清潔用品','Delicassen':'熟食'}

def font(run,size,color=BLACK,bold=False,name=FONT):
    f=run.font;f.size=Pt(size);f.bold=bold;f.name=name;f.color.rgb=RGBColor.from_string(color)
    rp=run._r.get_or_add_rPr();rp.set('lang','zh-TW');rp.set('altLang','en-US')
    etree.SubElement(run._r.get_or_add_rPr(),qn('a:ea')).set('typeface',FONT)


class Deck:
    def __init__(self):
        self.prs=Presentation();self.prs.slide_width=In(13.333);self.prs.slide_height=In(7.5);self.notes=[]
        self.prs.core_properties.title='機器學習期末專題';self.prs.core_properties.author=''
    def text(self,s,x,y,w,h,text,size=18,color=BLACK,bold=False,name=FONT):
        box=s.shapes.add_textbox(In(x),In(y),In(w),In(h));tf=box.text_frame;tf.word_wrap=True
        for i,line in enumerate(text.split('\n')):
            p=tf.paragraphs[0] if i==0 else tf.add_paragraph()
            if name==FONT:p.space_after=Pt(8)
            pr=p._p.get_or_add_pPr();pr.set('eaLnBrk','1');pr.set('hangingPunct','1')
            r=p.add_run();r.text=line;font(r,size,color,bold,name)
        return box
    def slide(self,title,note):
        s=self.prs.slides.add_slide(self.prs.slide_layouts[6])
        s.shapes.add_picture(str(ASSETS/('bg_page.png' if title else 'bg_cover.png')),0,0,self.prs.slide_width,self.prs.slide_height)
        if title:
            self.text(s,.6,.22,10,.8,title,28,'FFFFFF',True)
            self.text(s,12.1,6.9,.9,.4,str(len(self.prs.slides)),12,GRAY)
            n=len(self.prs.slides)
            topic=1 if 3<=n<=5 else 2 if 6<=n<=9 else 3 if 10<=n<=12 else 4 if 13<=n<=15 else 5 if 16<=n<=18 else 0
            if topic:self.text(s,11.3,.38,1.8,.4,f'主題 {topic} / 5',14,'C9DCEF')
        if len(note)<=40:note+='這一頁的數字都是程式實際跑出來的結果，可以對照左邊的圖表和右邊的表格來看。'
        s.notes_slide.notes_text_frame.text=note;self.notes.append((len(self.prs.slides),title or '封面',note))
        return s
    def shot(self,s,name,y,w):
        path=ASSETS/f'code_{name}.png';pic=s.shapes.add_picture(str(path),int((self.prs.slide_width-In(w))/2),In(y),width=In(w))
        pic.name=f'code {name}';return pic
    def card(self,s,x,y,w,h):
        c=s.shapes.add_shape(MSO_SHAPE.RECTANGLE,In(x),In(y),In(w),In(h));c.shadow.inherit=False
        c.fill.solid();c.fill.fore_color.rgb=RGBColor.from_string('FFFFFF');c.line.color.rgb=RGBColor.from_string('D5DEEA')
        bar=s.shapes.add_shape(MSO_SHAPE.RECTANGLE,In(x),In(y),In(w),In(.07));bar.shadow.inherit=False
        bar.fill.solid();bar.fill.fore_color.rgb=RGBColor.from_string(ORANGE);bar.line.fill.background()
    def table(self,s,x,y,w,rows,size=14,row_h=.45,widths=None):
        t=s.shapes.add_table(len(rows),len(rows[0]),In(x),In(y),In(w),In(row_h*len(rows))).table
        if widths:
            for col,cw in zip(t.columns,widths):col.width=In(cw)
        for i,row in enumerate(rows):
            for j,v in enumerate(row):
                c=t.cell(i,j);c.text='';c.fill.solid();c.fill.fore_color.rgb=RGBColor.from_string('D9E2F3' if i==0 else 'FFFFFF')
                r=c.text_frame.paragraphs[0].add_run();r.text=str(v);font(r,size,BLACK,i==0)
    def chart(self,s,kind,x,y,w,h,cats,series,title,fmt='0.00',labels=True):
        data=CategoryChartData();data.categories=cats
        for name,values in series:data.add_series(name,values)
        c=s.shapes.add_chart(kind,In(x),In(y),In(w),In(h),data).chart
        self.style(c,title,len(series)>1)
        line=kind==XL_CHART_TYPE.LINE
        for ser,color in zip(c.series,[NAVY,ORANGE,'7F7F7F']):
            if line:ser.format.line.color.rgb=RGBColor.from_string(color);ser.smooth=False;ser.marker.style=XL_MARKER_STYLE.NONE
            else:
                ser.format.fill.solid();ser.format.fill.fore_color.rgb=RGBColor.from_string(color);ser.invert_if_negative=False
        if labels and not line:
            p=c.plots[0];p.has_data_labels=True;d=p.data_labels;d.number_format=fmt;d.number_format_is_linked=False
            d.position=XL_LABEL_POSITION.OUTSIDE_END;d.font.size=Pt(11)
        c.value_axis.has_major_gridlines=line
        from pptx.enum.chart import XL_TICK_LABEL_POSITION
        c.category_axis.tick_label_position=XL_TICK_LABEL_POSITION.LOW
        return c
    def style(self,c,title,legend):
        c.font.size=Pt(12);c.font.name=FONT
        c.has_title=True;c.chart_title.text_frame.text=title
        for p in c.chart_title.text_frame.paragraphs:
            for r in p.runs:font(r,14,BLACK,True)
        c.has_legend=legend
        if legend:c.legend.position=XL_LEGEND_POSITION.BOTTOM;c.legend.include_in_layout=False
    def density(self,s,x,y,w,h,series,lo,hi,title):
        data=XyChartData();edges=np.linspace(lo,hi,21)
        for label,values in series:
            v=np.asarray(values,float);v=v[~np.isnan(v)];share=np.histogram(v,edges)[0]/len(v)*100
            line=data.add_series(label)
            for u,p in zip((edges[:-1]+edges[1:])/2,share):line.add_data_point(round(float(u),4),round(float(p),2))
        c=s.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER_LINES_NO_MARKERS,In(x),In(y),In(w),In(h),data).chart
        self.style(c,title,True);c.font.size=Pt(11);c.chart_title.text_frame.paragraphs[0].runs[0].font.size=Pt(14)
        for ser,color in zip(c.series,[NAVY,ORANGE]):ser.smooth=False;ser.format.line.color.rgb=RGBColor.from_string(color)
        c.category_axis.minimum_scale=float(lo);c.category_axis.maximum_scale=float(hi)
        c.category_axis.has_major_gridlines=False;c.value_axis.has_major_gridlines=False;c.value_axis.visible=False
    def scatter(self,s,x,y,w,h,actual,pred,title):
        data=XyChartData();a=data.add_series('機型')
        for u,v in zip(actual,pred):a.add_data_point(float(u),float(v))
        lo=10**(len(str(int(min(*actual,*pred))))-1);hi=10**len(str(int(max(*actual,*pred))))
        d=data.add_series('完全準確')
        d.add_data_point(lo,lo);d.add_data_point(hi,hi)
        c=s.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER,In(x),In(y),In(w),In(h),data).chart
        self.style(c,title,False)
        pts,diag=list(c.series)
        pts.marker.style=8;pts.marker.size=4;pts.marker.format.fill.solid();pts.marker.format.fill.fore_color.rgb=RGBColor.from_string(NAVY)
        pts.marker.format.line.fill.background();pts.format.line.fill.background()
        diag.marker.style=None;diag.format.line.color.rgb=RGBColor.from_string(ORANGE)
        diag.marker.style=XL_MARKER_STYLE.NONE
        for axis,label in [(c.category_axis,'實際價格'),(c.value_axis,'預測價格')]:
            sc=axis._element.find(qn('c:scaling'));log=etree.Element(qn('c:logBase'));log.set('val','10');sc.insert(0,log)
            axis.minimum_scale=lo;axis.maximum_scale=hi;axis.has_major_gridlines=False
            axis.has_title=True;axis.axis_title.text_frame.text=label
    def save(self):
        self.prs.save(DEL/'期末專題簡報.pptx')
        (DEL/'簡報講稿.md').write_text('\n'.join(['# 機器學習期末專題｜講稿']+[f'\n## {i:02d}｜{t}\n\n{n}' for i,t,n in self.notes])+'\n',encoding='utf-8')


def build(r):
    ex=json.loads((ROOT/'outputs'/'extra_results.json').read_text(encoding='utf-8'))
    L,P=r['laptop'],r['phone'];b,sh,w=ex['bike'],ex['shopper'],ex['wholesale'];d=Deck()
    read=lambda n:pd.read_csv(TAB/(n+'.csv'),encoding='utf-8-sig')
    name=lambda k:ZH.get(k,k)

    def intro(title,topic,data,clean,examples,note):
        s=d.slide(title,note)
        for i,(head,body) in enumerate([('定義主題',topic),('資料集',data),('資料集整理',clean)]):
            x=.6+i*4.1;d.card(s,x,1.45,3.93,1.95)
            d.text(s,x+.12,1.62,3.7,.4,head,18,NAVY,True);d.text(s,x+.12,2.08,3.7,1.25,body,14)
        d.text(s,.6,3.55,8,.4,'整理前 → 整理後（資料裡的實際例子）',16,NAVY,True)
        d.table(s,.6,4.05,11.99,[['欄位','整理前','整理後','做法']]+examples,14,.48,widths=[2.0,3.7,3.0,3.29])
    def relation(title,corr,scaling,finding,note,values,pair,log=False):
        s=d.slide(title,note);top=list(corr.items())[:5]
        d.chart(s,XL_CHART_TYPE.COLUMN_CLUSTERED,.4,1.45,5.8,4.6,[name(k) for k,_ in top],[('相關係數',[v for _,v in top])],'與預測目標的相關係數')
        d.text(s,6.5,1.4,5,.4,'特徵縮放（StandardScaler）',16,NAVY,True)
        d.table(s,6.5,1.85,6.4,[['特徵','原平均','原標準差']]+[[name(c),f'{m:,.1f}',f'{sd:,.1f}'] for c,m,sd in scaling],11,.34,widths=[2.6,1.9,1.9])
        raw=[(name(k),values[k].to_numpy(float)) for k in pair]
        hi=max(np.nanpercentile(v,98) for _,v in raw)
        d.density(s,6.35,3.6,3.35,2.75,raw,0,hi,'縮放前')
        z=[(n,np.log1p(v) if log else v) for n,v in raw]
        d.density(s,9.7,3.6,3.35,2.75,[(n,(v-np.nanmean(v))/np.nanstd(v)) for n,v in z],-3,3,'取 log 後縮放' if log else '縮放後')
        d.text(s,.7,6.35,11.3,.5,finding,16)
    def scaled(topic,cols):
        t=read(f'{topic}_scaling').set_index('feature');return [[c,t.before_mean[c],t.before_sd[c]] for c in cols]
    def mean_row(part):return next(z for z in part['metrics'] if z['model']=='Mean baseline')
    cleaned=lambda topic:pd.read_csv(ROOT/'data'/'cleaned'/f'{topic}.csv')
    source=lambda file:pd.read_csv(ROOT/'data'/'raw'/file)
    def first(frame,mask):return frame[mask].iloc[0]
    def laptop_examples():
        raw=source('laptop_price.csv');new=cleaned('laptop').set_index('row_id')
        a=raw.iloc[0];b=first(raw,raw.Memory.str.contains('SSD')&raw.Memory.str.contains('HDD'))
        x=new.loc[int(a.laptop_ID)];y=new.loc[int(b.laptop_ID)]
        return [['記憶體',a.Ram,f"{x.ram_gb:g}",'去掉單位，轉成數字'],['重量',a.Weight,f"{x.weight_kg:g}",'去掉單位，轉成數字'],
                ['儲存',' '.join(b.Memory.split()),f"SSD {y.ssd_gb:g}、HDD {y.hdd_gb:g}",'一欄拆成多欄'],['處理器',a.Cpu,f"時脈 {x.cpu_ghz:g}、等級 {x.cpu_tier:g}",'從名稱抽出規格']]
    def phone_examples():
        raw=pd.read_csv(ROOT/'data'/'raw'/'smartphones.csv',encoding='utf-8-sig');new=cleaned('phone').drop_duplicates('model').set_index('model')
        a=first(raw,(raw.fast_charging_available==0)&raw.fast_charging.isna())
        b=first(raw,raw.resolution_height<raw.resolution_width);y=new.loc[b.model]
        c=first(raw,raw.processor_brand.isin(['tiger','spreadtrum','sc9863a']))
        return [['快充瓦數','空白（標示沒有快充）',f"{new.loc[a.model].fast_charging_w:g} W",'空白代表沒有，補 0'],
                ['解析度',f"高 {b.resolution_height}、寬 {b.resolution_width}",f"長邊 {y.res_long:g}、短邊 {y.res_short:g}",'寬高統一方向'],
                ['晶片名稱',c.processor_brand,new.loc[c.model].chip_line,'同一家的不同寫法合併'],['使用者評分',f"{raw.avg_rating.dropna().iloc[0]:g}",'移除','不是硬體規格']]
    def bike_examples():
        raw=source('bike_hour.csv');a=raw.iloc[0];b=first(raw,raw.hum==0)
        return [['租借人數',f"casual {a.casual} + registered {a.registered}",'兩欄移除','加起來就是答案'],['濕度',f"{b.hum:g}",'缺值','濕度 0 不合理'],
                ['日期',f"{a.dteday} 的 {(raw.dteday==a.dteday).sum()} 筆",'整天放在同一邊','避免同一天又訓練又測試']]
    def shopper_examples():
        raw=source('online_shoppers.csv');a=raw.iloc[0]
        return [['重複資料',f"{len(raw):,} 筆",f"{len(raw.drop_duplicates()):,} 筆",'移除完全相同的列'],
                ['月份',a.Month,f"{a.Month} = 1，其他月份 = 0",'one-hot'],['是否成交',str(a.Revenue).upper(),str(int(a.Revenue)),'轉成 0／1']]
    def wholesale_examples():
        raw=source('wholesale_customers.csv');a=raw.iloc[0];rows=[]
        for col in ['Fresh','Milk','Detergents_Paper']:
            v=np.log1p(raw[col]);rows.append([name(col),f"{a[col]:,}",f"{(v.iloc[0]-v.mean())/v.std(ddof=0):.2f}",'取 log 後標準化'])
        return rows+[['通路、地區',f"{a.Channel}、{a.Region}",'不放入分群','只用採購金額分群']]
    def pick(rows,cols):return [[c[0],c[1],c[2]] for c in rows if c[0] in cols]

    s=d.slide('','大家好，我的期末專題一共有五個主題，用到迴歸、KNN 和 K-means 三種方法。')
    d.text(s,1.0,2.0,9,1,'機器學習期末專題',48,'FFFFFF',True);d.text(s,1.05,3.35,9,.6,'迴歸、K 鄰近演算法與 K-means 的五個應用',22,'C9DCEF')
    d.text(s,1.05,5.6,8,.5,'組別／姓名：',18,'FFFFFF')
    s=d.slide('報告大綱','每個主題依序說明主題定義、資料集、相關性與縮放，最後是預測結果。')
    d.table(s,1.2,1.7,10.9,[['主題','方法','資料'],['1. 筆電價格預測','迴歸','Kaggle Laptop Price'],['2. 手機價格預測與分群','迴歸、K-means','Kaggle Smartphones'],
      ['3. 共享單車租借量預測','迴歸','UCI Bike Sharing'],['4. 網購成交預測','KNN','UCI Online Shoppers'],['5. 批發客戶分群','K-means','UCI Wholesale Customers']],18,.7,[4.5,2.6,3.8])

    # 1 laptop
    q=L['audit'];win=next(z for z in L['metrics'] if z['model']==L['selected_model'])
    intro('主題一：筆電價格預測','由硬體規格預測筆電售價（歐元）。',f"{q['raw_rows']:,} 筆、{q['raw_columns']} 欄：品牌、CPU、記憶體、儲存、螢幕、重量等。",
      f"移除重複 {q['duplicate_rows_removed']} 筆。\n文字規格（8GB、1.37kg）轉成數值。\n同一產品線不同時出現在訓練與測試。",laptop_examples(),'第一個主題是筆電。原始資料的規格都是文字，要先轉成數字模型才能比較大小。')
    relation(f"筆電：{name(next(iter(L['top_correlations'])))}和價格最相關",L['top_correlations'],scaled('laptop',['ram_gb','ssd_gb','weight_kg','cpu_ghz']),'處理器等級、記憶體和 SSD 容量與價格關係最大。','和價格最相關的是處理器等級。記憶體和 SSD 容量的單位差很多，看右下的圖，縮放後才在同一把尺上。',cleaned('laptop'),['ram_gb','ssd_gb'])
    base=mean_row(L)
    s=d.slide(f"筆電：只看規格，價格誤差約 {win['test_mdape']:.0%}",f"每一點是一台測試用的筆電，越靠近橘線代表預測越準。如果每台都猜平均價，誤差中位數是百分之 {base['test_mdape']*100:.0f}，模型降到百分之 {win['test_mdape']*100:.0f}。")
    pr=read('laptop_predictions');d.scatter(s,.8,1.4,8.2,5.4,pr.actual,pr[L['selected_model']],'測試資料：實際與預測價格（EUR）')
    d.table(s,9.3,2.0,3.5,[['指標','隨機森林' if L['selected_model']=='Random forest' else L['selected_model'],'猜平均'],['誤差中位數',f"{win['test_mdape']:.1%}",f"{base['test_mdape']:.1%}"],['誤差 20% 內',f"{win['test_within_20pct']:.0%}",f"{base['test_within_20pct']:.0%}"],['R²（log）',f"{win['test_r2_log']:.2f}",f"{base['test_r2_log']:.2f}"]],12,widths=[1.45,1.15,.9])
    d.text(s,9.3,4.2,3.4,2,'比較 Ridge、KNN、隨機森林後，以交叉驗證選出誤差最小的模型。',15,GRAY)

    # 2 phone
    q=P['audit'];win=next(z for z in P['metrics'] if z['model']==P['selected_model']);cl=P['clustering']
    intro('主題二：手機價格預測與分群','由規格預測手機售價（印度盧比），並依規格分群。',f"{q['raw_rows']} 筆、{q['raw_columns']} 欄：處理器、記憶體、螢幕、電池、快充、相機、5G 等。",
      f"沒有快充的空白瓦數補 0（{q['fast_charging_zero_w']} 筆）。\n解析度寬高顛倒修正（{q['resolution_swapped_rows']} 筆）。\n其他缺值用訓練資料中位數補。",phone_examples(),'第二個主題是手機。重點是空白的意思不一樣，沒有快充要補零，不能用中位數。')
    relation(f"手機：{name(next(iter(P['top_correlations'])))}和價格最相關",P['top_correlations'],scaled('phone',['processor_speed','ram_gb','storage_gb','battery_mah']),'處理器時脈、解析度和記憶體與價格關係最大。','手機和價格最相關的是處理器時脈。電池容量是幾千，時脈只有個位數，一定要縮放。',cleaned('phone'),['processor_speed','battery_mah'])
    base=mean_row(P)
    s=d.slide(f"手機：誤差約 {win['test_mdape']:.0%}，奢華款猜不準",f"全部猜平均價的話，誤差中位數是百分之 {base['test_mdape']*100:.0f}，模型降到百分之 {win['test_mdape']*100:.0f}。少數奢華款的價格無法用規格解釋。")
    pr=read('phone_predictions');d.scatter(s,.8,1.4,8.2,5.4,pr.actual,pr[P['selected_model']],'測試資料：實際與預測價格（INR）')
    d.table(s,9.3,2.0,3.5,[['指標','模型','猜平均'],['誤差中位數',f"{win['test_mdape']:.1%}",f"{base['test_mdape']:.1%}"],['誤差 20% 內',f"{win['test_within_20pct']:.0%}",f"{base['test_within_20pct']:.0%}"],['R²（log）',f"{win['test_r2_log']:.2f}",f"{base['test_r2_log']:.2f}"]],12,widths=[1.45,1.15,.9])
    worst=P['largest_test_errors'][0]
    d.text(s,9.3,4.2,3.4,2,f"右下最遠的一點是 {worst['name']}：\n實際 {worst['actual']:,.0f}，預測 {worst['predicted']:,.0f}。\n奢華品牌的價格無法用規格解釋。",15,GRAY)
    s=d.slide(f"手機：不看價格也分出 {cl['selected_k']} 種價位",f"只用規格分群，不給價格，分出 {cl['selected_k']} 群之後，價格自然有高低之分。")
    prof=cl['profile'];d.chart(s,XL_CHART_TYPE.COLUMN_CLUSTERED,.6,1.45,7.2,5.1,[f"第 {int(z['segment'])+1} 群" for z in prof],[('價格中位數',[z['price'] for z in prof])],'各群價格中位數（INR）','#,##0')
    d.table(s,8.1,1.7,4.6,[['群','手機數','記憶體','5G 比例']]+[[int(z['segment'])+1,int(z['n']),f"{z['ram_gb']:.0f} GB",f"{z['share_5g']:.0%}"] for z in prof],13)
    d.text(s,8.1,3.8,4.6,.8,f"k = {cl['selected_k']}，silhouette = {cl['silhouette']:.2f}。\n分群沒有使用價格。",16)

    # 3 bike
    a=b['audit'];win=next(z for z in b['metrics'] if z['model']==b['selected'])
    intro('主題三：共享單車租借量預測','用時間和天氣預測每小時租借量。',f"{a['rows']:,} 筆、{a['columns']} 欄，華盛頓特區 2011–2012 年。",
      f"casual + registered 就等於答案，移除。\n濕度為 0 的 {a['zero_humidity']} 筆視為缺值。\n以「整天」切分訓練與測試。",bike_examples(),'第三個主題是共享單車。有兩個欄位加起來就是答案，要拿掉，不然等於作弊。')
    relation(f"單車：{'、'.join(name(k) for k in list(b['correlations'])[:2])}最有關係",b['correlations'],pick([[c,m,sd] for c,m,sd,*_ in b['scaling']],['temp','hum','windspeed','hr']),'氣溫和時段的關係最大，濕度越高租借越少。','氣溫和小時跟租借量最有關係。',source('bike_hour.csv'),['temp','hr'])
    base=next(z for z in b['metrics'] if z['model']=='平均值基準')
    s=d.slide(f"單車：預測誤差從 {base['test_rmse']:.0f} 降到 {win['test_rmse']:.0f}",f"藍線是實際值，橘線是預測值，兩條很接近。全部猜平均的 RMSE 是 {base['test_rmse']:.0f}，模型降到 {win['test_rmse']:.0f}。早上八點和下午五點是高峰。")
    raw=pd.read_csv(ROOT/'data'/'raw'/'bike_hour.csv').set_index('instant');pr=read('bike_predictions');pr['hr']=raw.hr.loc[pr.instant].values;g=pr.groupby('hr')[['actual','predicted']].mean()
    d.chart(s,XL_CHART_TYPE.LINE,.6,1.4,9,5.3,[str(i) for i in g.index],[('實際',g.actual.round(1)),('預測',g.predicted.round(1))],'測試日期：各小時平均租借量',labels=False)
    d.table(s,9.75,2.0,3.1,[['指標',b['selected'],'猜平均'],['RMSE',f"{win['test_rmse']:.1f}",f"{base['test_rmse']:.1f}"],['MAE',f"{win['test_mae']:.1f}",f"{base['test_mae']:.1f}"],['R²',f"{win['test_r2']:.2f}",f"{base['test_r2']:.2f}"]],12,widths=[.8,1.3,1.0])
    d.text(s,9.9,4.2,2.8,2.4,f"若用前面日期預測最後 20%，RMSE 會升到 {b['time_split_rmse']:.0f}。",14,GRAY)

    # 4 shoppers
    a=sh['audit'];m={z['model']:z for z in sh['metrics']};knn,lr=m['KNN 分類'],m['Logistic 迴歸'];nopv=sh['ablation'][2]
    intro('主題四：網購成交預測','由瀏覽行為判斷訪客會不會下單。',f"{a['rows']:,} 筆、{a['columns']} 欄：頁面瀏覽數、停留時間、跳出率、月份等。",
      f"移除重複 {a['duplicates']} 筆。\n類別欄位做 one-hot。\n成交只占 {a['buy_rate']:.1%}，用分層抽樣。",shopper_examples(),'第四個主題是預測訪客會不會買。會買的人只有一成五左右，資料不平衡。')
    relation(f"網購：縮放後 KNN 的 F1 從 {sh['ablation'][1]['f1']:.2f} 升到 {sh['ablation'][0]['f1']:.2f}",sh['correlations'],[[c,mn,sd] for c,mn,sd,*_ in sh['scaling'] if c in ['ProductRelated','ProductRelated_Duration','PageValues']],f"不縮放時 KNN 的 F1 只有 {sh['ablation'][1]['f1']:.2f}，縮放後 {sh['ablation'][0]['f1']:.2f}。",'這個主題很能看出縮放的重要，KNN 是算距離的，不縮放效果差很多。',source('online_shoppers.csv').drop_duplicates(),['ProductRelated','ProductRelated_Duration'])
    base=m['多數類基準']
    s=d.slide('網購：KNN 漏掉多數買家，輸給 Logistic',f"如果全部猜不買，正確率也有百分之 {base['accuracy']*100:.0f}，但一個買家都抓不到，F1 是 0。KNN 說會買的時候多半是對的，但是漏掉很多買家，Logistic 迴歸整體比較好。")
    d.chart(s,XL_CHART_TYPE.COLUMN_CLUSTERED,.6,1.45,7.4,4.6,['Precision','Recall','F1'],[('KNN',[knn[k] for k in ['precision','recall','f1']]),('Logistic 迴歸',[lr[k] for k in ['precision','recall','f1']])],'測試資料表現')
    pr=read('shopper_predictions');cm=pd.crosstab(pr.actual,pr.predicted)
    d.text(s,8.3,1.55,4.4,.4,'KNN 混淆矩陣',16,NAVY,True)
    d.table(s,8.3,2.05,4.4,[['','預測沒買','預測有買'],['實際沒買',cm.loc[0,0],cm.loc[0,1]],['實際有買',cm.loc[1,0],cm.loc[1,1]]],14,.55)
    d.text(s,8.3,4.1,4.4,1.2,f"比較基準：全部猜「沒買」\n正確率有 {base['accuracy']:.0%}，但 F1 是 {base['f1']:.0f}。",15,GRAY)
    d.text(s,.7,6.2,11.5,.7,f"拿掉 PageValues 後 F1 降到 {nopv['f1']:.2f}，模型很依賴這個欄位。",16)

    # 5 wholesale
    a=w['audit'];prof=w['profile']
    intro('主題五：批發客戶分群','依採購金額把客戶分類。',f"{a['rows']} 位客戶、{a['columns']} 欄：生鮮、乳品、雜貨、冷凍、清潔用品、熟食的年採購額。",
      "沒有缺值。\n金額差距很大，先取 log 再標準化。\n通路與地區不放入分群。",wholesale_examples(),'第五個主題沒有標準答案，用 K-means 把採購習慣相近的客戶分在一起。')
    cm=read('wholesale_segments')[['Fresh','Milk','Grocery','Frozen','Detergents_Paper','Delicassen']].corr();pairs=sorted(((f'{name(x)}–{name(y)}',float(cm.loc[x,y])) for i,x in enumerate(cm) for y in list(cm)[i+1:]),key=lambda z:-abs(z[1]))
    s_rows=[[c,mn,sd] for c,mn,sd,*_ in w['scaling'] if c in ['Fresh','Milk','Grocery','Detergents_Paper']]
    relation(f"批發：{pairs[0][0].replace('–','和')}常一起採購",dict(pairs[:4]),s_rows,'雜貨、清潔用品、乳品常常一起採購。（分群沒有預測目標，改看特徵之間的相關）','雜貨和清潔用品的相關最高。',source('wholesale_customers.csv'),['Fresh','Detergents_Paper'],log=True)
    s=d.slide('批發：分出餐旅和零售兩種傾向',f"分成 {w['k']} 群，一群偏生鮮和冷凍，多半是餐廳旅館；另一群偏雜貨和清潔用品，多半是零售店。")
    cats=['Fresh','Milk','Grocery','Frozen','Detergents_Paper','Delicassen']
    c=d.chart(s,XL_CHART_TYPE.COLUMN_CLUSTERED,.5,1.45,9,4.7,[name(c) for c in cats],[(f"第 {z['segment']+1} 群",[z[c] for c in cats]) for z in prof],'各群年採購額中位數','#,##0')
    c.plots[0].gap_width=60;c.plots[0].overlap=-15;c.plots[0].data_labels.font.size=Pt(10)
    d.table(s,9.7,2.0,3.3,[['群','客戶數','餐旅占比']]+[[z['segment']+1,z['n'],f"{z['horeca_share']:.0%}"] for z in prof],14,widths=[.6,1.2,1.5])
    d.text(s,9.9,3.8,2.8,2.4,f"silhouette = {w['silhouette']:.2f}，兩群的界線不是很清楚。",14,GRAY)

    s=d.slide('總結','總結來說，資料整理和特徵縮放對結果影響很大。以上是我的報告，謝謝。')
    pct=lambda part:next(z for z in part['metrics'] if z['model']==part['selected_model'])['test_mdape']
    d.table(s,.9,1.55,11.5,[['主題','方法','結果','比較基準'],['筆電價格','隨機森林迴歸',f"誤差中位數 {pct(L):.1%}",f"猜平均 {mean_row(L)['test_mdape']:.1%}"],
      ['手機價格','迴歸、K-means',f"誤差中位數 {pct(P):.1%}，分 {cl['selected_k']} 群",f"猜平均 {mean_row(P)['test_mdape']:.1%}"],
      ['單車租借量','隨機森林迴歸',f"RMSE {next(z for z in b['metrics'] if z['model']==b['selected'])['test_rmse']:.1f}",f"猜平均 {next(z for z in b['metrics'] if z['model']=='平均值基準')['test_rmse']:.1f}"],
      ['網購成交','KNN',f"F1 {knn['f1']:.2f}，漏掉的買家偏多",f"全部猜不買 {m['多數類基準']['f1']:.2f}"],['批發客戶','K-means',f"分 {w['k']} 群",'無標準答案']],16,.55,[2.2,2.4,3.9,3.0])
    d.text(s,.9,5.3,11.5,1.4,'做完的心得：先把資料整理好、特徵縮放到同一尺度，模型的結果才可靠。\n限制：資料年份較舊；分群沒有標準答案。',17)
    d.save();return len(d.prs.slides)
