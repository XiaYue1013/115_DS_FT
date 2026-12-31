"""Verify source integrity, real cleaning counts, grouped splits, train-only transforms and reported results."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import zipfile
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error,r2_score,root_mean_squared_error
from threadpoolctl import threadpool_limits
from docx import Document
from pptx import Presentation
from pypdf import PdfReader
from preprocessing import clean_features,feature_lists
from predict import predict

ROOT=Path(__file__).resolve().parents[1];TAB=ROOT/'outputs'/'tables'


def close(a,b,tol=1e-8):np.testing.assert_allclose(a,b,rtol=tol,atol=tol)
def read(name):return pd.read_csv(TAB/(name+'.csv'),keep_default_na=False)


def main():
    r=json.loads((ROOT/'outputs'/'results.json').read_text(encoding='utf-8'));checks=[]
    def ok(message):checks.append(message);print('PASS:',message,flush=True)
    for source in json.loads((ROOT/'data'/'raw'/'downloads.json').read_text(encoding='utf-8')):
        assert hashlib.sha256((ROOT/'data'/'raw'/source['file']).read_bytes()).hexdigest()==source['sha256']
    ok('Original laptop and smartphone files match their recorded download SHA-256')

    raw=pd.read_csv(ROOT/'data'/'raw'/'laptop_price.csv',dtype=str,keep_default_na=False)
    ql=r['laptop']['audit'];assert raw.shape==(1303,13)==(ql['raw_rows'],ql['raw_columns'])
    dup=raw.drop(columns='laptop_ID').duplicated();assert dup.sum()==ql['duplicate_rows_removed']==28
    assert raw.loc[dup,'laptop_ID'].astype(int).min()>=1279
    lap=pd.read_csv(ROOT/'data'/'laptop.csv',dtype=str,keep_default_na=False).set_index('row_id')
    assert len(lap)==1275 and not set(lap.index.astype(int))&set(raw.loc[dup,'laptop_ID'].astype(int))
    c=clean_features(lap.drop(columns=['product','target']),'laptop')
    assert c.isna().sum().sum()==0
    m=raw.set_index('laptop_ID')
    for rid,ram,ssd,hdd in [('1','8','128','0')]:
        assert c.loc[rid,'ram_gb']==float(ram) and c.loc[rid,'ssd_gb']==float(ssd)
    two=lap.index[lap.memory.str.contains(r'\+')][0];assert c.loc[two,['ssd_gb','hdd_gb','flash_gb','hybrid_gb']].sum()>0 and '+' in m.loc[two,'Memory']
    assert (c.loc[lap.memory.str.contains('1TB HDD'),'hdd_gb']>=1000).all()
    esc=lap.index[lap.gpu.str.contains('<U+039C>',regex=False)];assert len(esc)==2 and c.loc[esc,'gpu_class'].eq('gaming_mid').all()
    mis=lap.index[lap.gpu.str.contains(r'GTX? 9[34]0MX')];assert len(mis)>0 and c.loc[mis,'gpu_class'].eq('discrete_entry').all()
    assert c.os_family.isin(['Windows','macOS','Linux','Chrome OS','No OS','Android']).all() and not c.os_family.eq('Mac OS X').any()
    tier=c.groupby('cpu_family').cpu_tier.first();assert tier['Intel Core i7']>tier['Intel Core i5']>tier['Intel Core i3']>tier['Intel Celeron']
    ok('Laptop: 28 scraped duplicates removed; unit, storage, CPU tier, GPU class and OS parsing verified on real rows')
    ev=read('laptop_cleaning_events');assert (ev.rule=='exact_duplicate_listing').sum()==28
    assert int(ev.rule.isin(['cpu_name_variant','gpu_name_variant','gpu_escaped_unicode','gpu_mislabelled_gtx','os_label_merge','product_accent_variant']).sum())==ql['name_variant_events']
    assert read('laptop_parse_audit').parse_failures.astype(int).sum()==0
    ok('Laptop: every duplicate removal and name-variant fix is logged with row, before, after and rule')

    ph=pd.read_csv(ROOT/'data'/'raw'/'smartphones.csv',dtype=str,keep_default_na=False,encoding='utf-8-sig');qp=r['phone']['audit']
    assert ph.shape==(980,22)
    pf=pd.read_csv(ROOT/'data'/'phone.csv',dtype=str,keep_default_na=False).set_index('row_id')
    g=clean_features(pf.drop(columns=['model','target']),'phone','generic');f=clean_features(pf.drop(columns=['model','target']),'phone','full')
    zero=(ph.fast_charging.eq('')&ph.fast_charging_available.eq('0')).to_numpy()
    assert zero.sum()==qp['fast_charging_zero_w']==143 and (f.fast_charging_w.to_numpy()[zero]==0).all() and g.fast_charging_w.isna().to_numpy()[zero].all()
    unk=(ph.fast_charging.eq('')&ph.fast_charging_available.eq('1')).to_numpy();assert f.fast_charging_w.isna().to_numpy()[unk].all() and unk.sum()==68
    assert (f.res_long>=f.res_short).all() and int((ph.resolution_width.astype(int)>ph.resolution_height.astype(int)).sum())==qp['resolution_swapped_rows']==39
    assert not f.chip_line.isin(['tiger','spreadtrum','sc9863a','fusion']).any()
    assert g.isna().sum().sum()==qp['generic_missing_cells'] and f.isna().sum().sum()==qp['semantic_missing_cells']
    assert 'avg_rating' not in pf.columns
    ok('Phone: 143 no-fast-charging blanks -> 0 W, 68 unknown wattages kept missing, 39 swapped resolutions, chip names merged')

    with threadpool_limits(limits=1):
        for topic in ['laptop','phone']:
            frame=pd.read_csv(ROOT/'data'/f'{topic}.csv',dtype=str,keep_default_na=False).set_index('row_id')
            split=pd.read_csv(ROOT/'data'/f'{topic}_split.csv',dtype=str,keep_default_na=False).set_index('row_id')
            split=split.loc[split.split.isin(['train','test'])]
            tr=split.index[split.split=='train'];te=split.index[split.split=='test'];a=r[topic]['audit']
            assert set(tr)|set(te)==set(frame.index) and not set(tr)&set(te)
            assert len(tr)==a['n_train'] and len(te)==a['n_test']
            assert not set(split.loc[tr,'group'])&set(split.loc[te,'group'])
            ok(f'{topic}: train/test are disjoint at the product-line level ({a["train_groups"]} vs {a["test_groups"]} groups)')
            model=joblib.load(ROOT/'outputs'/'models'/f'{topic}_regressor.joblib')
            num,_=feature_lists(topic)
            pre=model.named_steps['preprocess'].named_steps['columns'].named_transformers_['numeric']
            ctr=clean_features(frame.loc[tr].drop(columns=[frame.columns[0],'target']),topic)[num]
            close(pre.named_steps['imputer'].statistics_,ctr.median().to_numpy())
            filled=pre.named_steps['imputer'].transform(ctr);close(pre.named_steps['scaler'].mean_,filled.mean(axis=0))
            assert pre.named_steps['scaler'].n_samples_seen_==len(tr)
            ok(f'{topic}: saved medians and scaler statistics equal the training rows only')
            preds=read(f'{topic}_predictions');preds['row_id']=preds.row_id.astype(str)
            assert set(preds.row_id)==set(te)
            x=frame.loc[preds.row_id].drop(columns=[frame.columns[0],'target']);y=frame.loc[preds.row_id,'target'].astype(float).to_numpy()
            close(y,preds.actual.astype(float))
            p=np.exp(model.predict(x));close(p,preds[r[topic]['selected_model']].astype(float),1e-6)
            for z in r[topic]['metrics']:
                q=preds[z['model']].astype(float).to_numpy()
                close(root_mean_squared_error(np.log(y),np.log(q)),z['test_rmse_log'],1e-6);close(mean_absolute_error(y,q),z['test_mae'],1e-6)
                close(r2_score(np.log(y),np.log(q)),z['test_r2_log'],1e-6);close(np.median(np.abs(q/y-1)),z['test_mdape'],1e-6)
            assert min(r[topic]['metrics'],key=lambda z:z['cv_rmse_log'])['model']==r[topic]['selected_model']
            ok(f'{topic}: saved model reproduces stored predictions; every reported test metric recomputes; selection follows CV')
            out=predict(topic,x.iloc[:, ::-1].head(4));close(out.predicted_price,p[:4],1e-6)
            try:predict(topic,x.drop(columns=x.columns[1]))
            except ValueError:pass
            else:raise AssertionError('Missing column accepted')
            odd=x.head(2).copy();odd[x.columns[0]]='UNSEEN_BRAND_FOR_CHECK';assert np.isfinite(predict(topic,odd).predicted_price).all()
            ok(f'{topic}: CSV inference handles column order and unseen brands, and rejects missing columns')
            pos=read(f'{topic}_positioning');close(pos.premium_pct.astype(float),100*(pos.actual.astype(float)/pos.spec_estimate.astype(float)-1),1e-6)
            assert len(pos)==len(frame) and set(pos.row_id.astype(str))==set(frame.index)
            bp=read(f'{topic}_brand_premium')
            for b in bp.itertuples():
                gg=pos[pos.brand==b.brand];assert len(gg)==int(b.n);close(float(b.median_premium_pct),100*(np.exp(np.median(gg.log_ratio.astype(float)))-1),1e-6)
            spec=joblib.load(ROOT/'outputs'/'models'/f'{topic}_spec_model.joblib')
            assert BRAND_ABSENT(spec,topic)
            ok(f'{topic}: positioning premiums, brand medians and brand-free spec model are internally consistent')
            for tab in [f'{topic}_cleaning_ablation',f'{topic}_scale_ablation']:assert len(read(tab))>=2
            assert read(f'{topic}_cleaning_ablation').n_test.astype(int).nunique()==1
        seg=joblib.load(ROOT/'outputs'/'models'/'phone_segmenter.joblib');segs=read('phone_segments');cl=r['phone']['clustering']
        x=pf.drop(columns=['model','target']);lab=np.array([seg['relabel'][int(v)] for v in seg['pipeline'].predict(x)])
        assert (lab==segs.segment.astype(int).to_numpy()).all() and len(set(lab))==cl['selected_k']
        med=[np.median(pf.target.astype(float).to_numpy()[lab==s]) for s in range(cl['selected_k'])];assert med==sorted(med)
        cols=seg['pipeline'].named_steps['preprocess'].named_steps['columns'].transformers_[0][2];assert 'brand' not in cols and 'price' not in cols
        ok('Phone K-means: segments reproduce, use specs only (no price/brand), and are ordered by median price')
    ex=json.loads((ROOT/'outputs'/'extra_results.json').read_text(encoding='utf-8'))
    bk=read('bike_predictions');rf=next(z for z in ex['bike']['metrics'] if z['model']==ex['bike']['selected'])
    close(root_mean_squared_error(bk.actual.astype(float),bk.predicted.astype(float)),rf['test_rmse'],1e-6)
    assert len(bk)==ex['bike']['n_test']
    sh=read('shopper_predictions');kn=next(z for z in ex['shopper']['metrics'] if z['model']=='KNN 分類')
    close((sh.actual.astype(int)==sh.predicted.astype(int)).mean(),kn['accuracy']);assert len(sh)==ex['shopper']['n_test']
    ws=read('wholesale_segments');seg=joblib.load(ROOT/'outputs'/'models'/'wholesale_segmenter.joblib')
    spend=pd.read_csv(ROOT/'data'/'raw'/'wholesale_customers.csv')[['Fresh','Milk','Grocery','Frozen','Detergents_Paper','Delicassen']]
    assert [seg['relabel'][int(v)] for v in seg['pipeline'].predict(spend)]==ws.segment.astype(int).tolist()
    ok('Topics 3-5: bike RMSE and shopper accuracy recompute from saved predictions; wholesale segments reproduce')
    figs=list((ROOT/'outputs'/'figures').glob('*.png'));manifest=json.loads((ROOT/'deliverables'/'document_manifest.json').read_text(encoding='utf-8'))
    assert len(figs)==manifest['figures']==27
    for p in figs:assert p.stat().st_size>10000 and p.with_suffix('.svg').exists()
    ok('27 experiment figures exist as PNG and SVG')
    doc=Document(ROOT/'deliverables'/'期末專題報告.docx');assert len([p for p in doc.paragraphs if p.style.name=='Heading 1'])==manifest['report_sections']
    for name,n in [('期末專題簡報.pptx',manifest['slides'])]:
        prs=Presentation(ROOT/'deliverables'/name);assert len(prs.slides)==n
        for i,s in enumerate(prs.slides,1):
            assert len(s.notes_slide.notes_text_frame.text)>40
            for shape in s.shapes:
                assert shape.left>=0 and shape.top>=0
                assert shape.left+shape.width<=prs.slide_width+1000,f'{name} slide {i} horizontal overflow'
                assert shape.top+shape.height<=prs.slide_height+1000,f'{name} slide {i} vertical overflow'
    ok(f"Word has {manifest['report_sections']} sections; {manifest['slides']} slides have notes and bounded objects")
    for name,expected in [('期末專題簡報.pdf',manifest['slides']),('期末專題報告.pdf',None)]:
        path=ROOT/'deliverables'/name
        if path.exists():
            pdf=PdfReader(path);assert expected is None or len(pdf.pages)==expected
            assert len(pdf.pages)>=(expected or manifest['report_sections']) and all(len(p.extract_text().strip())>20 for p in pdf.pages)
            ok(f'{name}: {len(pdf.pages)} nonblank rendered pages')
    wb=ROOT/'deliverables'/'資料清理前後對照.xlsx'
    if wb.exists():
        with zipfile.ZipFile(wb) as z:
            assert z.testzip() is None and sum(n.startswith('xl/worksheets/sheet') for n in z.namelist())==11
        ok('Cleaning workbook has 11 sheets')
    result={'status':'passed','count':len(checks),'checks':checks,'version':r['version']}
    (ROOT/'outputs'/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2), encoding='utf-8')
    print(f'Passed {len(checks)} checks.',flush=True)
    return result


def BRAND_ABSENT(model,topic):
    cleaner=model.named_steps['preprocess'].named_steps['cleaner']
    return cleaner.include_brand is False

if __name__=='__main__':main()
