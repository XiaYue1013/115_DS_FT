"""Verify real cleaning counts, split integrity, train-only transforms and saved results."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import zipfile
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score,adjusted_rand_score,average_precision_score,f1_score,
 mean_absolute_error,r2_score,roc_auc_score,root_mean_squared_error,silhouette_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from threadpoolctl import threadpool_limits
from docx import Document
from pptx import Presentation
from pypdf import PdfReader
from datasets import signature
from preprocessing import clean_features,make_preprocessor,AMES_NUMERIC,ADULT_NUMERIC
from predict import predict

ROOT=Path(__file__).resolve().parents[1];TAB=ROOT/'outputs'/'tables'


def close(a,b):np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-8)


def read(name):return pd.read_csv(TAB/(name+'.csv'))


def main():
    r=json.loads((ROOT/'outputs'/'results.json').read_text());checks=[]
    def ok(message):checks.append(message);print('PASS:',message,flush=True)
    downloads=json.loads((ROOT/'data'/'raw'/'downloads.json').read_text())
    for source in downloads:
        file=ROOT/'data'/'raw'/source['file']
        assert hashlib.sha256(file.read_bytes()).hexdigest()==source['sha256']
    with zipfile.ZipFile(ROOT/'data'/'raw'/'adult.zip') as z:
        for name in ['adult.data','adult.test','adult.names']:
            assert z.read(name)==(ROOT/'data'/'raw'/name).read_bytes()
    ok('Downloaded original source hashes and extracted Adult files are unchanged')
    raw=pd.read_csv(ROOT/'data'/'raw'/'AmesHousing.txt',sep='\t',dtype=str,keep_default_na=False)
    assert raw.shape==(2930,82)
    xraw=raw.drop(columns=['Order','PID','SalePrice'])
    close(xraw.isin(['','NA','?']).sum().sum(),r['ames']['audit']['raw_marker_cells'])
    a=pd.read_csv(ROOT/'data'/'ames.csv',index_col='row_id',dtype=str,keep_default_na=False)
    a.index=a.index.astype(int)
    aclean=clean_features(a.drop(columns='target'),'ames')
    assert aclean.isna().sum().sum()==r['ames']['audit']['remaining_missing_cells']
    assert aclean.alley.eq('No_Alley').sum()==2732
    assert aclean.pool_qc.eq('No_Pool').sum()==2917
    assert aclean.mas_vnr_type.eq('No_Veneer').sum()>1000
    assert pd.isna(aclean.loc[2261,'garage_yr_blt']) and raw.loc[2260,'Garage Yr Blt']=='2207'
    assert pd.isna(aclean.loc[2181,'year_remod_add'])
    assert aclean.total_bsmt_sf.eq(0).sum()==aclean.bsmt_qual.eq('No_Basement').sum()
    ok('Ames: raw missing markers, documented absences, literal None and suspicious years are actually transformed')
    events=pd.read_csv(TAB/'ames_cleaning_events.csv',keep_default_na=False)
    assert (events.rule=='documented_absence').sum()==r['ames']['audit']['documented_absence_cells']
    assert events.rule.str.startswith('year_').sum()==r['ames']['audit']['invalid_year_cells']
    assert len(events)==r['ames']['audit']['raw_marker_cells']+r['ames']['audit']['invalid_year_cells']
    ok('Ames: every raw missing marker and suspicious-year event has a row/column/before/after/rule record')
    bevents=pd.read_csv(TAB/'adult_cleaning_events.csv',keep_default_na=False)
    qb=r['adult']['audit']
    assert (bevents.rule=='strip_test_label_period').sum()==qb['test_labels_normalized']==16281
    assert (bevents.rule=='question_mark_to_missing').sum()==qb['missing_cells']==6465
    assert (bevents['column']=='<ROW>').sum()==qb['removed_rows']==55
    assert read('adult_whitespace_audit').trimmed_cells.sum()==qb['trimmed_cells']
    ok('Adult: real ? cells, 16281 label corrections, whitespace totals and 55 exclusions match logs')
    frames={};splits={}
    with threadpool_limits(limits=1):
        for topic in ['ames','adult']:
            frame=pd.read_csv(ROOT/'data'/f'{topic}.csv',index_col='row_id',dtype=str,keep_default_na=False)
            frame.index=frame.index.astype(int)
            split=pd.read_csv(ROOT/'data'/f'{topic}_split.csv').set_index('row_id')
            tr=split.index[split.split=='train'];te=split.index[split.split=='test']
            frames[topic]=frame;splits[topic]=(tr,te)
            assert not set(tr)&set(te)
            assert len(tr)==r[topic]['audit']['n_train'] and len(te)==r[topic]['audit']['n_test']
            assert set(split.index)==set(frame.index)
            if topic=='ames':
                assert set(tr)|set(te)==set(frame.index)
                assert frame.loc[tr,'yr_sold'].astype(int).max()==2009
                assert frame.loc[te,'yr_sold'].eq('2010').all()
                per=read('ames_cv_periods');assert (per.train_month_max<per.validation_month_min).all()
            else:
                assert split.split.eq('excluded').sum()==55
                assert not set(signature(frame.loc[tr].drop(columns='target')))&set(signature(frame.loc[te].drop(columns='target')))
                cvassign=read('adult_cv_assignments')
                assert cvassign.groupby('feature_hash').validation_fold.nunique().max()==1
                assert set(cvassign.row_id)==set(tr)
            ok(f'{topic}: preserved row IDs, train/test disjointness and time/group CV constraints')
            model=joblib.load(ROOT/'outputs'/'models'/('ames_regressor.joblib' if topic=='ames' else 'adult_classifier.joblib'))
            pipe=model.regressor_ if topic=='ames' else model
            pre=pipe.named_steps['preprocess'];col=pre.named_steps['columns'];num=col.named_transformers_['numeric']
            cols=AMES_NUMERIC if topic=='ames' else ADULT_NUMERIC
            cleaned=clean_features(frame.loc[tr].drop(columns='target'),topic)
            vals=num.named_steps['transform'].transform(cleaned[cols])
            close(num.named_steps['imputer'].statistics_,np.nanmedian(vals.to_numpy(),axis=0))
            filled=num.named_steps['imputer'].transform(vals)
            close(num.named_steps['scaler'].mean_,filled.mean(axis=0));close(num.named_steps['scaler'].scale_,np.where(filled.std(axis=0)==0,1,filled.std(axis=0)))
            assert num.named_steps['transform'].n_samples_seen_==len(tr)
            assert num.named_steps['scaler'].n_samples_seen_==len(tr)
            ok(f'{topic}: saved imputation medians, numeric transforms and scaler use training rows only')
            preds=read(topic+'_predictions');assert set(preds.row_id)==set(te)
            x=frame.loc[preds.row_id].drop(columns='target');y=frame.loc[preds.row_id,'target'].astype(float).to_numpy()
            close(y,preds.actual);pred=model.predict(x);close(pred,preds[r[topic]['selected_model']])
            # User CSVs may infer numeric-coded categorical columns as integers.
            inferred=pd.read_csv(ROOT/'data'/f'{topic}.csv',keep_default_na=False).set_index('row_id').loc[preds.row_id].drop(columns='target')
            close(predict(topic,inferred.loc[:,list(reversed(inferred.columns))]).prediction,pred)
            for z in r[topic]['metrics']:
                p=preds[z['model']]
                if topic=='ames':
                    close(root_mean_squared_error(y,p),z['test_rmse']);close(mean_absolute_error(y,p),z['test_mae']);close(r2_score(y,p),z['test_r2'])
                else:
                    prob=preds[z['model']+' probability']
                    close(accuracy_score(y,p),z['test_accuracy']);close(f1_score(y,p,average='macro'),z['test_macro_f1'])
                    close(roc_auc_score(y,prob),z['test_roc_auc']);close(average_precision_score(y,prob),z['test_average_precision'])
            ok(f'{topic}: saved model, reordered/inferred CSV types and every reported main-model test metric agree')
            try:predict(topic,x.drop(columns=x.columns[0]))
            except ValueError:pass
            else:raise AssertionError('Missing required column accepted')
            unusual=x.head(2).copy();cat='neighborhood' if topic=='ames' else 'workclass';unusual[cat]='UNSEEN_CATEGORY_FOR_CHECK'
            assert np.isfinite(predict(topic,unusual).prediction).all()
            ok(f'{topic}: CSV inference rejects missing columns and handles unseen categorical levels')
        assert min(r['ames']['metrics'],key=lambda z:z['cv_rmse'])['model']==r['ames']['selected_model']
        assert max(r['adult']['metrics'],key=lambda z:z['cv_macro_f1'])['model']==r['adult']['selected_model']
        assert read('ames_cleaning_ablation').n_test.nunique()==1 and read('adult_cleaning_ablation').n_test.nunique()==1
        assert read('adult_cleaning_ablation').n_test.iloc[0]==qb['n_test']
        ok('Model selection follows predeclared CV scores; ablations keep the identical test denominator')
        clipped=joblib.load(ROOT/'outputs'/'models'/'ames_clipping_ablation.joblib')
        t=clipped.regressor_.named_steps['preprocess'].named_steps['columns'].named_transformers_['numeric'].named_steps['transform']
        from preprocessing import AREA_COLUMNS
        tr=splits['ames'][0]
        for c in AREA_COLUMNS:
            close(t.lower_[c],aclean.loc[tr,c].quantile(.01));close(t.upper_[c],aclean.loc[tr,c].quantile(.99))
        ok('Ames clipping bounds are learned exclusively from training 1%/99% quantiles')
        # Native sklearn comparison for the selected cached-neighbor CV candidate, entire first fold.
        frame=frames['adult'];tr=splits['adult'][0];x=frame.loc[tr].drop(columns='target');y=frame.loc[tr,'target'].astype(int)
        group=signature(x);cv=list(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42).split(x,y,group));ti,vi=cv[0]
        pre=make_preprocessor('adult',x.columns);ztr=pre.fit_transform(x.iloc[ti]);zva=pre.transform(x.iloc[vi]);k=r['adult']['best_knn']
        native=KNeighborsClassifier(n_neighbors=int(k['k']),weights=k['weights'],algorithm='brute',n_jobs=1).fit(ztr,y.iloc[ti])
        recorded=read('adult_knn_cv_folds');record=recorded[(recorded.fold==1)&(recorded.k==k['k'])&(recorded.weights==k['weights'])].iloc[0]
        close(f1_score(y.iloc[vi],native.predict(zva),average='macro'),record.macro_f1)
        ok('Cached-neighbor CV score matches native sklearn on the entire first validation fold')
        cp=read('adult_cluster_predictions');clusterer=joblib.load(ROOT/'outputs'/'models'/'adult_clusterer.joblib')
        xt=frame.loc[cp.row_id].drop(columns='target');labels=clusterer.predict(xt)
        close(labels,cp.cluster);close(adjusted_rand_score(cp.actual_class,labels),r['adult']['clustering']['test_ari'])
        zte=clusterer.named_steps['preprocess'].transform(xt)
        close(silhouette_score(zte,labels,sample_size=2000,random_state=42),r['adult']['clustering']['test_sample_silhouette'])
        curve=read('adult_cluster_selection');assert curve.loc[curve.train_sample_silhouette.idxmax(),'k']==r['adult']['clustering']['selected_k']
        pca=joblib.load(ROOT/'outputs'/'models'/'adult_pca.joblib');assert pca.named_steps['pca'].n_samples_==len(tr)
        ok('Training-only KMeans/PCA and saved test clusters reproduce sampled silhouette and full-test ARI')
    figs=list((ROOT/'outputs'/'figures').glob('*.png'));assert len(figs)==15
    for p in figs:assert p.stat().st_size>10000 and p.with_suffix('.svg').exists()
    ok('15 actual experiment figures are available in PNG and SVG')
    doc=Document(ROOT/'deliverables'/'期末專題報告.docx');assert len([p for p in doc.paragraphs if p.style.name=='Heading 1'])==22
    manifest=json.loads((ROOT/'deliverables'/'document_manifest.json').read_text())
    prs=Presentation(ROOT/'deliverables'/'期末專題簡報.pptx');assert len(prs.slides)==manifest['slides']
    for i,s in enumerate(prs.slides,1):
        assert len(s.notes_slide.notes_text_frame.text)>50
        for shape in s.shapes:
            assert shape.left>=0 and shape.top>=0
            assert shape.left+shape.width<=prs.slide_width+1000,f'slide {i} horizontal overflow'
            assert shape.top+shape.height<=prs.slide_height+1000,f'slide {i} vertical overflow'
    for name in ['期末專題報告.docx','期末專題簡報.pptx']:
        with zipfile.ZipFile(ROOT/'deliverables'/name) as z:assert z.testzip() is None
    ok(f'Word has all 22 sections; {len(prs.slides)} PPT slides have full notes and bounded objects')
    for name,expected in [('期末專題報告.pdf',manifest['expected_report_pages']),('期末專題簡報.pdf',manifest['slides'])]:
        path=ROOT/'deliverables'/name
        if path.exists():
            pdf=PdfReader(path);assert len(pdf.pages)==expected,f'{name}: expected {expected}, got {len(pdf.pages)}'
            assert all(len(p.extract_text().strip())>20 for p in pdf.pages)
            ok(f'{name}: {expected} nonblank rendered pages')
    workbook=ROOT/'deliverables'/'資料清理前後對照.xlsx'
    if workbook.exists():
        import xml.etree.ElementTree as ET
        ns={'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
        with zipfile.ZipFile(workbook) as z:
            assert z.testzip() is None
            sheets=ET.fromstring(z.read('xl/workbook.xml')).findall('m:sheets/m:sheet',ns)
            assert len(sheets)==9
            row_counts=[len(ET.fromstring(z.read(f'xl/worksheets/sheet{i+1}.xml')).findall('m:sheetData/m:row',ns))-1 for i in range(9)]
            assert row_counts[1]==len(events) and row_counts[3]==len(bevents) and row_counts[-1]==55
        ok('Cleaning workbook contains 9 sheets, every major event and all 55 excluded row IDs')
    result={'status':'passed','count':len(checks),'checks':checks,'version':'dirty-data-v2'}
    (ROOT/'outputs'/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(f'Passed {len(checks)} checks.',flush=True)
    return result

if __name__=='__main__':main()
