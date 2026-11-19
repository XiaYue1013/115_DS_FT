"""Load original files, audit provenance and save reproducible cleaning decisions."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from preprocessing import ADULT_COLUMNS,AMES_NUMERIC,ADULT_NUMERIC,clean_features,normalize_strings,snake

ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'data'/'raw';TAB=ROOT/'outputs'/'tables'


def save_table(name,frame,index=False):frame.to_csv(TAB/(name+'.csv'),index=index,encoding='utf-8-sig')


def signature(frame):return pd.util.hash_pandas_object(frame,index=False).astype(str)


def load_ames():
    frame=pd.read_csv(RAW/'AmesHousing.txt',sep='\t',dtype=str,keep_default_na=False)
    original_columns=frame.columns.tolist();frame.columns=[snake(c) for c in frame.columns]
    frame.index=pd.Index(frame['order'].astype(int),name='row_id')
    x=frame.drop(columns=['order','pid','saleprice']);y=frame.saleprice.astype(float)
    clean=clean_features(x,'ames')
    raw_missing=x.isin(['','?','NA'])
    physical=clean.apply(lambda s:s.astype(str).str.startswith('No_'))
    before=raw_missing.sum();after=clean.isna().sum()
    missing=pd.DataFrame({'feature':x.columns,'raw_marker_cells':before.values,
        'documented_absence_cells':(physical&raw_missing).sum().values,'remaining_missing':after.values,
        'raw_marker_pct':100*before.to_numpy()/len(x)})
    save_table('ames_missingness',missing.sort_values('raw_marker_cells',ascending=False))
    logs=[]
    for col in x:
        mask=raw_missing[col]
        for idx in x.index[mask]:
            val=clean.loc[idx,col]
            logs.append({'row_id':idx,'column':col,'before':x.loc[idx,col],
                'after':'<MISSING>' if pd.isna(val) else val,
                'rule':'documented_absence' if str(val).startswith('No_') else 'unknown_to_missing'})
    for col in ['year_built','year_remod_add','garage_yr_blt']:
        numbers=pd.to_numeric(x[col],errors='coerce')
        invalid=numbers.notna()&clean[col].isna()
        for idx in x.index[invalid]:logs.append({'row_id':idx,'column':col,'before':x.loc[idx,col],
            'after':'<MISSING>','rule':'year_outside_1800_to_sale_year_plus_one'})
    save_table('ames_cleaning_events',pd.DataFrame(logs))
    train=x.index[x.yr_sold.astype(int)<2010];test=x.index[x.yr_sold.astype(int)==2010]
    split=pd.Series('train',index=x.index);split.loc[test]='test'
    pd.DataFrame({'row_id':x.index,'pid':frame.pid,'split':split,'sale_month':x.yr_sold+'-'+x.mo_sold.str.zfill(2)}).to_csv(ROOT/'data'/'ames_split.csv',index=False)
    x.assign(target=y).to_csv(ROOT/'data'/'ames.csv',index_label='row_id')
    clean.assign(target=y).to_csv(ROOT/'data'/'cleaned'/'ames.csv',index_label='row_id')
    fields=pd.DataFrame({'source_column':[c for c in original_columns if snake(c) in x.columns],
        'feature':x.columns,'type':['numeric' if c in AMES_NUMERIC else 'categorical' for c in x.columns]})
    fields.to_csv(ROOT/'data'/'ames_dictionary.csv',index=False,encoding='utf-8-sig')
    # Sample abnormal values are recorded, not silently guessed to be year 2007.
    anomalies=[e for e in logs if e['rule'].startswith('year_')]
    audit={'raw_rows':len(x),'raw_columns':len(frame.columns),'input_features':len(x.columns),
        'numeric_features':len(AMES_NUMERIC),'categorical_features':len(x.columns)-len(AMES_NUMERIC),
        'raw_marker_cells':int(raw_missing.sum().sum()),'raw_blank_cells':int(x.eq('').sum().sum()),
        'raw_na_tokens':int(x.eq('NA').sum().sum()),'documented_absence_cells':int((physical&raw_missing).sum().sum()),
        'remaining_missing_cells':int(clean.isna().sum().sum()),'rows_with_remaining_missing':int(clean.isna().any(axis=1).sum()),
        'invalid_year_cells':len(anomalies),'invalid_year_examples':anomalies,
        'missing_target_rows':int(y.isna().sum()),'duplicate_rows':int(frame.duplicated().sum()),
        'duplicate_pid':int(frame.pid.duplicated().sum()),'removed_rows':0,
        'n_train':len(train),'n_test':len(test),'split_policy':'2006–2009 train; 2010 held-out test',
        'zero_target_or_negative':int((y<=0).sum())}
    return x,y,train,test,audit


def load_adult():
    parts=[];stats=[];label_logs=[]
    for source,filename in [('train','adult.data'),('test','adult.test')]:
        f=pd.read_csv(RAW/filename,names=ADULT_COLUMNS,comment='|',dtype=str,keep_default_na=False)
        f.index=pd.Index(np.arange(1,len(f)+1)+(0 if source=='train' else 32561),name='row_id')
        for col in f:
            stats.append({'source':source,'column':col,'trimmed_cells':int(f[col].ne(f[col].str.strip()).sum())})
        f=normalize_strings(f)
        changed=f.income.str.endswith('.')
        for idx in f.index[changed]:label_logs.append({'row_id':idx,'column':'income','before':f.loc[idx,'income'],
            'after':f.loc[idx,'income'].rstrip('.'),'rule':'strip_test_label_period'})
        f.income=f.income.str.rstrip('.')
        f['source']=source;parts.append(f)
    combined=pd.concat(parts);features=[c for c in ADULT_COLUMNS if c!='income']
    x=combined[features];clean=clean_features(x,'adult')
    mapping={'<=50K':0,'>50K':1}
    if not combined.income.isin(mapping).all():raise ValueError('Unexpected income label')
    y=combined.income.map(mapping).astype(int)
    # Exact full-record duplicates may be redundant observations, not proof of the same person.
    fullsig=signature(combined[features+['income']])
    duplicate=combined.groupby('source',sort=False).apply(lambda g:g[features+['income']].duplicated(),include_groups=False)
    duplicate=duplicate.droplevel(0).reindex(combined.index).astype(bool)
    train=combined.index[combined.source.eq('train')&~duplicate]
    candidate=combined.index[combined.source.eq('test')&~duplicate]
    xsig=signature(x)
    overlap=xsig.loc[candidate].isin(set(xsig.loc[train]))
    test=candidate[~overlap]
    split=pd.Series('excluded',index=combined.index)
    reason=pd.Series('',index=combined.index)
    reason.loc[duplicate]='exact_duplicate_within_source'
    reason.loc[candidate[overlap]]='feature_match_to_training_record'
    split.loc[train]='train';split.loc[test]='test'
    pd.DataFrame({'row_id':x.index,'official_source':combined.source,'split':split,'reason':reason,'feature_hash':xsig}).to_csv(ROOT/'data'/'adult_split.csv',index=False)
    x.assign(target=y).to_csv(ROOT/'data'/'adult.csv',index_label='row_id')
    clean.assign(target=y).to_csv(ROOT/'data'/'cleaned'/'adult.csv',index_label='row_id')
    events=list(label_logs)
    for col in features:
        for idx in x.index[x[col].eq('?')]:events.append({'row_id':idx,'column':col,'before':'?',
            'after':'<MISSING>','rule':'question_mark_to_missing'})
    for idx in combined.index[split.eq('excluded')]:events.append({'row_id':idx,'column':'<ROW>',
        'before':combined.loc[idx,'source'],'after':'excluded','rule':reason.loc[idx]})
    save_table('adult_cleaning_events',pd.DataFrame(events));save_table('adult_whitespace_audit',pd.DataFrame(stats))
    missing=pd.DataFrame({'feature':features,'missing_all':clean.isna().sum().values,
        'missing_train':clean.loc[train].isna().sum().values,'missing_test':clean.loc[test].isna().sum().values})
    save_table('adult_missingness',missing)
    pd.DataFrame({'feature':features,'type':['numeric' if c in ADULT_NUMERIC else 'categorical' for c in features]}).to_csv(ROOT/'data'/'adult_dictionary.csv',index=False)
    conflicts=combined.assign(feature_hash=xsig).groupby('feature_hash').income.nunique()
    audit={'raw_rows':len(combined),'official_train_rows':32561,'official_test_rows':16281,'input_features':len(features),
        'numeric_features':len(ADULT_NUMERIC),'categorical_features':len(features)-len(ADULT_NUMERIC),
        'trimmed_cells':sum(row['trimmed_cells'] for row in stats),'test_labels_normalized':len(label_logs),
        'missing_cells':int(clean.isna().sum().sum()),'missing_by_feature':clean.isna().sum()[clean.isna().any()].to_dict(),
        'train_duplicate_rows':int(duplicate.loc[combined.source.eq('train')].sum()),
        'test_duplicate_rows':int(duplicate.loc[combined.source.eq('test')].sum()),
        'cross_split_overlap_removed':int(overlap.sum()),'removed_rows':int(split.eq('excluded').sum()),
        'n_train':len(train),'n_test':len(test),'train_complete_case_rows':int(clean.loc[train].notna().all(axis=1).sum()),
        'test_rows_with_missing':int(clean.loc[test].isna().any(axis=1).sum()),
        'conflicting_feature_profiles_all':int((conflicts>1).sum()),
        'positive_rate_train':float(y.loc[train].mean()),'positive_rate_test':float(y.loc[test].mean()),
        'split_policy':'Official train/test retained; remove exact within-source repeats and test feature matches to train.'}
    return x,y,train,test,audit


def main():
    results={}
    for name,loader in [('ames',load_ames),('adult',load_adult)]:
        x,y,tr,te,qa=loader();results[name]=qa
        print(name,json.dumps(qa,ensure_ascii=False,default=lambda x:int(x)),flush=True)
    (ROOT/'outputs'/'cleaning_audit.json').write_text(json.dumps(results,ensure_ascii=False,indent=2,default=lambda x:int(x)))
    return results

if __name__=='__main__':main()
