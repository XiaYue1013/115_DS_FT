"""Load original files, log every substantive cleaning decision and fix a product-grouped split."""
from __future__ import annotations
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from preprocessing import (LAPTOP_INPUTS,PHONE_INPUTS,CHIP_LINES,clean_features,clean_laptop,clean_phone,
 feature_lists,fold_text,snake)

ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'data'/'raw';TAB=ROOT/'outputs'/'tables';SEED=42


def save_table(name,frame,index=False):frame.to_csv(TAB/(name+'.csv'),index=index,encoding='utf-8-sig')


def product_key(company,name):
    """Product line key: accents folded, case-insensitive, configuration in brackets removed."""
    text=(fold_text(name) or '').lower()
    text=re.sub(r'\s*\(.*$','',text).strip()
    return f'{(fold_text(company) or "").lower()}|{text}'


def grouped_split(groups):
    tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=SEED).split(groups,groups=groups))
    split=pd.Series('train',index=groups.index);split.iloc[te]='test'
    return split


def canonical_cpu(v):
    t=fold_text(v)
    t=re.sub(r'Core M M(\d)',r'Core M m\1',t);t=t.replace('Atom X5','Atom x5')
    t=re.sub(r'(A\d+)-Series A\d+-',r'\1-Series ',t)
    return t


def canonical_gpu(v):
    t=fold_text(v);t=re.sub(r'GTX(\d)',r'GTX \1',t);t=re.sub(r'(GTX|GT) (9[234]0MX?)',r'\2',t)
    return t


def load_laptop():
    raw=pd.read_csv(RAW/'laptop_price.csv',dtype=str,keep_default_na=False,encoding='utf-8')
    original_columns=raw.columns.tolist();raw.columns=[snake(c) for c in raw.columns]
    raw.index=pd.Index(raw.laptop_id.astype(int),name='row_id')
    y_all=raw.price_euros.astype(float)
    events=[]
    def log(idx,col,before,after,rule):events.append({'row_id':int(idx),'column':col,'before':before,'after':after,'rule':rule})
    # 1) Scraped repeats: every field except the ID identical (including price) -> keep the first listing.
    dup=raw.drop(columns='laptop_id').duplicated(keep='first')
    first={}
    key=raw.drop(columns='laptop_id').astype(str).agg('|'.join,axis=1)
    for idx in raw.index:
        k=key.loc[idx]
        if dup.loc[idx]:log(idx,'<ROW>',f'duplicate of row_id {first[k]}','removed','exact_duplicate_listing')
        else:first.setdefault(k,idx)
    data=raw.loc[~dup]
    # 2) Name variants that the full policy merges; unit strings are summarised in parse_audit below.
    for idx,v in data.cpu.items():
        c=canonical_cpu(v)
        if c!=v:log(idx,'cpu',v,c,'cpu_name_variant')
    for idx,v in data.gpu.items():
        c=canonical_gpu(v)
        if c!=v:
            rule='gpu_escaped_unicode' if '<U+039C>' in v else ('gpu_mislabelled_gtx' if re.search(r'GTX? 9[234]0MX?\b',v) else 'gpu_name_variant')
            log(idx,'gpu',v,c,rule)
    for idx,v in data.opsys.items():
        if v=='Mac OS X':log(idx,'opsys',v,'macOS','os_label_merge')
    for idx,v in data['product'].items():
        if fold_text(v)!=v:log(idx,'product',v,fold_text(v),'product_accent_variant')
    x=data[LAPTOP_INPUTS];y=y_all.loc[data.index]
    cleaned=clean_laptop(x)
    parse=[]
    for col,targets in [('ram',['ram_gb']),('weight',['weight_kg']),('memory',['ssd_gb','hdd_gb','flash_gb','hybrid_gb']),
            ('screenresolution',['res_width','res_height','ips','touchscreen','ppi']),('cpu',['cpu_family','cpu_tier','cpu_ghz','cpu_high_power']),
            ('gpu',['gpu_brand','gpu_class']),('opsys',['os_family'])]:
        parse.append({'source_column':col,'raw_unique_strings':int(x[col].nunique()),'cells_parsed':int(cleaned[targets].notna().all(axis=1).sum()),
            'parse_failures':int(cleaned[targets].isna().any(axis=1).sum()),'derived_features':', '.join(targets),
            'parsed_unique_values':int(cleaned[targets].drop_duplicates().shape[0])})
    save_table('laptop_parse_audit',pd.DataFrame(parse))
    save_table('laptop_cleaning_events',pd.DataFrame(events))
    groups=pd.Series([product_key(c,p) for c,p in zip(data.company,data['product'])],index=data.index,name='group')
    split=grouped_split(groups)
    tr=split.index[split.eq('train')];te=split.index[split.eq('test')]
    status=pd.Series('removed_duplicate',index=raw.index);status.loc[data.index]=split
    pd.DataFrame({'row_id':raw.index,'product':raw['product'],'group':[product_key(c,p) for c,p in zip(raw.company,raw['product'])],
        'split':status}).to_csv(ROOT/'data'/'laptop_split.csv',index=False)
    data[['product']+LAPTOP_INPUTS].assign(target=y).to_csv(ROOT/'data'/'laptop.csv',index_label='row_id')
    clean_features(x,'laptop').assign(product=data['product'],target=y).to_csv(ROOT/'data'/'cleaned'/'laptop.csv',index_label='row_id')
    num,cat=feature_lists('laptop')
    names=dict(zip([snake(c) for c in original_columns],original_columns))
    pd.DataFrame({'raw_column':[names[c] for c in LAPTOP_INPUTS],'model_input':LAPTOP_INPUTS}).to_csv(ROOT/'data'/'laptop_dictionary.csv',index=False,encoding='utf-8-sig')
    ev=pd.DataFrame(events)
    audit={'raw_rows':len(raw),'raw_columns':len(raw.columns),'input_columns':len(LAPTOP_INPUTS),
        'numeric_features':len(num),'categorical_features':len(cat),'currency':'EUR',
        'raw_missing_cells':int(raw.eq('').sum().sum()),'unit_string_cells':int(len(raw)*3),
        'duplicate_rows_removed':int(dup.sum()),'rows_after_dedup':len(data),
        'same_spec_different_price_rows':int(data.drop(columns=['laptop_id','price_euros']).duplicated().sum()),
        'name_variant_events':int(ev.rule.isin(['cpu_name_variant','gpu_name_variant','gpu_escaped_unicode','gpu_mislabelled_gtx','os_label_merge','product_accent_variant']).sum()),
        'event_counts':ev.rule.value_counts().to_dict(),
        'parse_failures':int(sum(p['parse_failures'] for p in parse)),
        'laptop_id_max':int(raw.index.max()),'laptop_id_gaps':int(raw.index.max()-len(raw)),
        'product_groups':int(groups.nunique()),'n_train':len(tr),'n_test':len(te),
        'train_groups':int(groups.loc[tr].nunique()),'test_groups':int(groups.loc[te].nunique()),
        'price_min':float(y.min()),'price_median':float(y.median()),'price_max':float(y.max()),
        'split_policy':'Exact duplicate listings removed; 80/20 GroupShuffleSplit by brand + product line (seed 42).'}
    return x,y,groups,tr,te,audit,(data.company+' '+data['product'].map(fold_text)).rename('name')


def load_phone():
    raw=pd.read_csv(RAW/'smartphones.csv',dtype=str,keep_default_na=False,encoding='utf-8-sig')
    raw.columns=[snake(c) for c in raw.columns]
    raw.index=pd.Index(np.arange(1,len(raw)+1),name='row_id')
    x=raw[PHONE_INPUTS];y=raw.price.astype(float)
    cleaned,raw_fc=clean_phone(x);events=[]
    def log(idx,col,before,after,rule):events.append({'row_id':int(idx),'column':col,'before':before,'after':after,'rule':rule})
    for idx in raw.index:
        fc=x.loc[idx,'fast_charging'].strip()
        if fc=='':
            if x.loc[idx,'fast_charging_available']=='0':log(idx,'fast_charging','','0','no_fast_charging_means_0W')
            else:log(idx,'fast_charging','','<MISSING>','fast_charging_wattage_unknown')
        h,w=x.loc[idx,'resolution_height'],x.loc[idx,'resolution_width']
        if h and w and float(w)>float(h):log(idx,'resolution_height/width',f'{h}x{w}',f'{w}x{h}','portrait_resolution_swapped')
        p=x.loc[idx,'processor_brand'].strip().lower()
        if p=='':log(idx,'processor_brand','','<MISSING>','processor_unknown')
        elif CHIP_LINES[p]!=p and p not in {'bionic','google','mediatek'}:log(idx,'processor_brand',p,CHIP_LINES[p],'chip_line_merge')
        for col in ['os','num_cores','processor_speed','battery_capacity','primary_camera_front']:
            if x.loc[idx,col].strip()=='':log(idx,col,'','<MISSING>','blank_to_missing')
    save_table('phone_cleaning_events',pd.DataFrame(events))
    generic=clean_features(x,'phone','generic');full=clean_features(x,'phone','full')
    gnum,_=feature_lists('phone','generic');num,cat=feature_lists('phone','full')
    missing=pd.DataFrame({'raw_column':PHONE_INPUTS,'raw_blank_cells':[int(x[c].str.strip().eq('').sum()) for c in PHONE_INPUTS]})
    after=full.isna().sum();before=generic.isna().sum()
    mapping={'fast_charging':'fast_charging_w','processor_brand':'chip_line','os':'os','num_cores':'num_cores','processor_speed':'processor_speed',
        'battery_capacity':'battery_mah','primary_camera_front':'front_mp'}
    missing['generic_missing']=[int(before.get({'processor_brand':'processor_raw','os':'os_raw'}.get(c,mapping.get(c,'')),0)) for c in PHONE_INPUTS]
    missing['semantic_missing']=[int(after.get(mapping.get(c,''),0)) for c in PHONE_INPUTS]
    save_table('phone_missingness',missing.sort_values('raw_blank_cells',ascending=False))
    groups=pd.Series([product_key(b,m) for b,m in zip(raw.brand_name,raw.model)],index=raw.index,name='group')
    split=grouped_split(groups);tr=split.index[split.eq('train')];te=split.index[split.eq('test')]
    pd.DataFrame({'row_id':raw.index,'model':raw.model,'group':groups,'split':split}).to_csv(ROOT/'data'/'phone_split.csv',index=False)
    raw[['model']+PHONE_INPUTS].assign(target=y).to_csv(ROOT/'data'/'phone.csv',index_label='row_id')
    full.assign(model=raw.model,target=y).to_csv(ROOT/'data'/'cleaned'/'phone.csv',index_label='row_id')
    pd.DataFrame({'model_input':PHONE_INPUTS}).to_csv(ROOT/'data'/'phone_dictionary.csv',index=False)
    ev=pd.DataFrame(events)
    audit={'raw_rows':len(raw),'raw_columns':len(raw.columns),'input_columns':len(PHONE_INPUTS),
        'numeric_features':len(num),'categorical_features':len(cat),'currency':'INR',
        'raw_blank_cells':int(x.apply(lambda s:s.str.strip().eq('')).sum().sum()),
        'excluded_columns':{'model':'product name; used only for grouping and labels','price':'target',
            'avg_rating':f"user rating, not a hardware spec ({int(raw.avg_rating.eq('').sum())} blanks)"},
        'fast_charging_zero_w':int((ev.rule=='no_fast_charging_means_0W').sum()),
        'fast_charging_unknown':int((ev.rule=='fast_charging_wattage_unknown').sum()),
        'resolution_swapped_rows':int((ev.rule=='portrait_resolution_swapped').sum()),
        'chip_line_merges':int((ev.rule=='chip_line_merge').sum()),'processor_unknown':int((ev.rule=='processor_unknown').sum()),
        'generic_missing_cells':int(generic.isna().sum().sum()),'semantic_missing_cells':int(full.isna().sum().sum()),
        'event_counts':ev.rule.value_counts().to_dict(),
        'duplicate_rows':int(raw.duplicated().sum()),'same_spec_different_name_rows':int(raw.drop(columns='model').duplicated().sum()),
        'product_groups':int(groups.nunique()),'n_train':len(tr),'n_test':len(te),
        'train_groups':int(groups.loc[tr].nunique()),'test_groups':int(groups.loc[te].nunique()),
        'price_min':float(y.min()),'price_median':float(y.median()),'price_max':float(y.max()),
        'split_policy':'80/20 GroupShuffleSplit by brand + base model name (storage/RAM variants stay together, seed 42).'}
    return x,y,groups,tr,te,audit,raw.model


LOADERS={'laptop':load_laptop,'phone':load_phone}


def main():
    for folder in [TAB,ROOT/'data'/'cleaned']:folder.mkdir(parents=True,exist_ok=True)
    out={}
    for name,loader in LOADERS.items():
        *_,audit,_names=loader();out[name]=audit
        print(name,json.dumps(audit,ensure_ascii=False,default=int),flush=True)
    return out

if __name__=='__main__':main()
