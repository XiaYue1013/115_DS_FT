"""Deterministic spec-string parsing rules and train-only learned transformations.

Everything in clean_features() is a fixed, per-row rule (unit parsing, documented semantics,
name normalization). Medians, scaling and one-hot vocabularies are learned inside each
training fold by make_preprocessor().
"""
from __future__ import annotations
import re
import unicodedata
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

LAPTOP_INPUTS=['company','typename','inches','screenresolution','cpu','ram','memory','gpu','opsys','weight']
PHONE_INPUTS=['brand_name','5g_or_not','processor_brand','num_cores','processor_speed','battery_capacity',
 'fast_charging_available','fast_charging','ram_capacity','internal_memory','screen_size','refresh_rate',
 'num_rear_cameras','os','primary_camera_rear','primary_camera_front','extended_memory_available',
 'resolution_height','resolution_width']
BRAND={'laptop':'company','phone':'brand_name'}

# Feature sets produced by each cleaning policy: (numeric, categorical). Brand is always the first categorical.
LAPTOP_UNITS=['inches','ram_gb','weight_kg','ssd_gb','hdd_gb','flash_gb','hybrid_gb','res_width','res_height',
 'ppi','ips','touchscreen','cpu_ghz']
FEATURES={
 'laptop':{
  'raw':(['inches'],['company','typename','screenresolution','cpu','ram','memory','gpu','opsys','weight']),
  'units':(LAPTOP_UNITS,['company','typename','cpu_text','gpu_text','opsys_text']),
  'full':(LAPTOP_UNITS+['cpu_tier','cpu_high_power'],['company','typename','cpu_family','gpu_brand','gpu_class','os_family']),
 },
 'phone':{
  'generic':(['is_5g','num_cores','processor_speed','battery_mah','fast_charging_available','fast_charging_w',
    'ram_gb','storage_gb','screen_in','refresh_hz','rear_cameras','rear_mp','front_mp','expandable',
    'res_height_raw','res_width_raw','ppi'],['brand','processor_raw','os_raw']),
  'full':(['is_5g','num_cores','processor_speed','battery_mah','fast_charging_available','fast_charging_w',
    'ram_gb','storage_gb','screen_in','refresh_hz','rear_cameras','rear_mp','front_mp','expandable',
    'res_long','res_short','ppi'],['brand','chip_line','os']),
 }}
DEFAULT_POLICY={'laptop':'full','phone':'full'}
# Human-readable ordinal class of the processor family, fixed before modelling (not learned from prices).
CPU_TIERS=[('xeon','Intel Xeon',6),('core i7','Intel Core i7',5),('core i5','Intel Core i5',4),
 ('core i3','Intel Core i3',3),('core m','Intel Core M',3),('pentium','Intel Pentium',2),('celeron','Intel Celeron',1),
 ('atom','Intel Atom',1),('ryzen','AMD Ryzen',4),('amd fx','AMD FX',3),('a12-series','AMD A10/A12',3),
 ('a10-series','AMD A10/A12',3),('a9-series','AMD A6-A9',2),('a8-series','AMD A6-A9',2),('a6-series','AMD A6-A9',2),
 ('a4-series','AMD A4/E',1),('e-series','AMD A4/E',1),('samsung cortex','ARM (Samsung)',1)]
CHIP_LINES={'snapdragon':'snapdragon','helio':'helio','dimensity':'dimensity','mediatek':'mediatek_other',
 'exynos':'exynos','bionic':'apple_a','fusion':'apple_a','google':'google_tensor','kirin':'kirin',
 'unisoc':'unisoc','tiger':'unisoc','spreadtrum':'unisoc','sc9863a':'unisoc'}


def snake(name):
    return re.sub(r'[^a-z0-9]+','_',str(name).strip().lower()).strip('_')


def fold_text(value):
    """Collapse whitespace, repair the escaped Greek MU in 'GTX 960<U+039C>', fold accents."""
    if not isinstance(value,str):return value
    # The laptop file contains the literal escape text "<U+039C>" (Greek capital MU) in place of the letter M.
    text=re.sub(r'<U\+039C>','M',value,flags=re.I)
    text=unicodedata.normalize('NFKD',text).encode('ascii','ignore').decode('ascii')
    return re.sub(r'\s+',' ',text).strip()


def to_number(series):
    out=pd.to_numeric(series.astype(str).str.strip().replace({'':np.nan}),errors='coerce').astype(float)
    return out.where(np.isfinite(out))


def parse_unit(series,unit):
    """'8GB' -> 8.0 ; '1.37kg' -> 1.37. Anything else becomes missing (and is counted in the audit)."""
    pattern=re.compile(r'^\s*(\d+(?:\.\d+)?)\s*'+unit+r'\s*$',re.I)
    return series.map(lambda v:float(pattern.match(v).group(1)) if isinstance(v,str) and pattern.match(v) else np.nan)


def parse_memory(value):
    """'128GB SSD +  1TB HDD' -> {'ssd':128,'hdd':1000,...}; TB counted as 1000 GB (vendor convention)."""
    out={'ssd':0.,'hdd':0.,'flash':0.,'hybrid':0.}
    if not isinstance(value,str) or not value.strip():return {k:np.nan for k in out}
    for part in fold_text(value).split('+'):
        m=re.match(r'^\s*(\d+(?:\.\d+)?)\s*(GB|TB)\s+(SSD|HDD|Flash Storage|Hybrid)\s*$',part,re.I)
        if not m:return {k:np.nan for k in out}
        size=float(m.group(1))*(1000 if m.group(2).upper()=='TB' else 1)
        key={'ssd':'ssd','hdd':'hdd','flash storage':'flash','hybrid':'hybrid'}[m.group(3).lower()]
        out[key]+=size
    return out


def parse_cpu(value):
    text=fold_text(value) or '';low=text.lower()
    ghz=re.search(r'(\d+(?:\.\d+)?)\s*GHz',text,re.I)
    family,tier='Other',np.nan
    for key,name,level in CPU_TIERS:
        if key in low:family,tier=name,level;break
    high=1. if re.search(r'\d{4}H[QK]?\b',text) else 0.
    return {'cpu_family':family,'cpu_tier':tier,'cpu_ghz':float(ghz.group(1)) if ghz else np.nan,'cpu_high_power':high,
        'cpu_text':re.sub(r'\s*\d+(?:\.\d+)?GHz$','',str(value).strip())}


def parse_gpu(value,cpu_family):
    text=fold_text(value) or '';low=text.lower()
    low=re.sub(r'gtx(\d)',r'gtx \1',low)
    # 930MX/940MX are entry GeForce parts; the source mislabels a few as "GTX"/"GT".
    low=re.sub(r'(gtx|gt) (9[234]0mx?)',r'\2',low)
    brand=text.split(' ')[0] if text else 'Unknown'
    if brand=='Intel' or brand=='ARM':cls='integrated'
    elif re.search(r'quadro|firepro',low):cls='workstation'
    elif re.search(r'gtx (1070|1080|980)',low):cls='gaming_high'
    elif re.search(r'gtx|rx 5[5-8]0',low):cls='gaming_mid'
    # AMD A-series/E-series APUs report their on-die Radeon R2–R7 without an "M" mobile part number.
    elif brand=='AMD' and cpu_family.startswith('AMD A') and re.search(r'\br[2-7]\b(?! m)',low):cls='integrated'
    else:cls='discrete_entry'
    return {'gpu_brand':brand,'gpu_class':cls,'gpu_text':str(value)}


def os_family(value):
    text=fold_text(value) or ''
    if text in {'macOS','Mac OS X'}:return 'macOS'
    if text.startswith('Windows'):return 'Windows'
    return text or np.nan


def clean_laptop(frame):
    x=frame.copy()
    out=pd.DataFrame(index=x.index)
    for col in ['company','typename','screenresolution','cpu','ram','memory','gpu','opsys','weight']:
        out[col]=x[col].map(lambda v:v if isinstance(v,str) and v.strip() else np.nan)
    out['company']=out.company.map(fold_text);out['typename']=out.typename.map(fold_text)
    out['inches']=to_number(x.inches);out.loc[~out.inches.between(7,20),'inches']=np.nan
    out['ram_gb']=parse_unit(x.ram,'GB');out['weight_kg']=parse_unit(x.weight,'kg')
    out.loc[~out.weight_kg.between(.3,6),'weight_kg']=np.nan
    memory=pd.DataFrame([parse_memory(v) for v in x.memory],index=x.index)
    for key in ['ssd','hdd','flash','hybrid']:out[key+'_gb']=memory[key]
    res=x.screenresolution.astype(str).str.extract(r'(\d{3,4})x(\d{3,4})').astype(float)
    out['res_width']=res[0];out['res_height']=res[1]
    out['ips']=x.screenresolution.astype(str).str.contains('IPS').astype(float)
    out['touchscreen']=x.screenresolution.astype(str).str.contains('Touchscreen').astype(float)
    out['ppi']=np.sqrt(out.res_width**2+out.res_height**2)/out.inches
    cpu=pd.DataFrame([parse_cpu(v) for v in x.cpu],index=x.index)
    for col in cpu:out[col]=cpu[col]
    gpu=pd.DataFrame([parse_gpu(v,f) for v,f in zip(x.gpu,cpu.cpu_family)],index=x.index)
    for col in gpu:out[col]=gpu[col]
    out['os_family']=x.opsys.map(os_family);out['opsys_text']=x.opsys.map(fold_text)
    return out


def clean_phone(frame):
    x=frame.copy();out=pd.DataFrame(index=x.index)
    out['brand']=x.brand_name.str.strip().str.lower()
    out['is_5g']=to_number(x['5g_or_not']);out['num_cores']=to_number(x.num_cores)
    out['processor_speed']=to_number(x.processor_speed);out.loc[~out.processor_speed.between(.5,4.5),'processor_speed']=np.nan
    out['battery_mah']=to_number(x.battery_capacity)
    out['fast_charging_available']=to_number(x.fast_charging_available)
    raw_fc=to_number(x.fast_charging)
    out['fast_charging_w']=raw_fc
    out['ram_gb']=to_number(x.ram_capacity);out['storage_gb']=to_number(x.internal_memory)
    out['screen_in']=to_number(x.screen_size);out['refresh_hz']=to_number(x.refresh_rate)
    out['rear_cameras']=to_number(x.num_rear_cameras);out['rear_mp']=to_number(x.primary_camera_rear)
    out['front_mp']=to_number(x.primary_camera_front);out['expandable']=to_number(x.extended_memory_available)
    h=to_number(x.resolution_height);w=to_number(x.resolution_width)
    out['res_height_raw']=h;out['res_width_raw']=w
    out['res_long']=np.fmax(h,w);out['res_short']=np.fmin(h,w)
    out['ppi']=np.sqrt(h**2+w**2)/out.screen_in
    out['processor_raw']=x.processor_brand.map(lambda v:v.strip().lower() if isinstance(v,str) and v.strip() else np.nan)
    out['chip_line']=out.processor_raw.map(lambda v:CHIP_LINES.get(v,np.nan) if isinstance(v,str) else np.nan)
    out['os_raw']=x.os.map(lambda v:v.strip().lower() if isinstance(v,str) and v.strip() else np.nan)
    out['os']=out.os_raw
    return out,raw_fc


def clean_features(frame,topic,policy=None):
    """Return the model feature frame for one cleaning policy; only fixed per-row rules are used."""
    policy=policy or DEFAULT_POLICY[topic]
    if topic=='laptop':
        out=clean_laptop(frame)
    else:
        out,raw_fc=clean_phone(frame)
        if policy=='full':
            # Blank fast-charging wattage on a phone the source marks as having NO fast charging means 0 W extra,
            # not an unknown value. Blank where fast charging IS available stays unknown.
            out.loc[raw_fc.isna()&out.fast_charging_available.eq(0),'fast_charging_w']=0.
    num,cat=FEATURES[topic][policy]
    result=out[num+cat].copy()
    for col in num:result[col]=result[col].astype(float)
    for col in cat:result[col]=result[col].map(lambda v:str(v) if isinstance(v,str) or pd.notna(v) else np.nan).astype(object)
    return result


class SpecCleaner(TransformerMixin,BaseEstimator):
    def __init__(self,topic='laptop',policy=None,include_brand=True):
        self.topic=topic;self.policy=policy;self.include_brand=include_brand
    def fit(self,x,y=None):
        self.feature_names_in_=np.asarray(x.columns,dtype=object);self.n_features_in_=len(x.columns);return self
    def transform(self,x):
        out=clean_features(x.loc[:,self.feature_names_in_],self.topic,self.policy)
        return out if self.include_brand else out.drop(columns=[out.columns[len(feature_lists(self.topic,self.policy)[0])]])
    def get_feature_names_out(self,input_features=None):
        num,cat=feature_lists(self.topic,self.policy,self.include_brand);return np.asarray(num+cat,dtype=object)


def feature_lists(topic,policy=None,include_brand=True):
    num,cat=FEATURES[topic][policy or DEFAULT_POLICY[topic]]
    return list(num),list(cat if include_brand else cat[1:])


def make_preprocessor(topic,policy=None,include_brand=True,scale=True):
    num,cat=feature_lists(topic,policy,include_brand)
    numbers=Pipeline([('imputer',SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)),
        ('scaler',StandardScaler() if scale else 'passthrough')])
    cats=Pipeline([('imputer',SimpleImputer(strategy='constant',fill_value='Unknown',keep_empty_features=True)),
        ('onehot',OneHotEncoder(handle_unknown='ignore',sparse_output=False,dtype=np.float64))])
    columns=ColumnTransformer([('numeric',numbers,num),('categorical',cats,cat)],remainder='drop',sparse_threshold=0)
    return Pipeline([('cleaner',SpecCleaner(topic,policy,include_brand)),('columns',columns)])
