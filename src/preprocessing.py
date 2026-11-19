"""Deterministic, documented cleaning and train-only learned transformations."""
from __future__ import annotations
import re
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

AMES_NUMERIC=['lot_frontage','lot_area','overall_qual','overall_cond','year_built','year_remod_add',
 'mas_vnr_area','bsmtfin_sf_1','bsmtfin_sf_2','bsmt_unf_sf','total_bsmt_sf','1st_flr_sf','2nd_flr_sf',
 'low_qual_fin_sf','gr_liv_area','bsmt_full_bath','bsmt_half_bath','full_bath','half_bath','bedroom_abvgr',
 'kitchen_abvgr','totrms_abvgrd','fireplaces','garage_yr_blt','garage_cars','garage_area','wood_deck_sf',
 'open_porch_sf','enclosed_porch','3ssn_porch','screen_porch','pool_area','misc_val','yr_sold']
ADULT_COLUMNS=['age','workclass','fnlwgt','education','education_num','marital_status','occupation',
 'relationship','race','sex','capital_gain','capital_loss','hours_per_week','native_country','income']
ADULT_NUMERIC=['age','fnlwgt','education_num','capital_gain','capital_loss','hours_per_week']
AREA_COLUMNS=['lot_frontage','lot_area','mas_vnr_area','bsmtfin_sf_1','bsmtfin_sf_2','bsmt_unf_sf',
 'total_bsmt_sf','1st_flr_sf','2nd_flr_sf','low_qual_fin_sf','gr_liv_area','garage_area','wood_deck_sf',
 'open_porch_sf','enclosed_porch','3ssn_porch','screen_porch','pool_area','misc_val']


def snake(name):
    return re.sub(r'[^a-z0-9]+','_',name.strip().lower()).strip('_')


def normalize_strings(frame):
    x=frame.copy()
    for col in x.columns:
        if pd.api.types.is_object_dtype(x[col]) or pd.api.types.is_string_dtype(x[col]):
            x[col]=x[col].map(lambda v:v.strip() if isinstance(v,str) else v)
    return x


def clean_features(frame,topic,semantic=True,literal_missing=False):
    """Only per-row/source-defined rules; no means, modes or quantiles learned here."""
    x=normalize_strings(frame)
    num=AMES_NUMERIC if topic=='ames' else ADULT_NUMERIC
    cat=[c for c in x.columns if c not in num]
    for col in num:
        x[col]=pd.to_numeric(x[col].replace({'':np.nan,'?':np.nan,'NA':np.nan}),errors='coerce').astype(float)
        x.loc[~np.isfinite(x[col]),col]=np.nan
    for col in cat:
        x[col]=x[col].astype(object)
        if not literal_missing:
            x[col]=x[col].replace({'':np.nan,'?':np.nan,'NA':np.nan})
    if topic=='ames' and semantic:
        # NA is a documented absence level only when matching a physical zero where available.
        for col,label in [('alley','No_Alley'),('fence','No_Fence'),('misc_feature','No_Misc_Feature')]:
            token=frame[col].astype(str).str.strip().eq('NA')
            x.loc[token,col]=label
        groups=[(['bsmt_qual','bsmt_cond','bsmt_exposure','bsmtfin_type_1','bsmtfin_type_2'],
                 x.total_bsmt_sf.eq(0),'No_Basement'),
                (['garage_type','garage_finish','garage_qual','garage_cond'],
                 x.garage_area.eq(0)&x.garage_cars.eq(0),'No_Garage'),
                (['fireplace_qu'],x.fireplaces.eq(0),'No_Fireplace'),
                (['pool_qc'],x.pool_area.eq(0),'No_Pool')]
        for cols,absent,label in groups:
            for col in cols:
                token=frame[col].astype(str).str.strip().eq('NA')
                x.loc[token&absent,col]=label
        # A sale may precede completion by one year. 2207 in a 2007 transaction is invalid.
        for col in ['year_built','year_remod_add','garage_yr_blt']:
            invalid=x[col].notna()&((x[col]<1800)|(x[col]>x.yr_sold+1))
            x.loc[invalid,col]=np.nan
        # Literal "None" in Mas Vnr Type is a valid category, not a pandas missing sentinel.
        x['mas_vnr_type']=x.mas_vnr_type.replace({'None':'No_Veneer'})
    if topic=='adult':
        limits={'age':(17,100),'fnlwgt':(1,np.inf),'education_num':(1,16),
            'capital_gain':(0,np.inf),'capital_loss':(0,np.inf),'hours_per_week':(1,99)}
        for col,(low,high) in limits.items():x.loc[~x[col].between(low,high),col]=np.nan
    for col in cat:
        if topic=='ames' and col in ['ms_subclass','mo_sold']:
            values=pd.to_numeric(x[col],errors='coerce')
            x[col]=values.map(lambda v:str(int(v)) if pd.notna(v) else np.nan)
        else:
            x[col]=x[col].map(lambda v:str(v) if pd.notna(v) else np.nan)
        x[col]=x[col].where(x[col].notna(),np.nan).astype(object)
    return x


class SchemaCleaner(TransformerMixin,BaseEstimator):
    def __init__(self,topic='ames',semantic=True):self.topic=topic;self.semantic=semantic
    def fit(self,x,y=None):
        self.feature_names_in_=np.asarray(x.columns,dtype=object);self.n_features_in_=len(x.columns);return self
    def transform(self,x):
        return clean_features(x.loc[:,self.feature_names_in_],self.topic,self.semantic)
    def get_feature_names_out(self,input_features=None):return self.feature_names_in_


class NumericTransform(TransformerMixin,BaseEstimator):
    """Optional 1/99% clipping, fitted only within the current training fold."""
    def __init__(self,topic='ames',clip=False,log_skew=False):self.topic=topic;self.clip=clip;self.log_skew=log_skew
    def _log(self,x):
        z=x.copy()
        if self.log_skew and self.topic=='adult':
            for col in ['fnlwgt','capital_gain','capital_loss']:z[col]=np.log1p(z[col])
        return z
    def fit(self,x,y=None):
        self.feature_names_in_=np.asarray(x.columns,dtype=object)
        z=self._log(x)
        self.lower_=pd.Series(-np.inf,index=x.columns);self.upper_=pd.Series(np.inf,index=x.columns)
        if self.clip:
            cols=[c for c in AREA_COLUMNS if c in x]
            self.lower_.loc[cols]=z[cols].quantile(.01)
            self.upper_.loc[cols]=z[cols].quantile(.99)
        self.n_samples_seen_=len(x)
        return self
    def transform(self,x):return self._log(x).clip(lower=self.lower_,upper=self.upper_,axis=1)
    def get_feature_names_out(self,input_features=None):return self.feature_names_in_


def make_preprocessor(topic,columns,semantic=True,clip=False,scale=True,log_skew=True,cat_strategy='constant'):
    numeric=AMES_NUMERIC if topic=='ames' else ADULT_NUMERIC
    categorical=[c for c in columns if c not in numeric]
    numbers=Pipeline([('transform',NumericTransform(topic,clip,log_skew)),
        ('imputer',SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)),
        ('scaler',StandardScaler() if scale else 'passthrough')])
    cats=Pipeline([('imputer',SimpleImputer(strategy=cat_strategy,fill_value='Unknown',keep_empty_features=True)),
        ('onehot',OneHotEncoder(handle_unknown='ignore',sparse_output=False,dtype=np.float64))])
    columns_transformer=ColumnTransformer([('numeric',numbers,numeric),('categorical',cats,categorical)],
        remainder='drop',sparse_threshold=0)
    return Pipeline([('cleaner',SchemaCleaner(topic,semantic)),('columns',columns_transformer)])


class CompleteCaseClassifier(ClassifierMixin,BaseEstimator):
    """Ablation: drop incomplete TRAINING rows; validation/test denominators stay unchanged."""
    def __init__(self,estimator):self.estimator=estimator
    def fit(self,x,y):
        cleaned=clean_features(x,'adult')
        mask=cleaned.notna().all(axis=1).to_numpy()
        self.estimator_=clone(self.estimator).fit(x.loc[mask],np.asarray(y)[mask])
        self.classes_=self.estimator_.classes_;self.n_features_in_=x.shape[1]
        self.feature_names_in_=np.asarray(x.columns);self.n_fit_rows_=int(mask.sum())
        return self
    def predict(self,x):return self.estimator_.predict(x)
    def predict_proba(self,x):return self.estimator_.predict_proba(x)
