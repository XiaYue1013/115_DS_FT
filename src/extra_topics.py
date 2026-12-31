"""Topics 3-5: bike rental demand (regression), purchase intention (KNN) and wholesale segments (K-means)."""
from __future__ import annotations
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache'/'matplotlib'))
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier,DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.metrics import (ConfusionMatrixDisplay,adjusted_rand_score,average_precision_score,confusion_matrix,f1_score,
 mean_absolute_error,precision_score,r2_score,recall_score,roc_auc_score,root_mean_squared_error,silhouette_score)
from sklearn.model_selection import GridSearchCV,GroupKFold,GroupShuffleSplit,StratifiedKFold,train_test_split
from sklearn.neighbors import KNeighborsClassifier,KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer,OneHotEncoder,StandardScaler
from threadpoolctl import threadpool_limits

RAW=ROOT/'data'/'raw';OUT=ROOT/'outputs';FIG=OUT/'figures';TAB=OUT/'tables';SEED=42
TEAL='#008D86';ORANGE='#E69A3A';BLUE='#4876B8';RED='#C8553D'
BIKE_NUM=['yr','mnth','hr','holiday','weekday','workingday','weathersit','temp','hum','windspeed']
BIKE_CAT=['season','mnth','hr','weekday','weathersit']
SHOP_CAT=['Month','OperatingSystems','Browser','Region','TrafficType','VisitorType','Weekend']
SPEND=['Fresh','Milk','Grocery','Frozen','Detergents_Paper','Delicassen']


def save_fig(fig,name):
    fig.tight_layout()
    for ext in ('png','svg'):fig.savefig(FIG/f'{name}.{ext}',dpi=160)
    plt.close(fig)


def corr_fig(frame,name,title):
    c=frame.corr();fig,ax=plt.subplots(figsize=(8.6,6.4));im=ax.imshow(c,cmap='RdBu_r',vmin=-1,vmax=1)
    ax.set_xticks(range(len(c)),c.columns,rotation=55,ha='right');ax.set_yticks(range(len(c)),c.columns)
    for i in range(len(c)):
        for j in range(len(c)):ax.text(j,i,f'{c.iat[i,j]:.2f}',ha='center',va='center',fontsize=7,color='white' if abs(c.iat[i,j])>.6 else '#182B40')
    ax.set_title(title);fig.colorbar(im,ax=ax,shrink=.8);save_fig(fig,name)


def scaling_rows(frame,cols):
    z=StandardScaler().fit_transform(frame[cols])
    return [[c,float(frame[c].mean()),float(frame[c].std(ddof=0)),float(abs(z[:,i].mean())),float(z[:,i].std())] for i,c in enumerate(cols)]


def make_pre(num,cat,scale=True):
    steps=[('impute',SimpleImputer(strategy='median'))]+([('scale',StandardScaler())] if scale else [])
    return ColumnTransformer([('num',Pipeline(steps),num),('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cat)])


def load_bike():
    raw=pd.read_csv(RAW/'bike_hour.csv');x=raw.copy()
    zero=int((x.hum==0).sum());x.loc[x.hum==0,'hum']=np.nan
    audit={'rows':len(raw),'columns':raw.shape[1],'days':int(raw.dteday.nunique()),
     'missing_hours':int(raw.dteday.nunique()*24-len(raw)),'zero_humidity':zero,
     'leak_rows':int((raw.casual+raw.registered==raw.cnt).sum())}
    return x,audit


def bike():
    x,audit=load_bike();y=x.cnt.to_numpy();groups=x.dteday
    tr,te=next(GroupShuffleSplit(1,test_size=.2,random_state=SEED).split(x,y,groups))
    num=['yr','holiday','workingday','temp','hum','windspeed'];X=x[BIKE_NUM+['season']]
    models={'平均值基準':(DummyRegressor(),{}),'Ridge 迴歸':(Ridge(),{'model__alpha':[.1,1,10]}),
     'KNN 迴歸':(KNeighborsRegressor(),{'model__n_neighbors':[5,10,20],'model__weights':['uniform','distance']}),
     '隨機森林':(RandomForestRegressor(n_estimators=120,random_state=SEED,n_jobs=1),{'model__min_samples_leaf':[2,5]})}
    rows=[];fitted={}
    for name,(m,grid) in models.items():
        s=GridSearchCV(Pipeline([('pre',make_pre(num,BIKE_CAT)),('model',m)]),grid,cv=GroupKFold(5),
          scoring='neg_root_mean_squared_error').fit(X.iloc[tr],y[tr],groups=groups.iloc[tr])
        p=s.predict(X.iloc[te]);fitted[name]=s.best_estimator_
        rows.append({'model':name,'cv_rmse':float(-s.best_score_),'test_rmse':float(root_mean_squared_error(y[te],p)),
          'test_mae':float(mean_absolute_error(y[te],p)),'test_r2':float(r2_score(y[te],p))})
    best=min(rows,key=lambda z:z['cv_rmse'])['model'];model=fitted[best];pred=model.predict(X.iloc[te])
    # sensitivity: forecast the last 20% of days from the earlier 80%
    days=np.sort(groups.unique());cut=days[int(len(days)*.8)];old=(groups<cut).to_numpy()
    time_rmse=float(root_mean_squared_error(y[~old],model.fit(X[old],y[old]).predict(X[~old])))
    model.fit(X.iloc[tr],y[tr])
    corr=x.iloc[tr][['temp','atemp','hum','windspeed','hr','workingday','yr','cnt']]
    corr_fig(corr,'bike_correlation','Bike sharing: correlation (training rows)')
    fig,ax=plt.subplots(1,2,figsize=(11.6,4.2))
    hourly=x.groupby(['workingday','hr']).cnt.mean()
    for w,label,c in [(1,'Working day',TEAL),(0,'Weekend / holiday',ORANGE)]:ax[0].plot(hourly.loc[w].index,hourly.loc[w],color=c,label=label,lw=2)
    ax[0].set(title='Mean rentals by hour',xlabel='Hour',ylabel='Rentals');ax[0].legend()
    t=x.iloc[te].assign(pred=pred).groupby('hr')[['cnt','pred']].mean()
    ax[1].plot(t.index,t.cnt,color=BLUE,label='Actual',lw=2);ax[1].plot(t.index,t.pred,color=RED,ls='--',label='Predicted',lw=2)
    ax[1].set(title='Held-out days: hourly mean',xlabel='Hour');ax[1].legend();save_fig(fig,'bike_demand')
    fig,ax=plt.subplots(1,2,figsize=(11.6,4.4))
    ax[0].scatter(y[te],pred,s=5,alpha=.25,color=TEAL);lim=[0,y.max()];ax[0].plot(lim,lim,color='gray',lw=1)
    ax[0].set(title='Actual vs predicted (held-out days)',xlabel='Actual',ylabel='Predicted')
    names=['Baseline','Ridge','KNN','Random forest'];i=np.arange(4)
    ax[1].bar(i-.2,[z['cv_rmse'] for z in rows],.4,label='CV',color=TEAL);ax[1].bar(i+.2,[z['test_rmse'] for z in rows],.4,label='Test',color=ORANGE)
    ax[1].set_xticks(i,names);ax[1].set(title='RMSE (rentals per hour)');ax[1].legend();save_fig(fig,'bike_prediction')
    joblib.dump(model,OUT/'models'/'bike_regressor.joblib')
    pd.DataFrame({'instant':x.instant.iloc[te],'actual':y[te],'predicted':pred}).to_csv(TAB/'bike_predictions.csv',index=False)
    r=corr.corr().cnt.drop('cnt');r=r.reindex(r.abs().sort_values(ascending=False).index)
    return {'audit':audit,'n_train':len(tr),'n_test':len(te),'metrics':rows,'selected':best,'time_split_rmse':time_rmse,
     'correlations':{k:float(v) for k,v in r.items()},'temp_atemp':float(corr.temp.corr(corr.atemp)),
     'scaling':scaling_rows(x.iloc[tr].dropna(subset=['hum']),['temp','hum','windspeed','hr','mnth'])}


def shoppers():
    raw=pd.read_csv(RAW/'online_shoppers.csv');x=raw.drop_duplicates().reset_index(drop=True)
    audit={'rows':len(raw),'columns':raw.shape[1],'duplicates':int(len(raw)-len(x)),'clean_rows':len(x),
     'buy_rate':float(x.Revenue.mean())}
    y=x.Revenue.astype(int).to_numpy();X=x.drop(columns='Revenue').astype({c:str for c in SHOP_CAT});num=[c for c in X if c not in SHOP_CAT]
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,stratify=y,random_state=SEED);cv=StratifiedKFold(5,shuffle=True,random_state=SEED)
    models={'多數類基準':(DummyClassifier(),{}),'Logistic 迴歸':(LogisticRegression(max_iter=3000),{'model__C':[.1,1,10]}),
     'KNN 分類':(KNeighborsClassifier(),{'model__n_neighbors':[5,11,21,41],'model__weights':['uniform','distance']})}
    def score(m,Z):
        p=m.predict(Z);q=m.predict_proba(Z)[:,1]
        return {'accuracy':float((p==yte).mean()),'precision':float(precision_score(yte,p,zero_division=0)),'recall':float(recall_score(yte,p)),
          'f1':float(f1_score(yte,p)),'auc':float(roc_auc_score(yte,q)),'ap':float(average_precision_score(yte,q))}
    rows=[];fitted={}
    for name,(m,grid) in models.items():
        s=GridSearchCV(Pipeline([('pre',make_pre(num,SHOP_CAT)),('model',m)]),grid,cv=cv,scoring='average_precision').fit(Xtr,ytr)
        fitted[name]=s.best_estimator_;rows.append({'model':name,'cv_ap':float(s.best_score_),**score(s,Xte),'params':s.best_params_})
    knn=fitted['KNN 分類'];par=next(z for z in rows if z['model']=='KNN 分類')['params']
    ablation=[]
    for label,nums,scale in [('標準化、全部特徵',num,True),('不縮放',num,False),('移除 PageValues',[c for c in num if c!='PageValues'],True)]:
        pipe=Pipeline([('pre',make_pre(nums,SHOP_CAT,scale)),('model',KNeighborsClassifier())]).set_params(**par).fit(Xtr,ytr)
        ablation.append({'setting':label,**score(pipe,Xte)})
    corr=Xtr[num].assign(Revenue=ytr);corr_fig(corr,'shopper_correlation','Online shoppers: correlation (training rows)')
    fig,ax=plt.subplots(1,2,figsize=(11.6,4.4))
    ConfusionMatrixDisplay(confusion_matrix(yte,knn.predict(Xte)),display_labels=['No purchase','Purchase']).plot(ax=ax[0],cmap='GnBu',colorbar=False,values_format='d')
    ax[0].set_title('KNN confusion matrix (test)')
    month=['Feb','Mar','May','June','Jul','Aug','Sep','Oct','Nov','Dec'];rate=x.groupby('Month').Revenue.mean().reindex(month)
    ax[1].bar(month,rate*100,color=TEAL);ax[1].set(title='Purchase rate by month',ylabel='%');save_fig(fig,'shopper_results')
    fig,ax=plt.subplots(figsize=(10,4.4));i=np.arange(len(ablation))
    for k,(m,lab,c) in enumerate([('precision','Precision',TEAL),('recall','Recall',ORANGE),('f1','F1',BLUE)]):
        ax.bar(i+(k-1)*.25,[z[m] for z in ablation],.25,label=lab,color=c)
    ax.set_xticks(i,['Scaled, all features','Unscaled','Without PageValues']);ax.set(title='KNN: one change at a time (test)',ylim=(0,1));ax.legend();save_fig(fig,'shopper_ablation')
    joblib.dump(knn,OUT/'models'/'shopper_knn.joblib')
    pd.DataFrame({'row':Xte.index,'actual':yte,'predicted':knn.predict(Xte)}).to_csv(TAB/'shopper_predictions.csv',index=False)
    r=corr.corr().Revenue.drop('Revenue');r=r.reindex(r.abs().sort_values(ascending=False).index)
    return {'audit':audit,'n_train':len(Xtr),'n_test':len(Xte),'metrics':rows,'ablation':ablation,'knn_params':par,
     'correlations':{k:float(v) for k,v in r.items()},
     'scaling':scaling_rows(Xtr,['ProductRelated','ProductRelated_Duration','BounceRates','ExitRates','PageValues'])}


def wholesale():
    x=pd.read_csv(RAW/'wholesale_customers.csv');S=x[SPEND]
    pipe=lambda k:Pipeline([('log',FunctionTransformer(np.log1p)),('scale',StandardScaler()),('model',KMeans(k,n_init=30,random_state=SEED))])
    select=[]
    for k in range(2,8):
        m=pipe(k).fit(S);z=m[:-1].transform(S)
        select.append({'k':k,'silhouette':float(silhouette_score(z,m[-1].labels_)),'inertia':float(m[-1].inertia_)})
    k=max(select,key=lambda z:z['silhouette'])['k'];model=pipe(k).fit(S);lab=model[-1].labels_
    order=np.argsort([np.median(S[lab==i].sum(axis=1)) for i in range(k)]);relabel={int(o):i for i,o in enumerate(order)};lab=np.array([relabel[int(v)] for v in lab])
    methods=[]
    for name,z in [('原始金額',S.to_numpy()),('只標準化',StandardScaler().fit_transform(S)),('log 後標準化',model[:-1].transform(S))]:
        l=KMeans(k,n_init=30,random_state=SEED).fit_predict(z)
        methods.append({'setting':name,'ari_channel':float(adjusted_rand_score(x.Channel,l)),'smallest':int(np.bincount(l).min())})
    profile=[{'segment':i,'n':int((lab==i).sum()),**{c:float(S[lab==i][c].median()) for c in SPEND},
      'horeca_share':float((x.Channel[lab==i]==1).mean())} for i in range(k)]
    corr_fig(S,'wholesale_correlation','Wholesale customers: spending correlation')
    fig,ax=plt.subplots(1,2,figsize=(11.6,4.2))
    for a,key,title in [(ax[0],'silhouette','Silhouette by k'),(ax[1],'inertia','Inertia by k (elbow)')]:
        a.plot([z['k'] for z in select],[z[key] for z in select],marker='o',color=TEAL);a.axvline(k,color=ORANGE,ls='--');a.set(title=title,xlabel='k')
    save_fig(fig,'wholesale_selection')
    fig,ax=plt.subplots(1,2,figsize=(11.6,4.4));xy=PCA(2,random_state=SEED).fit_transform(model[:-1].transform(S))
    for i,c in zip(range(k),[TEAL,ORANGE,BLUE,RED,'#7A5BA6','#5B8C3A','#B8860B']):
        ax[0].scatter(*xy[lab==i].T,s=12,color=c,label=f'S{i}')
        ax[1].bar(np.arange(6)+(i-(k-1)/2)*.8/k,[profile[i][c2] for c2 in SPEND],.8/k,color=c,label=f'S{i}')
    ax[0].set(title='Segments (PCA view)',xlabel='PC1',ylabel='PC2');ax[0].legend()
    ax[1].set_xticks(range(6),['Fresh','Milk','Grocery','Frozen','Deterg.','Delicat.']);ax[1].set(title='Median annual spend');ax[1].legend();save_fig(fig,'wholesale_segments')
    joblib.dump({'pipeline':model,'relabel':relabel},OUT/'models'/'wholesale_segmenter.joblib')
    x.assign(segment=lab).to_csv(TAB/'wholesale_segments.csv',index=False)
    return {'audit':{'rows':len(x),'columns':x.shape[1],'missing':int(x.isna().sum().sum()),'duplicates':int(x.duplicated().sum()),
      'max_skew':float(S.skew().max())},'k':k,'selection':select,'methods':methods,'profile':profile,
     'silhouette':next(z for z in select if z['k']==k)['silhouette'],'scaling':scaling_rows(S,SPEND)}


def main():
    for p in (FIG,TAB,OUT/'models'):p.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):result={'bike':bike(),'shopper':shoppers(),'wholesale':wholesale()}
    (OUT/'extra_results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2), encoding='utf-8')
    print(json.dumps({k:{a:b for a,b in v.items() if a!='scaling'} for k,v in result.items()},ensure_ascii=False,indent=1))

if __name__=='__main__':main()
