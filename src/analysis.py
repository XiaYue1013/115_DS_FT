"""Ames regression and Adult classification/clustering with genuine dirty-data experiments."""
from __future__ import annotations
import json
import os
from pathlib import Path
import platform
import time

ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache'/'matplotlib'))
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.compose import TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier,DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.metrics import (accuracy_score,adjusted_rand_score,average_precision_score,classification_report,
 confusion_matrix,f1_score,mean_absolute_error,r2_score,roc_auc_score,roc_curve,precision_recall_curve,
 root_mean_squared_error,silhouette_score)
from sklearn.model_selection import GridSearchCV,StratifiedGroupKFold,TimeSeriesSplit,cross_val_score
from sklearn.neighbors import KNeighborsClassifier,KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance
from threadpoolctl import threadpool_limits
from datasets import load_ames,load_adult,signature,save_table
from preprocessing import AMES_NUMERIC,ADULT_NUMERIC,clean_features,make_preprocessor,CompleteCaseClassifier

OUT=ROOT/'outputs';FIG=OUT/'figures';TAB=OUT/'tables';SEED=42
TEAL='#008D86';BLUE='#4876B8';ORANGE='#E69A3A';INK='#182B40'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
 'axes.spines.right':False,'axes.titleweight':'bold','figure.facecolor':'white','axes.facecolor':'white'})


def dump(path,obj):
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,
        default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')


def save_model(model,path):
    joblib.dump(model,path,compress=3)


def savefig(name):
    plt.gcf().savefig(FIG/(name+'.png'),dpi=180,bbox_inches='tight')
    plt.gcf().savefig(FIG/(name+'.svg'),bbox_inches='tight');plt.close()


def heatmap(frame,name,title):
    corr=frame.corr()
    save_table(name,corr,index=True)
    fig,ax=plt.subplots(figsize=(8,6.5),layout='constrained');im=ax.imshow(corr,cmap='RdBu_r',vmin=-1,vmax=1)
    ax.set_xticks(range(len(corr)),corr.columns,rotation=50,ha='right',fontsize=8)
    ax.set_yticks(range(len(corr)),corr.columns,fontsize=8)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v=corr.iloc[i,j];ax.text(j,i,f'{v:.2f}',ha='center',va='center',fontsize=7,color='white' if abs(v)>.65 else INK)
    ax.set_title(title,pad=16);fig.colorbar(im,ax=ax,shrink=.75,label='Pearson r');savefig(name)
    return corr


def rmse_interval(y,pred):
    rng=np.random.default_rng(SEED);y=np.asarray(y);pred=np.asarray(pred)
    ids=rng.integers(0,len(y),size=(2000,len(y)))
    return np.quantile(np.sqrt(np.mean((y[ids]-pred[ids])**2,axis=1)),[.025,.975]).tolist()


def wilson(y,pred):
    p=np.mean(np.asarray(y)==pred);n=len(y);z=1.95996398454
    center=(p+z*z/(2*n))/(1+z*z/n);half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [center-half,center+half]


def ames_pipeline(columns,model,semantic=True,clip=False,cat_strategy='constant'):
    pre=make_preprocessor('ames',columns,semantic=semantic,clip=clip,cat_strategy=cat_strategy)
    pipe=Pipeline([('preprocess',pre),('model',model)])
    return TransformedTargetRegressor(regressor=pipe,func=np.log1p,inverse_func=np.expm1)


def temporal_cv(x):
    ticks=x.yr_sold.astype(int)*100+x.mo_sold.astype(int)
    months=np.sort(ticks.unique());folds=[];records=[]
    for fold,(tr,va) in enumerate(TimeSeriesSplit(n_splits=5).split(months),1):
        tri=np.flatnonzero(ticks.isin(months[tr]));vai=np.flatnonzero(ticks.isin(months[va]))
        assert ticks.iloc[tri].max()<ticks.iloc[vai].min()
        folds.append((tri,vai));records.append({'fold':fold,'train_month_min':months[tr].min(),
            'train_month_max':months[tr].max(),'validation_month_min':months[va].min(),
            'validation_month_max':months[va].max(),'n_train':len(tri),'n_validation':len(vai)})
    save_table('ames_cv_periods',pd.DataFrame(records));return folds


def run_ames():
    start=time.monotonic();x,y,tr,te,audit=load_ames();xtr=x.loc[tr];xte=x.loc[te];ytr=y.loc[tr];yte=y.loc[te]
    cleaned=clean_features(x,'ames');cv=temporal_cv(xtr)
    missing=pd.read_csv(TAB/'ames_missingness.csv').head(12).sort_values('raw_marker_cells')
    fig,axes=plt.subplots(1,2,figsize=(12,4.7),layout='constrained')
    yy=np.arange(len(missing));axes[0].barh(yy,missing.raw_marker_cells,color=BLUE,label='Raw NA / blank markers')
    axes[0].barh(yy,missing.remaining_missing,color=ORANGE,label='Still missing after semantic rules')
    axes[0].set_yticks(yy,missing.feature,fontsize=9);axes[0].set(xlabel='Cells',title='Ames | absence is not always missing');axes[0].legend(fontsize=8)
    axes[1].hist(ytr,bins=35,color=TEAL,edgecolor='white');axes[1].set(xlabel='Sale price (USD)',ylabel='Training transactions',title='2006-2009 target distribution')
    savefig('ames_missing_target')
    save_table('ames_descriptive_train',cleaned.loc[tr,AMES_NUMERIC].join(ytr.rename('target')).describe().T,index=True)
    correlations=cleaned.loc[tr,AMES_NUMERIC].join(ytr.rename('target')).corr()['target'].drop('target').sort_values(key=abs,ascending=False)
    save_table('ames_target_correlations',correlations.rename('pearson_r').to_frame(),index=True)
    top=list(correlations.head(8).index)
    heatmap(cleaned.loc[tr,top].join(ytr.rename('target')),'ames_correlation','Ames | top numeric correlations, training only')
    fig,axes=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    axes[0].hist(ytr,bins=35,color=TEAL,edgecolor='white');axes[0].set(xlabel='Sale price (USD)',title='Right-skewed target')
    axes[1].hist(np.log1p(ytr),bins=35,color=BLUE,edgecolor='white');axes[1].set(xlabel='log(1 + sale price)',title='Log target used within each fit')
    savefig('ames_log_target')
    definitions={
      'Mean baseline':(DummyRegressor(),{}),
      'Ridge log-price':(ames_pipeline(x.columns,Ridge(solver='lsqr')),{'regressor__model__alpha':[1.,10.,100.]}),
      'KNN log-price':(ames_pipeline(x.columns,KNeighborsRegressor()),{'regressor__model__n_neighbors':[5,15,31],
        'regressor__model__weights':['uniform','distance']}),
      'Forest log-price':(ames_pipeline(x.columns,RandomForestRegressor(n_estimators=180,random_state=SEED,n_jobs=1)),
        {'regressor__model__min_samples_leaf':[1,3]}),
    }
    rows=[];fitted={};predictions={}
    for n,(est,grid) in definitions.items():
        print('Ames fit:',n,flush=True)
        inp=xtr if n!='Mean baseline' else np.zeros((len(xtr),1))
        search=GridSearchCV(est,grid,cv=cv,scoring='neg_root_mean_squared_error',n_jobs=1,error_score='raise',return_train_score=True).fit(inp,ytr)
        pred=search.predict(xte if n!='Mean baseline' else np.zeros((len(xte),1)))
        fitted[n]=search.best_estimator_;predictions[n]=pred
        rows.append({'model':n,'cv_rmse':-search.best_score_,'cv_sd':search.cv_results_['std_test_score'][search.best_index_],
            'test_rmse':root_mean_squared_error(yte,pred),'test_mae':mean_absolute_error(yte,pred),
            'test_r2':r2_score(yte,pred),'best_params':search.best_params_})
        save_table('ames_cv_'+str(list(definitions).index(n)),pd.DataFrame(search.cv_results_))
    chosen=min(rows,key=lambda z:z['cv_rmse'])['model'];winner=fitted[chosen]
    # Equal model, alpha, CV folds and test rows; preprocessing strategy is changed as declared.
    strategies=[('Generic imputation',False,False,'most_frequent'),('Semantic cleaning',True,False,'constant'),('Semantic + clipping',True,True,'constant')]
    ablations=[]
    for name,semantic,clip,cat in strategies:
        print('Ames cleaning ablation:',name,flush=True)
        est=ames_pipeline(x.columns,Ridge(alpha=10.,solver='lsqr'),semantic=semantic,clip=clip,cat_strategy=cat)
        scores=-cross_val_score(est,xtr,ytr,cv=cv,scoring='neg_root_mean_squared_error',n_jobs=1,error_score='raise')
        est.fit(xtr,ytr);pred=est.predict(xte)
        ablations.append({'strategy':name,'cv_rmse':scores.mean(),'cv_sd':scores.std(),
            'test_rmse':root_mean_squared_error(yte,pred),'test_mae':mean_absolute_error(yte,pred),'n_train':len(xtr),'n_test':len(xte)})
        if clip:save_model(est,OUT/'models'/'ames_clipping_ablation.joblib')
    save_table('ames_cleaning_ablation',pd.DataFrame(ablations));save_table('ames_metrics',pd.DataFrame(rows))
    save_table('ames_predictions',pd.DataFrame({'row_id':te,'actual':yte.to_numpy(),**predictions}))
    save_model(winner,OUT/'models'/'ames_regressor.joblib')
    # Export actual learned preprocessing statistics for independent leakage checks.
    pre=winner.regressor_.named_steps['preprocess'];num=pre.named_steps['columns'].named_transformers_['numeric']
    save_table('ames_imputation',pd.DataFrame({'feature':AMES_NUMERIC,'training_median':num.named_steps['imputer'].statistics_}))
    transform=num.named_steps['transform'];clip=joblib.load(OUT/'models'/'ames_clipping_ablation.joblib').regressor_.named_steps['preprocess'].named_steps['columns'].named_transformers_['numeric'].named_steps['transform']
    save_table('ames_clipping_bounds',pd.DataFrame({'feature':AMES_NUMERIC,'lower_01':clip.lower_,'upper_99':clip.upper_}).reset_index(drop=True))
    zraw=num.named_steps['imputer'].transform(transform.transform(cleaned.loc[tr,AMES_NUMERIC]));z=num.named_steps['scaler'].transform(zraw)
    names=num.named_steps['imputer'].get_feature_names_out(AMES_NUMERIC)
    save_table('ames_scaling',pd.DataFrame({'feature':names,'before_mean':zraw.mean(axis=0),'before_sd':zraw.std(axis=0),'after_mean':z.mean(axis=0),'after_sd':z.std(axis=0)}))
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for ax,key,title in [(axes[0],'cv_rmse','Time-ordered training CV'),(axes[1],'test_rmse','2010 held-out test')]:
        vals=[z[key] for z in rows];ax.barh([z['model'] for z in rows],vals,color=[TEAL if z['model']==chosen else BLUE for z in rows]);ax.set(xlabel='RMSE (USD, lower is better)',title=title)
    savefig('ames_model_comparison')
    fig,ax=plt.subplots(figsize=(9,3.5),layout='constrained');xx=np.arange(3);ww=.33
    ax.bar(xx-ww/2,[a['cv_rmse'] for a in ablations],ww,label='Training CV',color=BLUE)
    ax.bar(xx+ww/2,[a['test_rmse'] for a in ablations],ww,label='2010 test',color=TEAL)
    ax.set_xticks(xx,[a['strategy'] for a in ablations]);ax.set(ylabel='RMSE (USD)',title='Cleaning ablation | same Ridge alpha=10, same test rows');ax.legend()
    savefig('ames_cleaning_ablation')
    pred=predictions[chosen]
    fig,axes=plt.subplots(1,2,figsize=(10,3.9),layout='constrained');limits=[min(yte.min(),pred.min()),max(yte.max(),pred.max())]
    axes[0].scatter(yte,pred,s=17,alpha=.6,color=TEAL);axes[0].plot(limits,limits,'--',color=INK,lw=1)
    axes[0].set(xlabel='Actual USD',ylabel='Predicted USD',title=f'{chosen} | held-out 2010')
    axes[1].scatter(pred,yte.to_numpy()-pred,s=17,alpha=.6,color=BLUE);axes[1].axhline(0,color=INK,ls='--')
    axes[1].set(xlabel='Predicted USD',ylabel='Residual (actual - predicted)',title='Held-out residuals')
    savefig('ames_predictions_residuals')
    # Explain only the fitted winner, with no subsequent feature/model selection.
    permutation=permutation_importance(winner,xte,yte,n_repeats=3,random_state=SEED,
        scoring='neg_root_mean_squared_error',n_jobs=1)
    importance=pd.DataFrame({'feature':x.columns,'rmse_increase_mean':permutation.importances_mean,'rmse_increase_sd':permutation.importances_std}).sort_values('rmse_increase_mean',ascending=False)
    save_table('ames_permutation_importance',importance)
    top=importance.head(12).iloc[::-1]
    fig,ax=plt.subplots(figsize=(8,4.2),layout='constrained');ax.barh(top.feature,top.rmse_increase_mean,xerr=top.rmse_increase_sd,color=TEAL,capsize=2)
    ax.set(xlabel='Increase in held-out RMSE (USD)',title='Post-fit permutation importance | correlated features can share importance')
    savefig('ames_importance')
    selected=next(z for z in rows if z['model']==chosen)
    audit['missing_cells_train']=int(cleaned.loc[tr].isna().sum().sum());audit['missing_cells_test']=int(cleaned.loc[te].isna().sum().sum())
    print('Ames finished',round(time.monotonic()-start,1),'s',flush=True)
    return {'audit':audit,'selected_model':chosen,'metrics':rows,'cleaning_ablation':ablations,
        'rmse_bootstrap_ci':rmse_interval(yte,pred),'top_correlations':correlations.head(6).to_dict(),
        'test_rmse_improvement_pct':100*(rows[0]['test_rmse']-selected['test_rmse'])/rows[0]['test_rmse'],
        'feature_names':list(x.columns),'importance_top':importance.head(5).to_dict('records')}


def adult_pipeline(columns,model,scale=True,log_skew=True,cat_strategy='constant'):
    return Pipeline([('preprocess',make_preprocessor('adult',columns,scale=scale,log_skew=log_skew,cat_strategy=cat_strategy)),('model',model)])


def tune_knn_cached(x,y,cv):
    """Reuse each fold's distances across candidates; equivalent to brute-force grid CV."""
    ks=[15,31,61];candidates=[(k,w) for k in ks for w in ['uniform','distance']]
    scores={k:[] for k in candidates};fold_rows=[]
    for fold,(tri,vai) in enumerate(cv,1):
        print('Adult KNN fold',fold,'/ 5',flush=True)
        pre=make_preprocessor('adult',x.columns);ztr=pre.fit_transform(x.iloc[tri]);zva=pre.transform(x.iloc[vai]);yt=np.asarray(y)[tri];yv=np.asarray(y)[vai]
        nn=KNeighborsClassifier(n_neighbors=max(ks),algorithm='brute',n_jobs=1).fit(ztr,yt)
        distances,indices=nn.kneighbors(zva)
        for k,weight in candidates:
            ds=distances[:,:k];labels=yt[indices[:,:k]]
            if weight=='uniform':votes=np.ones_like(ds)
            else:
                with np.errstate(divide='ignore'):votes=1./ds
                zero=ds==0;zero_rows=zero.any(axis=1);votes[zero_rows]=zero[zero_rows].astype(float)
            # sklearn tie rule: lower class wins an exact tie.
            pred=(np.sum(votes*labels,axis=1)>np.sum(votes*(1-labels),axis=1)).astype(int)
            score=f1_score(yv,pred,average='macro');scores[(k,weight)].append(score)
            fold_rows.append({'fold':fold,'k':k,'weights':weight,'macro_f1':score})
    rows=[{'k':k,'weights':w,'cv_macro_f1':np.mean(scores[(k,w)]),'cv_sd':np.std(scores[(k,w)])} for k,w in candidates]
    save_table('adult_knn_cv_folds',pd.DataFrame(fold_rows));save_table('adult_knn_cv',pd.DataFrame(rows))
    best=max(rows,key=lambda z:z['cv_macro_f1'])
    model=adult_pipeline(x.columns,KNeighborsClassifier(n_neighbors=int(best['k']),weights=best['weights'],algorithm='brute',n_jobs=1)).fit(x,y)
    return model,best,rows


def class_metrics(y,pred,prob):
    return {'test_accuracy':accuracy_score(y,pred),'test_macro_f1':f1_score(y,pred,average='macro'),
        'test_positive_f1':f1_score(y,pred),'test_roc_auc':roc_auc_score(y,prob),'test_average_precision':average_precision_score(y,prob)}


def run_adult():
    start=time.monotonic();x,y,tr,te,audit=load_adult();xtr=x.loc[tr];xte=x.loc[te];ytr=y.loc[tr];yte=y.loc[te]
    groups=signature(xtr)
    cv=list(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED).split(xtr,ytr,groups))
    cvassign=pd.Series(0,index=tr)
    for fold,(ti,vi) in enumerate(cv,1):
        assert not set(groups.iloc[ti])&set(groups.iloc[vi]);cvassign.iloc[vi]=fold
    save_table('adult_cv_assignments',pd.DataFrame({'row_id':tr,'validation_fold':cvassign,'feature_hash':groups}))
    cleaned=clean_features(x,'adult');save_table('adult_descriptive_train',cleaned.loc[tr,ADULT_NUMERIC].describe().T,index=True)
    heatmap(cleaned.loc[tr,ADULT_NUMERIC].join(ytr.rename('income_gt_50k')),'adult_correlation','Adult | training numeric correlations')
    fig,axes=plt.subplots(1,2,figsize=(10,3.7),layout='constrained')
    m=pd.read_csv(TAB/'adult_missingness.csv');m=m[m.missing_all>0]
    axes[0].bar(m.feature,m.missing_all,color=ORANGE);axes[0].set(ylabel='Missing cells',title='Actual ? missing tokens | original files')
    axes[1].bar(['<=50K','>50K'],[(ytr==0).sum(),(ytr==1).sum()],color=[BLUE,TEAL]);axes[1].set(ylabel='Training rows',title='Class imbalance after deduplication')
    savefig('adult_missing_balance')
    rows=[];fitted={};preds={};probas={}
    definitions={
      'Majority baseline':(adult_pipeline(x.columns,DummyClassifier(strategy='most_frequent')),{}),
      'Logistic regression':(adult_pipeline(x.columns,LogisticRegression(max_iter=1500,solver='lbfgs')),
        {'model__C':[.1,1.,10.]}),
    }
    for name,(est,grid) in definitions.items():
        print('Adult fit:',name,flush=True)
        search=GridSearchCV(est,grid,cv=cv,scoring='f1_macro',n_jobs=1,error_score='raise',return_train_score=True).fit(xtr,ytr)
        model=search.best_estimator_;pred=model.predict(xte);prob=model.predict_proba(xte)[:,1]
        fitted[name]=model;preds[name]=pred;probas[name]=prob
        rows.append({'model':name,'cv_macro_f1':search.best_score_,'cv_sd':search.cv_results_['std_test_score'][search.best_index_],
            **class_metrics(yte,pred,prob),'best_params':search.best_params_})
        save_table('adult_cv_'+str(list(definitions).index(name)),pd.DataFrame(search.cv_results_))
    knn,best,curve=tune_knn_cached(xtr,ytr,cv)
    pred=knn.predict(xte);prob=knn.predict_proba(xte)[:,1]
    name='KNN classifier';fitted[name]=knn;preds[name]=pred;probas[name]=prob
    rows.append({'model':name,'cv_macro_f1':best['cv_macro_f1'],'cv_sd':best['cv_sd'],**class_metrics(yte,pred,prob),
        'best_params':{'n_neighbors':best['k'],'weights':best['weights'],'p':2}})
    chosen=max(rows,key=lambda z:z['cv_macro_f1'])['model'];winner=fitted[chosen]
    save_table('adult_metrics',pd.DataFrame(rows));save_table('adult_predictions',pd.DataFrame({'row_id':te,'actual':yte.to_numpy(),
        **preds,**{name+' probability':p for name,p in probas.items()}}))
    save_model(winner,OUT/'models'/'adult_classifier.joblib');save_model(knn,OUT/'models'/'adult_knn.joblib')
    # Cleaning ablation uses the same LR C=1 and same validation/test rows throughout.
    ablations=[]
    all_model=None
    for label,strategy in [('Complete-case training','drop'),('Mode imputation','most_frequent'),('Unknown category','constant')]:
        print('Adult cleaning ablation:',label,flush=True)
        est=adult_pipeline(x.columns,LogisticRegression(C=1,max_iter=1500),cat_strategy='constant' if strategy=='drop' else strategy)
        if strategy=='drop':est=CompleteCaseClassifier(est)
        scores=cross_val_score(est,xtr,ytr,cv=cv,scoring='f1_macro',n_jobs=1,error_score='raise')
        est.fit(xtr,ytr);pred=est.predict(xte);prob=est.predict_proba(xte)[:,1]
        ablations.append({'strategy':label,'cv_macro_f1':scores.mean(),'cv_sd':scores.std(),
            **class_metrics(yte,pred,prob),'n_training_used':est.n_fit_rows_ if strategy=='drop' else len(xtr),'n_test':len(xte)})
        if strategy=='constant':all_model=est
    save_table('adult_cleaning_ablation',pd.DataFrame(ablations))
    # A scale ablation keeps k and every categorical step fixed. Use full training data; no CV retuning.
    raw_knn=adult_pipeline(x.columns,KNeighborsClassifier(n_neighbors=int(best['k']),weights=best['weights'],algorithm='brute',n_jobs=1),scale=False,log_skew=False).fit(xtr,ytr)
    print('Adult unscaled KNN evaluation',flush=True)
    raw_pred=raw_knn.predict(xte)
    scale_comparison=[{'strategy':'Unscaled, raw numeric','k':best['k'],'accuracy':accuracy_score(yte,raw_pred),'macro_f1':f1_score(yte,raw_pred,average='macro')},
        {'strategy':'log1p + StandardScaler','k':best['k'],'accuracy':rows[-1]['test_accuracy'],'macro_f1':rows[-1]['test_macro_f1']}]
    save_table('adult_scale_ablation',pd.DataFrame(scale_comparison))
    pre=winner.named_steps['preprocess'];numeric=pre.named_steps['columns'].named_transformers_['numeric']
    values=numeric.named_steps['transform'].transform(cleaned.loc[tr,ADULT_NUMERIC]);filled=numeric.named_steps['imputer'].transform(values);scaled=numeric.named_steps['scaler'].transform(filled)
    names=numeric.named_steps['imputer'].get_feature_names_out(ADULT_NUMERIC)
    save_table('adult_scaling',pd.DataFrame({'feature':names,'before_mean':filled.mean(axis=0),'before_sd':filled.std(axis=0),
        'after_mean':scaled.mean(axis=0),'after_sd':scaled.std(axis=0)}))
    pred=preds[chosen];prob=probas[chosen]
    report=classification_report(yte,pred,output_dict=True,zero_division=0);save_table('adult_classification_report',pd.DataFrame(report).T,index=True)
    cm=confusion_matrix(yte,pred,labels=[0,1]);save_table('adult_confusion_matrix',pd.DataFrame(cm,index=['actual_0','actual_1'],columns=['pred_0','pred_1']),index=True)
    fig,axes=plt.subplots(1,2,figsize=(10,3.9),layout='constrained')
    xx=np.arange(len(rows));axes[0].bar(xx-.17,[z['test_accuracy'] for z in rows],.34,label='Accuracy',color=BLUE)
    axes[0].bar(xx+.17,[z['test_macro_f1'] for z in rows],.34,label='Macro F1',color=TEAL)
    axes[0].set_xticks(xx,[z['model'] for z in rows],rotation=12,ha='right');axes[0].set(ylim=(0,1),title='Clean official holdout | unequal class sizes');axes[0].legend()
    axes[1].imshow(cm,cmap='Blues')
    for i in range(2):
        for j in range(2):axes[1].text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=18,color='white' if cm[i,j]>cm.max()/2 else INK)
    axes[1].set(xticks=range(2),yticks=range(2),xlabel='Predicted class',ylabel='Actual class',title=f'{chosen} | test confusion matrix')
    savefig('adult_classification')
    fig,axes=plt.subplots(1,2,figsize=(10,3.7),layout='constrained')
    fpr,tpr,_=roc_curve(yte,prob);precision,recall,_=precision_recall_curve(yte,prob)
    axes[0].plot(fpr,tpr,color=TEAL);axes[0].plot([0,1],[0,1],'--',color=INK)
    axes[0].set(xlabel='False positive rate',ylabel='True positive rate',title=f'ROC AUC = {roc_auc_score(yte,prob):.3f}')
    axes[1].plot(recall,precision,color=BLUE);axes[1].axhline(yte.mean(),color=ORANGE,ls='--',label='Positive prevalence')
    axes[1].set(xlabel='Recall',ylabel='Precision',title=f'Average precision = {average_precision_score(yte,prob):.3f}');axes[1].legend()
    savefig('adult_roc_pr')
    fig,axes=plt.subplots(1,2,figsize=(11,3.7),layout='constrained')
    axes[0].bar([a['strategy'] for a in ablations],[a['test_macro_f1'] for a in ablations],color=[ORANGE,BLUE,TEAL]);axes[0].tick_params(axis='x',labelrotation=12)
    axes[0].set(ylim=(0,1),ylabel='Test macro F1',title='Same LR C=1; same test denominator')
    axes[1].bar([a['strategy'] for a in scale_comparison],[a['macro_f1'] for a in scale_comparison],color=[ORANGE,TEAL]);axes[1].set(ylim=(0,1),ylabel='Test macro F1',title=f'Fixed KNN k={best["k"]} | numeric transform ablation')
    savefig('adult_cleaning_scaling')
    fig,ax=plt.subplots(figsize=(8,3.7),layout='constrained')
    for weight in ['uniform','distance']:
        curve_df=pd.DataFrame([z for z in curve if z['weights']==weight]);ax.errorbar(curve_df.k,curve_df.cv_macro_f1,yerr=curve_df.cv_sd,marker='o',capsize=3,label=weight)
    ax.set(xlabel='Number of neighbors k',ylabel='Training CV macro F1',title='KNN cached-neighbor CV | group-disjoint folds');ax.legend();savefig('adult_knn_tuning')
    # Post-fit subgroup diagnostics: no threshold optimization or feature selection uses these scores.
    subgroup=[]
    for field in ['sex','race']:
        for category in sorted(xte[field].unique()):
            mask=xte[field].eq(category).to_numpy();truth=yte.to_numpy()[mask];prediction=pred[mask]
            pos=truth==1
            subgroup.append({'field':field,'group':category,'n':int(mask.sum()),'positive_prevalence':float(truth.mean()),
                'accuracy':accuracy_score(truth,prediction),'positive_recall':float(np.mean(prediction[pos]==1)) if pos.any() else None})
    save_table('adult_subgroup_metrics',pd.DataFrame(subgroup))
    # Unsupervised fit: the entire training feature set, and no income label, is passed to KMeans.
    print('Adult clustering on full training features',flush=True)
    cluster_pre=make_preprocessor('adult',x.columns);ztr=cluster_pre.fit_transform(xtr);zte=cluster_pre.transform(xte)
    curves=[];clusters={}
    for k in range(2,7):
        km=KMeans(n_clusters=k,n_init=10,random_state=SEED).fit(ztr);clusters[k]=km
        score=silhouette_score(ztr,km.labels_,sample_size=2000,random_state=SEED)
        curves.append({'k':k,'train_inertia':km.inertia_,'train_sample_silhouette':score})
    k=max(curves,key=lambda z:z['train_sample_silhouette'])['k'];km=clusters[k];test_labels=km.predict(zte)
    clpipe=Pipeline([('preprocess',cluster_pre),('model',km)]);save_model(clpipe,OUT/'models'/'adult_clusterer.joblib')
    pca=PCA(n_components=2,svd_solver='randomized',random_state=SEED).fit(ztr);pcs=pca.transform(zte)
    save_model(Pipeline([('preprocess',cluster_pre),('pca',pca)]),OUT/'models'/'adult_pca.joblib')
    save_table('adult_cluster_selection',pd.DataFrame(curves))
    save_table('adult_cluster_predictions',pd.DataFrame({'row_id':te,'actual_class':yte.to_numpy(),'cluster':test_labels}))
    profile=cleaned.loc[tr,ADULT_NUMERIC].assign(cluster=km.labels_).groupby('cluster').median()
    save_table('adult_cluster_profiles',profile,index=True)
    prevalence=pd.DataFrame({'cluster':test_labels,'target':yte.to_numpy()}).groupby('cluster').target.agg(['size','mean'])
    save_table('adult_cluster_income_rates',prevalence,index=True)
    rng=np.random.default_rng(SEED);sample=np.sort(rng.choice(len(te),size=1000,replace=False))
    fig,axes=plt.subplots(1,2,figsize=(10,3.9),layout='constrained')
    for ax,labels,title in [(axes[0],yte.to_numpy(),'Actual income class'),(axes[1],test_labels,f'K-means clusters, k={k}')]:
        sc=ax.scatter(pcs[sample,0],pcs[sample,1],c=labels[sample],cmap='viridis',s=12,alpha=.45)
        ax.set(xlabel=f'PC1 ({pca.explained_variance_ratio_[0]:.1%} training variance)',ylabel=f'PC2 ({pca.explained_variance_ratio_[1]:.1%})',title=title)
        fig.colorbar(sc,ax=ax,shrink=.7,label='Class' if ax==axes[0] else 'Cluster ID')
    savefig('adult_pca_clusters')
    fig,axes=plt.subplots(1,2,figsize=(10,3.6),layout='constrained');dd=pd.DataFrame(curves)
    axes[0].plot(dd.k,dd.train_inertia,'o-',color=BLUE);axes[0].set(xlabel='k',ylabel='Inertia',title='Full training-set K-means')
    axes[1].plot(dd.k,dd.train_sample_silhouette,'o-',color=TEAL);axes[1].axvline(k,ls='--',color=ORANGE)
    axes[1].set(xlabel='k',ylabel='Sampled silhouette (n=2000)',title='Training-only k selection')
    savefig('adult_cluster_selection')
    cluster_info={'selected_k':k,'train_sample_silhouette':max(curves,key=lambda z:z['train_sample_silhouette'])['train_sample_silhouette'],
        'test_sample_silhouette':silhouette_score(zte,test_labels,sample_size=2000,random_state=SEED),
        'test_ari':adjusted_rand_score(yte,test_labels),'pca_variance_explained':pca.explained_variance_ratio_.tolist(),
        'silhouette_sample_size':2000,'pca_plot_sample_size':1000}
    print('Adult finished',round(time.monotonic()-start,1),'s',flush=True)
    return {'audit':audit,'selected_model':chosen,'metrics':rows,'best_knn':best,'cleaning_ablation':ablations,
        'scale_ablation':scale_comparison,'classification_report':report,'confusion_matrix':cm.tolist(),
        'accuracy_wilson_ci':wilson(yte,pred),'clustering':cluster_info,'feature_names':list(x.columns)}


def main():
    for folder in [FIG,TAB,OUT/'models',ROOT/'data'/'cleaned']:folder.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        ames=run_ames();dump(OUT/'ames_results.json',ames)
        adult=run_adult();dump(OUT/'adult_results.json',adult)
    results={'version':'dirty-data-v2','seed':SEED,'cv_folds':5,'ames':ames,'adult':adult,
        'environment':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,
            'scikit_learn':sklearn.__version__,'matplotlib':matplotlib.__version__}}
    dump(OUT/'results.json',results);dump(OUT/'cleaning_audit.json',{'ames':ames['audit'],'adult':adult['audit']})
    print('All experiments finished.',flush=True)
    return results

if __name__=='__main__':main()
