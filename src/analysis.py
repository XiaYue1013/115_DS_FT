"""Spec-to-price regression, value residuals, market positioning and smartphone K-means segments."""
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
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error,r2_score,root_mean_squared_error,silhouette_score
from sklearn.model_selection import GridSearchCV,GroupKFold,KFold,cross_val_predict,cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits
from datasets import LOADERS,save_table
from preprocessing import BRAND,clean_features,feature_lists,make_preprocessor

OUT=ROOT/'outputs';FIG=OUT/'figures';TAB=OUT/'tables';SEED=42
TEAL='#008D86';BLUE='#4876B8';ORANGE='#E69A3A';INK='#182B40';RED='#C8553D';GRAYC='#9AA5AE'
PALETTE=['#008D86','#4876B8','#E69A3A','#C8553D','#7A5BA6','#5B8C3A','#B8860B','#2F6690']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
 'axes.spines.right':False,'axes.titleweight':'bold','figure.facecolor':'white','axes.facecolor':'white'})
CURRENCY={'laptop':'EUR','phone':'INR'}
TITLE={'laptop':'Laptops','phone':'Smartphones'}
POLICIES={'laptop':[('Raw strings (no parsing)','raw'),('Units parsed only','units'),('Full spec parsing','full')],
 'phone':[('Generic blanks = unknown','generic'),('Semantic cleaning','full')]}
MIN_BRAND={'laptop':10,'phone':15}
RIDGE_ALPHA=1.0


def dump(path,obj):
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,
        default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')


def savefig(name):
    plt.gcf().savefig(FIG/(name+'.png'),dpi=180,bbox_inches='tight')
    plt.gcf().savefig(FIG/(name+'.svg'),bbox_inches='tight');plt.close()


def pipe(topic,model,policy=None,include_brand=True,scale=True):
    return Pipeline([('preprocess',make_preprocessor(topic,policy,include_brand,scale)),('model',model)])


def metrics(y,pred_log):
    """y in currency; predictions on log scale. Selection metric is RMSE of log price (relative error)."""
    y=np.asarray(y,dtype=float);pred=np.exp(pred_log);ratio=pred/y-1
    return {'test_rmse_log':root_mean_squared_error(np.log(y),pred_log),'test_r2_log':r2_score(np.log(y),pred_log),
        'test_mae':mean_absolute_error(y,pred),'test_mdape':float(np.median(np.abs(ratio))),
        'test_within_20pct':float(np.mean(np.abs(ratio)<=.2))}


def group_cv(groups):return GroupKFold(n_splits=5,shuffle=True,random_state=SEED)


def heatmap(frame,name,title):
    corr=frame.corr();save_table(name,corr,index=True)
    fig,ax=plt.subplots(figsize=(8.2,6.8),layout='constrained');im=ax.imshow(corr,cmap='RdBu_r',vmin=-1,vmax=1)
    ax.set_xticks(range(len(corr)),corr.columns,rotation=50,ha='right',fontsize=8);ax.set_yticks(range(len(corr)),corr.columns,fontsize=8)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v=corr.iloc[i,j];ax.text(j,i,f'{v:.2f}',ha='center',va='center',fontsize=6.5,color='white' if abs(v)>.65 else INK)
    ax.set_title(title,pad=14);fig.colorbar(im,ax=ax,shrink=.75,label='Pearson r');savefig(name);return corr


def plain_log(ax,axes='xy'):
    from matplotlib.ticker import FuncFormatter,LogLocator,NullFormatter
    f=FuncFormatter(lambda v,_:f'{v:,.0f}')
    for a in axes:
        axis=ax.xaxis if a=='x' else ax.yaxis
        axis.set_major_locator(LogLocator(base=10,subs=(1,2,5)));axis.set_major_formatter(f);axis.set_minor_formatter(NullFormatter())


def bootstrap_median(values,n=2000):
    rng=np.random.default_rng(SEED);v=np.asarray(values)
    meds=np.median(v[rng.integers(0,len(v),size=(n,len(v)))],axis=1)
    return np.quantile(meds,[.025,.975]).tolist()


def short(text,n=26):
    text=str(text);return text if len(text)<=n else text[:n-1]+'…'


def eda_figures(topic,x,y,tr,cleaned):
    cur=CURRENCY[topic]
    if topic=='laptop':
        ev=pd.read_csv(TAB/'laptop_cleaning_events.csv').rule.value_counts().sort_values()
        parse=pd.read_csv(TAB/'laptop_parse_audit.csv')
        fig,axes=plt.subplots(1,3,figsize=(14,4.3),layout='constrained')
        axes[0].barh(ev.index,ev.values,color=ORANGE);axes[0].set(xlabel='Logged rows / cells',title='Row-level cleaning events')
        for i,v in enumerate(ev.values):axes[0].text(v,i,f' {v}',va='center',fontsize=8)
        yy=np.arange(len(parse));axes[1].barh(yy+.2,parse.raw_unique_strings,.4,color=BLUE,label='Distinct raw strings')
        axes[1].barh(yy-.2,parse.parsed_unique_values,.4,color=TEAL,label='Distinct parsed value sets')
        axes[1].set_yticks(yy,parse.source_column);axes[1].set(xlabel='Count',title='Text specs -> structured features');axes[1].legend(fontsize=8)
    else:
        m=pd.read_csv(TAB/'phone_missingness.csv');m=m[m.raw_blank_cells>0].iloc[::-1]
        ev=pd.read_csv(TAB/'phone_cleaning_events.csv').rule.value_counts().sort_values()
        fig,axes=plt.subplots(1,3,figsize=(14,4.3),layout='constrained')
        yy=np.arange(len(m));axes[0].barh(yy+.2,m.raw_blank_cells,.4,color=BLUE,label='Raw blanks')
        axes[0].barh(yy-.2,m.semantic_missing,.4,color=ORANGE,label='Still unknown after rules')
        axes[0].set_yticks(yy,m.raw_column);axes[0].set(xlabel='Cells',title='A blank is not always unknown');axes[0].legend(fontsize=8)
        axes[1].barh(ev.index,ev.values,color=TEAL);axes[1].set(xlabel='Logged cells / rows',title='Cleaning events by rule')
        for i,v in enumerate(ev.values):axes[1].text(v,i,f' {v}',va='center',fontsize=8)
    axes[2].hist(y.loc[tr],bins=np.geomspace(y.min(),y.max(),36),color=TEAL,edgecolor='white');axes[2].set_xscale('log')
    plain_log(axes[2],'x');axes[2].tick_params(axis='x',labelrotation=30,labelsize=8)
    axes[2].set(xlabel=f'Price ({cur}, log axis)',ylabel='Training products',title='Right-skewed price -> model log(price)')
    savefig(f'{topic}_cleaning')
    num,_=feature_lists(topic)
    frame=cleaned.loc[tr,num].assign(log_price=np.log(y.loc[tr]))
    frame=frame.loc[:,frame.std()>0]
    order=frame.corr()['log_price'].drop('log_price').abs().sort_values(ascending=False)
    save_table(f'{topic}_target_correlations',frame.corr()['log_price'].drop('log_price').rename('pearson_r').to_frame(),index=True)
    heatmap(frame[list(order.head(11).index)+['log_price']],f'{topic}_correlation',f'{TITLE[topic]} | top numeric correlations (training only)')
    save_table(f'{topic}_descriptive_train',cleaned.loc[tr,num].describe().T,index=True)
    return frame.corr()['log_price'].drop('log_price').reindex(order.index)


def run_topic(topic):
    start=time.monotonic();cur=CURRENCY[topic]
    x,y,groups,tr,te,audit,names=LOADERS[topic]()
    xtr,xte=x.loc[tr],x.loc[te];ytr,yte=y.loc[tr],y.loc[te];ltr=np.log(ytr);gtr=groups.loc[tr]
    cleaned=clean_features(x,topic)
    corr=eda_figures(topic,x,y,tr,cleaned)
    cv=list(group_cv(gtr).split(xtr,ltr,gtr))
    for ti,vi in cv:assert not set(gtr.iloc[ti])&set(gtr.iloc[vi])
    definitions={
      'Mean baseline':(pipe(topic,DummyRegressor()),{}),
      'Ridge':(pipe(topic,Ridge()),{'model__alpha':[.1,1.,10.,100.]}),
      'KNN':(pipe(topic,KNeighborsRegressor()),{'model__n_neighbors':[3,5,10,20],'model__weights':['uniform','distance']}),
      'Random forest':(pipe(topic,RandomForestRegressor(n_estimators=300,random_state=SEED,n_jobs=4)),
        {'model__min_samples_leaf':[1,3],'model__max_features':[.33,1.]}),
    }
    rows=[];fitted={};preds={}
    for name,(est,grid) in definitions.items():
        print(topic,'fit:',name,flush=True)
        search=GridSearchCV(est,grid or {'model__strategy':['mean']},cv=cv,scoring='neg_root_mean_squared_error',n_jobs=1,error_score='raise').fit(xtr,ltr)
        p=search.predict(xte);fitted[name]=search.best_estimator_;preds[name]=p
        rows.append({'model':name,'cv_rmse_log':-search.best_score_,'cv_sd':search.cv_results_['std_test_score'][search.best_index_],
            **metrics(yte,p),'best_params':{k.replace('model__',''):v for k,v in search.best_params_.items()}})
        save_table(f'{topic}_cv_{list(definitions).index(name)}',pd.DataFrame(search.cv_results_))
    chosen=min(rows,key=lambda z:z['cv_rmse_log'])['model'];winner=fitted[chosen];sel=next(z for z in rows if z['model']==chosen)
    save_table(f'{topic}_metrics',pd.DataFrame(rows))
    save_table(f'{topic}_predictions',pd.DataFrame({'row_id':te,'name':names.loc[te].values,'actual':yte.to_numpy(),
        **{k:np.exp(v) for k,v in preds.items()}}))
    joblib.dump(winner,OUT/'models'/f'{topic}_regressor.joblib',compress=3)
    # Scaling evidence: numeric block of the winner's preprocessing, statistics from training rows only.
    pre=winner.named_steps['preprocess'];numt=pre.named_steps['columns'].named_transformers_['numeric']
    num,cat=feature_lists(topic);zraw=numt.named_steps['imputer'].transform(cleaned.loc[tr,num]);z=numt.named_steps['scaler'].transform(zraw)
    save_table(f'{topic}_scaling',pd.DataFrame({'feature':numt.named_steps['imputer'].get_feature_names_out(num),
        'before_mean':zraw.mean(axis=0),'before_sd':zraw.std(axis=0),'after_mean':z.mean(axis=0),'after_sd':z.std(axis=0)}))
    save_table(f'{topic}_imputation',pd.DataFrame({'feature':num,'training_median':numt.named_steps['imputer'].statistics_}))

    # ---------- Ablations: each changes exactly one declared factor; same rows, same folds ----------
    policy_rows=[]
    for label,policy in POLICIES[topic]:
        print(topic,'policy ablation:',label,flush=True)
        est=pipe(topic,Ridge(alpha=RIDGE_ALPHA),policy=policy)
        s=-cross_val_score(est,xtr,ltr,cv=cv,scoring='neg_root_mean_squared_error',n_jobs=1)
        p=est.fit(xtr,ltr).predict(xte)
        policy_rows.append({'strategy':label,'policy':policy,'cv_rmse_log':s.mean(),'cv_sd':s.std(),**metrics(yte,p),
            'n_features_after_encoding':int(est.named_steps['preprocess'].transform(xtr.head(1)).shape[1]),'n_test':len(te)})
    save_table(f'{topic}_cleaning_ablation',pd.DataFrame(policy_rows))
    knn=next(z for z in rows if z['model']=='KNN')['best_params']
    scale_rows=[]
    for label,scale in [('Unscaled numeric',False),('StandardScaler',True)]:
        est=pipe(topic,KNeighborsRegressor(n_neighbors=knn['n_neighbors'],weights=knn['weights']),scale=scale)
        s=-cross_val_score(est,xtr,ltr,cv=cv,scoring='neg_root_mean_squared_error',n_jobs=1)
        p=est.fit(xtr,ltr).predict(xte)
        scale_rows.append({'strategy':label,'k':knn['n_neighbors'],'weights':knn['weights'],'cv_rmse_log':s.mean(),'cv_sd':s.std(),**metrics(yte,p)})
    save_table(f'{topic}_scale_ablation',pd.DataFrame(scale_rows))
    random_cv=-cross_val_score(clone(winner),xtr,ltr,cv=KFold(5,shuffle=True,random_state=SEED),scoring='neg_root_mean_squared_error',n_jobs=1)
    split_rows=[{'strategy':'Random KFold (variants may leak)','cv_rmse_log':random_cv.mean(),'cv_sd':random_cv.std()},
        {'strategy':'GroupKFold by product line','cv_rmse_log':sel['cv_rmse_log'],'cv_sd':sel['cv_sd']}]
    save_table(f'{topic}_split_ablation',pd.DataFrame(split_rows))
    spec_only=clone(winner);spec_only.set_params(preprocess=make_preprocessor(topic,include_brand=False))
    s=-cross_val_score(spec_only,xtr,ltr,cv=cv,scoring='neg_root_mean_squared_error',n_jobs=1)
    p=clone(spec_only).fit(xtr,ltr).predict(xte)
    brand_rows=[{'strategy':'Specs + brand','cv_rmse_log':sel['cv_rmse_log'],'cv_sd':sel['cv_sd'],**{k:sel[k] for k in sel if k.startswith('test_')}},
        {'strategy':'Specs only (no brand)','cv_rmse_log':s.mean(),'cv_sd':s.std(),**metrics(yte,p)}]
    save_table(f'{topic}_brand_ablation',pd.DataFrame(brand_rows))

    # ---------- Value residuals: spec-only out-of-fold estimate for every product ----------
    print(topic,'positioning (out-of-fold spec-only estimates)',flush=True)
    allcv=list(group_cv(groups).split(x,np.log(y),groups))
    oof=np.exp(cross_val_predict(spec_only,x,np.log(y),cv=allcv,n_jobs=1))
    brand=cleaned.iloc[:,len(num)]
    position=pd.DataFrame({'row_id':x.index,'name':names.values,'brand':brand.values,'actual':y.to_numpy(),'spec_estimate':oof,
        'premium_pct':100*(y.to_numpy()/oof-1),'log_ratio':np.log(y.to_numpy()/oof),'split':np.where(x.index.isin(te),'test','train')})
    position['position']=np.select([position.premium_pct>=25,position.premium_pct<=-20],['Priced above specs (>= +25%)','Priced below specs (<= -20%)'],'Near spec price')
    save_table(f'{topic}_positioning',position.sort_values('premium_pct',ascending=False))
    bp=[]
    for b,g in position.groupby('brand'):
        if len(g)>=MIN_BRAND[topic]:
            ci=bootstrap_median(g.log_ratio)
            bp.append({'brand':b,'n':len(g),'median_premium_pct':100*(np.exp(g.log_ratio.median())-1),
                'ci_low_pct':100*(np.exp(ci[0])-1),'ci_high_pct':100*(np.exp(ci[1])-1),'share_above_25pct':float((g.premium_pct>=25).mean())})
    bp=pd.DataFrame(bp).sort_values('median_premium_pct');save_table(f'{topic}_brand_premium',bp)
    joblib.dump(clone(spec_only).fit(x,np.log(y)),OUT/'models'/f'{topic}_spec_model.joblib',compress=3)

    # ---------- Figures ----------
    fig,axes=plt.subplots(1,2,figsize=(11.5,3.9),layout='constrained')
    for ax,key,title in [(axes[0],'cv_rmse_log','GroupKFold CV (training)'),(axes[1],'test_rmse_log','Held-out product lines')]:
        ax.barh([z['model'] for z in rows],[z[key] for z in rows],color=[TEAL if z['model']==chosen else BLUE for z in rows])
        for i,z in enumerate(rows):ax.text(z[key],i,f" {z[key]:.3f}",va='center',fontsize=9)
        ax.set(xlabel='RMSE of log(price)  (lower is better)',title=title)
    savefig(f'{topic}_model_comparison')
    fig,axes=plt.subplots(2,2,figsize=(12,7.4),layout='constrained')
    ax=axes[0,0];xx=np.arange(len(policy_rows))
    ax.bar(xx-.18,[r['cv_rmse_log'] for r in policy_rows],.36,yerr=[r['cv_sd'] for r in policy_rows],color=BLUE,capsize=3,label='Training CV')
    ax.bar(xx+.18,[r['test_rmse_log'] for r in policy_rows],.36,color=TEAL,label='Held-out test')
    ax.set_xticks(xx,[r['strategy'] for r in policy_rows],fontsize=8.5);ax.set(ylabel='RMSE log(price)',title=f'Cleaning policy | same Ridge alpha={RIDGE_ALPHA:g}');ax.legend(fontsize=8,loc='lower right',framealpha=.9)
    for a,data,title in [(axes[0,1],scale_rows,f"KNN k={knn['n_neighbors']} ({knn['weights']}) | feature scaling"),
            (axes[1,0],split_rows,f'{chosen} | CV split policy'),(axes[1,1],brand_rows,f'{chosen} | brand as an input')]:
        a.bar([r['strategy'] for r in data],[r['cv_rmse_log'] for r in data],yerr=[r['cv_sd'] for r in data],capsize=3,color=[ORANGE,TEAL][:len(data)])
        for i,r in enumerate(data):a.text(i,r['cv_rmse_log']/2,f"{r['cv_rmse_log']:.3f}",ha='center',color='white',fontweight='bold')
        a.set(ylabel='Training CV RMSE log(price)',title=title);a.tick_params(axis='x',labelsize=8.5)
    savefig(f'{topic}_ablation')
    p=np.exp(preds[chosen]);ratio=100*(p/yte.to_numpy()-1)
    fig,axes=plt.subplots(1,2,figsize=(11,4.1),layout='constrained');lim=[min(yte.min(),p.min())*.9,max(yte.max(),p.max())*1.1]
    axes[0].scatter(yte,p,s=16,alpha=.6,color=TEAL);axes[0].plot(lim,lim,'--',color=INK,lw=1);axes[0].set_xscale('log');axes[0].set_yscale('log')
    plain_log(axes[0]);plain_log(axes[1],'x');axes[0].tick_params(axis='x',labelrotation=30,labelsize=8);axes[1].tick_params(axis='x',labelrotation=30,labelsize=8)
    axes[0].set(xlabel=f'Actual price ({cur})',ylabel=f'Predicted price ({cur})',title=f'{chosen} | held-out product lines')
    axes[1].scatter(p,ratio,s=16,alpha=.6,color=BLUE);axes[1].axhline(0,color=INK,ls='--');axes[1].set_xscale('log')
    axes[1].set(xlabel=f'Predicted price ({cur})',ylabel='Prediction error (%)',title='Held-out relative errors')
    savefig(f'{topic}_predictions_residuals')
    perm=permutation_importance(winner,xte,np.log(yte),n_repeats=5,random_state=SEED,scoring='neg_root_mean_squared_error',n_jobs=1)
    imp=pd.DataFrame({'input':x.columns,'rmse_increase_mean':perm.importances_mean,'rmse_increase_sd':perm.importances_std}).sort_values('rmse_increase_mean',ascending=False)
    save_table(f'{topic}_permutation_importance',imp);top=imp.head(10).iloc[::-1]
    fig,ax=plt.subplots(figsize=(8,4.2),layout='constrained');ax.barh(top.input,top.rmse_increase_mean,xerr=top.rmse_increase_sd,color=TEAL,capsize=2)
    ax.set(xlabel='Increase in held-out RMSE of log(price)',title=f'{TITLE[topic]} | permutation importance of raw input columns');savefig(f'{topic}_importance')
    positioning_figure(topic,position,bp)
    err=pd.DataFrame({'name':names.loc[te].values,'actual':yte.to_numpy(),'predicted':p,'error_pct':ratio}).assign(abs_log=np.abs(np.log(p/yte.to_numpy())))
    worst=err.nlargest(5,'abs_log');trimmed=err.nsmallest(len(err)-2,'abs_log')
    corr_top=corr.head(6).to_dict()
    result={'audit':audit,'selected_model':chosen,'metrics':rows,'cleaning_ablation':policy_rows,'scale_ablation':scale_rows,
        'split_ablation':split_rows,'brand_ablation':brand_rows,'top_correlations':corr_top,'ridge_alpha_ablation':RIDGE_ALPHA,
        'baseline_improvement_pct':100*(rows[0]['test_rmse_log']-sel['test_rmse_log'])/rows[0]['test_rmse_log'],
        'importance_top':imp.head(5).to_dict('records'),'brand_premium':bp.to_dict('records'),
        'positioning_counts':position.position.value_counts().to_dict(),
        'positioning_top_above':position.nlargest(5,'premium_pct')[['name','brand','actual','spec_estimate','premium_pct']].to_dict('records'),
        'positioning_top_below':position.nsmallest(5,'premium_pct')[['name','brand','actual','spec_estimate','premium_pct']].to_dict('records'),
        'positioning_oof_rmse_log':root_mean_squared_error(np.log(y),np.log(oof)),
        'feature_counts':{'numeric':len(num),'categorical':len(cat)},'currency':cur,
        'largest_test_errors':worst.drop(columns='abs_log').to_dict('records'),
        'test_rmse_log_without_2_largest':float(np.sqrt(np.mean(trimmed.abs_log**2)))}
    if topic=='phone':result['clustering']=cluster_phones(x,y,position)
    print(topic,'finished',round(time.monotonic()-start,1),'s',flush=True)
    return result


def positioning_figure(topic,position,bp):
    cur=CURRENCY[topic];top=position.brand.value_counts().head(7).index.tolist()
    fig,ax=plt.subplots(figsize=(11,6.6),layout='constrained')
    rest=position[~position.brand.isin(top)]
    ax.scatter(rest.spec_estimate,rest.actual,s=14,color=GRAYC,alpha=.45,label='Other brands')
    for c,b in zip(PALETTE,top):
        g=position[position.brand.eq(b)];ax.scatter(g.spec_estimate,g.actual,s=16,alpha=.7,color=c,label=f'{b} (n={len(g)})')
    lo=min(position.spec_estimate.min(),position.actual.min())*.85;hi=max(position.spec_estimate.max(),position.actual.max())*1.15
    line=np.geomspace(lo,hi,50)
    ax.plot(line,line,color=INK,lw=1.2,label='Actual = spec estimate');ax.fill_between(line,line*.8,line*1.25,color=TEAL,alpha=.08,label='Near spec price (-20% .. +25%)')
    ax.set_xscale('log');ax.set_yscale('log');plain_log(ax);ax.set(xlim=(lo,hi),ylim=(lo,hi),xlabel=f'Spec-only estimated price ({cur}, out-of-fold)',ylabel=f'Actual price ({cur})',
        title=f'{TITLE[topic]} market positioning | above the band = priced above what the specs explain')
    uniq=position.assign(base=position['name'].str.replace(r'\s*\(.*$','',regex=True)).sort_values('premium_pct')
    picks=pd.concat([uniq.drop_duplicates('base',keep='last').nlargest(5,'premium_pct'),uniq.drop_duplicates('base',keep='first').nsmallest(5,'premium_pct')])
    # Callouts stacked in the empty corners (upper-left = above specs, lower-right = below specs) with leader lines.
    above=picks[picks.premium_pct>0].sort_values('actual',ascending=False);below=picks[picks.premium_pct<0].sort_values('actual',ascending=False)
    for j,(_,r) in enumerate(above.iterrows()):
        ax.annotate(f"{short(r['name'],34)}  {r.premium_pct:+.0f}%",(r.spec_estimate,r.actual),xytext=(.03,.72-.045*j),textcoords='axes fraction',
            fontsize=8,color=RED,ha='left',va='center',arrowprops={'arrowstyle':'-','color':RED,'lw':.5,'alpha':.6})
    for j,(_,r) in enumerate(below.iterrows()):
        ax.annotate(f"{short(r['name'],34)}  {r.premium_pct:+.0f}%",(r.spec_estimate,r.actual),xytext=(.97,.30-.045*j),textcoords='axes fraction',
            fontsize=8,color=BLUE,ha='right',va='center',arrowprops={'arrowstyle':'-','color':BLUE,'lw':.5,'alpha':.6})
    ax.legend(fontsize=8,loc='upper left',ncol=2,frameon=False);savefig(f'{topic}_positioning')
    fig,ax=plt.subplots(figsize=(8.5,max(3.2,.42*len(bp)+1)),layout='constrained')
    yy=np.arange(len(bp));colors=[RED if v>0 else BLUE for v in bp.median_premium_pct]
    ax.barh(yy,bp.median_premium_pct,color=colors,alpha=.85)
    ax.errorbar(bp.median_premium_pct,yy,xerr=[bp.median_premium_pct-bp.ci_low_pct,bp.ci_high_pct-bp.median_premium_pct],fmt='none',color=INK,capsize=3)
    ax.set_yticks(yy,[f'{b} (n={n})' for b,n in zip(bp.brand,bp.n)]);ax.axvline(0,color=INK,lw=1)
    ax.set(xlabel='Median price vs spec-only estimate (%)  |  95% bootstrap CI',title=f'{TITLE[topic]} | brand premium after controlling for specs')
    savefig(f'{topic}_brand_premium')


SEGMENT_SPECS=['ram_gb','storage_gb','refresh_hz','processor_speed','fast_charging_w','is_5g','res_short','ppi','rear_mp']


def segment_pipeline():
    """Core hardware specs only (no price, no brand): log1p -> median -> StandardScaler -> K-means input."""
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import FunctionTransformer,StandardScaler
    from sklearn.impute import SimpleImputer
    from preprocessing import SpecCleaner
    numeric=Pipeline([('log1p',FunctionTransformer(np.log1p,feature_names_out='one-to-one')),
        ('imputer',SimpleImputer(strategy='median')),('scaler',StandardScaler())])
    return Pipeline([('cleaner',SpecCleaner('phone')),('columns',ColumnTransformer([('specs',numeric,SEGMENT_SPECS)],remainder='drop'))])


def cluster_phones(x,y,position):
    """Unsupervised market segments from specs only. Fitted on all phones because it is descriptive, not evaluated."""
    print('phone clustering',flush=True)
    pre=segment_pipeline();z=pre.fit_transform(x)
    curves=[];models={}
    for k in range(2,8):
        km=KMeans(n_clusters=k,n_init=20,random_state=SEED).fit(z);models[k]=km
        curves.append({'k':k,'inertia':km.inertia_,'silhouette':silhouette_score(z,km.labels_)})
    cdf=pd.DataFrame(curves);save_table('phone_cluster_selection',cdf)
    # Declared rule: k=2 only splits "4G vs 5G"; a market reading needs >=3 segments, so pick best silhouette for k>=3.
    k=int(cdf[cdf.k>=3].sort_values('silhouette',ascending=False).iloc[0].k);km=models[k]
    order=pd.Series(np.log(y.to_numpy())).groupby(km.labels_).median().sort_values().index
    relabel={int(old):new for new,old in enumerate(order)};labels=np.array([relabel[int(v)] for v in km.labels_])
    joblib.dump({'pipeline':Pipeline([('preprocess',pre),('model',km)]),'relabel':relabel},OUT/'models'/'phone_segmenter.joblib',compress=3)
    pca=PCA(n_components=2,random_state=SEED).fit(z);pcs=pca.transform(z)
    cleaned=clean_features(x,'phone')
    prof=cleaned[SEGMENT_SPECS+['battery_mah','screen_in']].assign(segment=labels,price=y.to_numpy())
    profile=prof.groupby('segment').median().assign(n=prof.groupby('segment').size(),share_5g=prof.groupby('segment').is_5g.mean(),
        median_premium_pct=position.set_index('row_id').loc[x.index,'premium_pct'].groupby(labels).median().to_numpy())
    save_table('phone_segment_profiles',profile,index=True)
    save_table('phone_segments',pd.DataFrame({'row_id':x.index,'segment':labels}))
    fig,axes=plt.subplots(1,2,figsize=(11,3.8),layout='constrained')
    axes[0].plot(cdf.k,cdf.inertia,'o-',color=BLUE);axes[0].set(xlabel='k',ylabel='Inertia',title='Elbow | 9 core specs (no price, no brand)')
    axes[1].plot(cdf.k,cdf.silhouette,'o-',color=TEAL);axes[1].axvline(k,ls='--',color=ORANGE);axes[1].set(xlabel='k',ylabel='Silhouette',title=f'Selected k={k} (best silhouette with k>=3)')
    savefig('phone_cluster_selection')
    fig,axes=plt.subplots(1,2,figsize=(12,4.4),layout='constrained')
    for s in range(k):
        m=labels==s;axes[0].scatter(pcs[m,0],pcs[m,1],s=12,alpha=.55,color=PALETTE[s],label=f'Segment {s} (n={m.sum()})')
    axes[0].set(xlabel=f'PC1 ({pca.explained_variance_ratio_[0]:.1%})',ylabel=f'PC2 ({pca.explained_variance_ratio_[1]:.1%})',title='K-means segments in PCA space');axes[0].legend(fontsize=8)
    axes[1].boxplot([y.to_numpy()[labels==s] for s in range(k)],tick_labels=[f'S{s}' for s in range(k)],showfliers=True,patch_artist=True,
        boxprops={'facecolor':'#DDEFEE'},medianprops={'color':INK})
    axes[1].set_yscale('log');plain_log(axes[1],'y');axes[1].set(xlabel='Spec segment (ordered by median price)',ylabel='Price (INR, log axis)',title='Price was NOT used to form segments')
    savefig('phone_segments')
    return {'selected_k':k,'features':SEGMENT_SPECS,'profile':profile.reset_index().to_dict('records'),'silhouette':float(cdf.set_index('k').loc[k,'silhouette']),'silhouette_k2':float(cdf.set_index('k').loc[2,'silhouette']),
        'pca_variance_explained':pca.explained_variance_ratio_.tolist(),'segment_sizes':np.bincount(labels).tolist(),
        'segment_median_price':[float(np.median(y.to_numpy()[labels==s])) for s in range(k)],
        'price_eta_squared':float(1-sum(((np.log(y.to_numpy()[labels==s])-np.log(y.to_numpy()[labels==s]).mean())**2).sum() for s in range(k))/((np.log(y)-np.log(y).mean())**2).sum())}


def main():
    for folder in [FIG,TAB,OUT/'models',ROOT/'data'/'cleaned']:folder.mkdir(parents=True,exist_ok=True)
    results={'version':'tech-pricing-v3','seed':SEED,'cv_folds':5}
    with threadpool_limits(limits=1):
        for topic in ['laptop','phone']:
            results[topic]=run_topic(topic);dump(OUT/f'{topic}_results.json',results[topic])
    results['environment']={'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,
        'scikit_learn':sklearn.__version__,'matplotlib':matplotlib.__version__}
    dump(OUT/'results.json',results);dump(OUT/'cleaning_audit.json',{t:results[t]['audit'] for t in ['laptop','phone']})
    print('All experiments finished.',flush=True)
    return results

if __name__=='__main__':main()
