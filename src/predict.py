"""Predict from raw-scale CSVs with saved mixed-type cleaning pipelines."""
from __future__ import annotations
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from preprocessing import snake,AMES_NUMERIC,ADULT_NUMERIC

ROOT=Path(__file__).resolve().parents[1]
MODELS={'ames':'ames_regressor.joblib','ames-clipped':'ames_clipping_ablation.joblib',
 'adult':'adult_classifier.joblib','adult-cluster':'adult_clusterer.joblib'}


def predict(task,frame):
    if task not in MODELS:raise ValueError(f'Unknown task {task}')
    model=joblib.load(ROOT/'outputs'/'models'/MODELS[task])
    names=list(model.feature_names_in_)
    frame=frame.copy();frame.columns=[snake(c) for c in frame.columns]
    if frame.columns.duplicated().any():raise ValueError('Duplicate column names after normalization')
    missing=sorted(set(names)-set(frame.columns))
    extra=sorted(set(frame.columns)-set(names)-{'row_id','target','income','saleprice','order','pid'})
    if missing or extra:raise ValueError(f'CSV schema mismatch. Missing: {missing}; unexpected: {extra}')
    if frame.empty:raise ValueError('No input rows')
    x=frame[names]
    for col in AMES_NUMERIC if task.startswith('ames') else ADULT_NUMERIC:
        if np.isinf(pd.to_numeric(x[col],errors='coerce').to_numpy(dtype=float)).any():
            raise ValueError(f'Infinite values in {col}')
    ids=frame.row_id.to_numpy() if 'row_id' in frame else frame.index.to_numpy()
    result=pd.DataFrame({'row_id':ids,'prediction':model.predict(x)})
    if task=='adult':
        for label,prob in zip(model.classes_,model.predict_proba(x).T):result[f'probability_class_{label}']=prob
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task',choices=list(MODELS),required=True)
    parser.add_argument('--input',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    # Preserve literal NA / None and blanks; SchemaCleaner owns their source-specific meaning.
    result=predict(args.task,pd.read_csv(args.input,keep_default_na=False))
    args.output.parent.mkdir(parents=True,exist_ok=True);result.to_csv(args.output,index=False,encoding='utf-8-sig')
    print(f'{args.task}: {len(result)} predictions -> {args.output}')

if __name__=='__main__':main()
