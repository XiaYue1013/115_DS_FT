"""Predict prices, spec-based value premium and smartphone market segment from raw-format CSVs."""
from __future__ import annotations
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from preprocessing import LAPTOP_INPUTS,PHONE_INPUTS,snake

ROOT=Path(__file__).resolve().parents[1];MODELS=ROOT/'outputs'/'models'
TASKS={'laptop':'laptop','laptop-value':'laptop','phone':'phone','phone-value':'phone','phone-segment':'phone'}
META={'row_id','target','price','price_euros','product','model','laptop_id','avg_rating'}


def predict(task,frame):
    if task not in TASKS:raise ValueError(f'Unknown task {task}')
    topic=TASKS[task];inputs=LAPTOP_INPUTS if topic=='laptop' else PHONE_INPUTS
    frame=frame.copy();frame.columns=[snake(c) for c in frame.columns]
    if frame.columns.duplicated().any():raise ValueError('Duplicate column names after normalization')
    missing=sorted(set(inputs)-set(frame.columns));extra=sorted(set(frame.columns)-set(inputs)-META)
    if missing or extra:raise ValueError(f'CSV schema mismatch. Missing: {missing}; unexpected: {extra}')
    if frame.empty:raise ValueError('No input rows')
    # Raw spec strings are parsed by the saved pipeline; keep every cell as text exactly like the source files.
    x=frame[inputs].astype(str).replace({'nan':''})
    ids=frame.row_id.to_numpy() if 'row_id' in frame else np.arange(1,len(frame)+1)
    out=pd.DataFrame({'row_id':ids})
    if task==topic:
        out['predicted_price']=np.exp(joblib.load(MODELS/f'{topic}_regressor.joblib').predict(x))
    elif task.endswith('-value'):
        out['spec_estimate']=np.exp(joblib.load(MODELS/f'{topic}_spec_model.joblib').predict(x))
        price=next((c for c in ['price_euros','price','target'] if c in frame),None)
        if price:
            out['actual_price']=pd.to_numeric(frame[price],errors='coerce').to_numpy()
            out['premium_pct']=100*(out.actual_price/out.spec_estimate-1)
    else:
        seg=joblib.load(MODELS/'phone_segmenter.joblib')
        out['segment']=[seg['relabel'][int(v)] for v in seg['pipeline'].predict(x)]
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task',choices=list(TASKS),required=True)
    parser.add_argument('--input',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=predict(args.task,pd.read_csv(args.input,dtype=str,keep_default_na=False))
    args.output.parent.mkdir(parents=True,exist_ok=True);result.to_csv(args.output,index=False,encoding='utf-8-sig')
    print(f'{args.task}: {len(result)} rows -> {args.output}')

if __name__=='__main__':main()
