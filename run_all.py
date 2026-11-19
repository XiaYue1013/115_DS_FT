"""Rebuild the complete real-dirty-data project offline from bundled original sources."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

ROOT=Path(__file__).resolve().parent


def run(*args):subprocess.run([str(a) for a in args],cwd=ROOT,check=True)


def supplements():
    import pandas as pd
    sys.path.insert(0,str(ROOT/'src'))
    from predict import predict
    r=json.loads((ROOT/'outputs'/'results.json').read_text())
    for topic in ['ames','adult']:
        frame=pd.read_csv(ROOT/'data'/f'{topic}.csv',dtype=str,keep_default_na=False).set_index('row_id')
        predictions=pd.read_csv(ROOT/'outputs'/'tables'/f'{topic}_predictions.csv',dtype=str)
        examples=frame.loc[predictions.row_id.head(5)].drop(columns='target').reset_index()
        (ROOT/'data'/'examples').mkdir(exist_ok=True);(ROOT/'outputs'/'examples').mkdir(exist_ok=True)
        examples.to_csv(ROOT/'data'/'examples'/f'{topic}_new.csv',index=False)
        predict(topic,examples).to_csv(ROOT/'outputs'/'examples'/f'{topic}_predictions.csv',index=False)
    original={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'data'/'raw').iterdir() if p.is_file()}
    (ROOT/'data'/'source_checksums.json').write_text(json.dumps(original,indent=2)+'\n')
    # An Excel workbook makes real cleaning counts and before/after examples easy to review.
    sheets={'Ames缺值彙總':'ames_missingness','Ames逐筆事件':'ames_cleaning_events',
        'Adult缺值彙總':'adult_missingness','Adult逐筆事件':'adult_cleaning_events','空白修正彙總':'adult_whitespace_audit',
        'Ames清理消融':'ames_cleaning_ablation','Adult清理消融':'adult_cleaning_ablation','KNN數值轉換對照':'adult_scale_ablation'}
    with pd.ExcelWriter(ROOT/'deliverables'/'資料清理前後對照.xlsx',engine='xlsxwriter') as writer:
        for sheet,name in sheets.items():
            df=pd.read_csv(ROOT/'outputs'/'tables'/(name+'.csv'),keep_default_na=False)
            df.to_excel(writer,sheet_name=sheet,index=False)
            ws=writer.sheets[sheet];ws.freeze_panes(1,0);ws.autofilter(0,0,len(df),len(df.columns)-1);ws.set_column(0,len(df.columns)-1,22)
        exclusions=pd.read_csv(ROOT/'data'/'adult_split.csv',keep_default_na=False)
        exclusions=exclusions.loc[exclusions['split'].eq('excluded')]
        exclusions.to_excel(writer,sheet_name='Adult排除列明細',index=False)
        ws=writer.sheets['Adult排除列明細'];ws.freeze_panes(1,0)
        ws.autofilter(0,0,len(exclusions),len(exclusions.columns)-1);ws.set_column(0,len(exclusions.columns)-1,25)
    lines=['# 真實資料清理摘要','所有問題來自原始公開資料，沒有注入人造雜訊。\n']
    a=r['ames']['audit'];b=r['adult']['audit']
    lines+=['## Ames 房價',f"- 原始 {a['raw_rows']:,} 筆、82 欄；79 個模型輸入。",f"- {a['raw_marker_cells']:,} 個空白／NA：{a['documented_absence_cells']:,} 個依字典及數量核對改為無設施。",f"- 2 個超出預定年份界線的格子改缺值；包括車庫年 2207。",f"- 規則處理後 {a['remaining_missing_cells']} 格待補值；沒有刪掉交易。",'- 中位數、缺失指標、縮放與截尾界線只由各訓練折估計。\n','## Adult 收入分類',f"- 原始 {b['raw_rows']:,} 筆；{b['missing_cells']:,} 個 ? → 缺值。",f"- 首尾空白修正 {b['trimmed_cells']:,} 格；測試標籤 {b['test_labels_normalized']:,} 個移除句點。",f"- 來源內重複移除訓練 {b['train_duplicate_rows']}、測試 {b['test_duplicate_rows']}；跨集合輸入相同另排除 {b['cross_split_overlap_removed']}。",f"- 最終訓練 {b['n_train']:,}、測試 {b['n_test']:,}；未按缺值或錯誤預測刪除測試案例。",'- 大量空白以欄位彙總；缺值、標籤與列排除有逐筆重大事件紀錄。\n','## 如何檢查','- 開啟「資料清理前後對照.xlsx」看篩選、逐筆前後值及策略對照。','- 原始檔在 data/raw；處理後（尚未學習式補值）資料在 data/cleaned。','- 清理消融固定相同模型與測試分母；不是所有清理都使分數改善。','- 詳細規則、CV 與限制在 Word／PPT；原始碼在 src。']
    (ROOT/'deliverables'/'資料清理摘要.md').write_text('\n'.join(lines)+'\n')


def package():
    files=[]
    for folder in ['src','data','outputs','deliverables']:
        files.extend(p for p in (ROOT/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and 'previews' not in p.parts)
    files.extend(ROOT/name for name in ['README.md','requirements.txt','requirements-lock.txt','run_all.py','readme.pptx','.gitignore'] if (ROOT/name).exists())
    files=sorted(files);manifest={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    sums=ROOT/'SHA256SUMS.json';sums.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    archive=ROOT/'期末專題完整繳交.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in [*files,sums]:z.write(p,'期末專題/'+str(p.relative_to(ROOT)))
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    print(f'Packaged {len(files)} verified files: {archive.stat().st_size/1024/1024:.2f} MiB')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--documents-only',action='store_true');parser.add_argument('--skip-pdf',action='store_true')
    args=parser.parse_args()
    if not args.documents_only:run(sys.executable,'src/analysis.py')
    (ROOT/'deliverables').mkdir(exist_ok=True)
    run(sys.executable,'src/documents.py');supplements()
    if not args.skip_pdf:
        office=shutil.which('libreoffice') or shutil.which('soffice')
        if office:
            profile=(ROOT/'.cache'/'lo-final-v2').resolve().as_uri()
            for name in ['期末專題報告.docx','期末專題簡報.pptx','期末專題簡報_上台版.pptx']:
                run(office,'-env:UserInstallation='+profile,'--headless','--convert-to','pdf','--outdir',ROOT/'deliverables',ROOT/'deliverables'/name)
        else:print('LibreOffice unavailable; required DOCX/PPTX are complete, PDF skipped.')
    run(sys.executable,'src/verify.py');package()
    print('Dirty-data project complete.')

if __name__=='__main__':main()
