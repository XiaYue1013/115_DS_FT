"""Rebuild the tech product spec-to-price project offline from bundled original sources."""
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


SHEETS={'筆電清理事件':'laptop_cleaning_events','筆電字串解析稽核':'laptop_parse_audit','手機清理事件':'phone_cleaning_events',
 '手機空白彙總':'phone_missingness','筆電清理消融':'laptop_cleaning_ablation','手機清理消融':'phone_cleaning_ablation',
 '筆電市場定位':'laptop_positioning','手機市場定位':'phone_positioning','筆電品牌溢價':'laptop_brand_premium',
 '手機品牌溢價':'phone_brand_premium','手機規格區隔':'phone_segment_profiles'}


def supplements():
    import pandas as pd
    sys.path.insert(0,str(ROOT/'src'))
    from predict import predict
    r=json.loads((ROOT/'outputs'/'results.json').read_text(encoding='utf-8'))
    (ROOT/'data'/'examples').mkdir(exist_ok=True);(ROOT/'outputs'/'examples').mkdir(exist_ok=True)
    for topic,tasks in [('laptop',['laptop','laptop-value']),('phone',['phone','phone-value','phone-segment'])]:
        frame=pd.read_csv(ROOT/'data'/f'{topic}.csv',dtype=str,keep_default_na=False).set_index('row_id')
        ids=pd.read_csv(ROOT/'outputs'/'tables'/f'{topic}_predictions.csv',dtype=str).row_id.head(5)
        examples=frame.loc[ids].rename(columns={'target':'price'}).reset_index()
        examples.to_csv(ROOT/'data'/'examples'/f'{topic}_new.csv',index=False)
        for task in tasks:predict(task,examples).to_csv(ROOT/'outputs'/'examples'/f'{task}_predictions.csv',index=False)
    original={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'data'/'raw').iterdir() if p.is_file()}
    (ROOT/'data'/'source_checksums.json').write_text(json.dumps(original,indent=2)+'\n', encoding='utf-8')
    with pd.ExcelWriter(ROOT/'deliverables'/'資料清理前後對照.xlsx',engine='xlsxwriter') as writer:
        for sheet,name in SHEETS.items():
            df=pd.read_csv(ROOT/'outputs'/'tables'/(name+'.csv'),keep_default_na=False)
            df.to_excel(writer,sheet_name=sheet,index=False)
            ws=writer.sheets[sheet];ws.freeze_panes(1,0);ws.autofilter(0,0,len(df),len(df.columns)-1);ws.set_column(0,len(df.columns)-1,20)
    a=r['laptop']['audit'];b=r['phone']['audit']
    lines=['# 真實資料清理摘要','所有問題來自原始公開資料，沒有注入人造雜訊。\n',
     '## 筆電 Laptop Price（EUR）',f"- 原始 {a['raw_rows']:,} 筆、{a['raw_columns']} 欄；10 個原始輸入欄。",
     f"- 移除完全重複（含價格）的爬取列 {a['duplicate_rows_removed']} 筆，剩 {a['rows_after_dedup']:,} 筆；規格相同但價格不同的 {a['same_spec_different_price_rows']} 列保留。",
     f"- RAM／重量／儲存／螢幕／CPU／GPU／OS 字串全部解析，失敗 {a['parse_failures']} 筆；名稱變體 {a['name_variant_events']} 筆（含 GTX 960<U+039C>、誤標 GTX 940MX、Mac OS X）。",
     f"- 依品牌＋產品線分組切分：訓練 {a['n_train']:,}、測試 {a['n_test']}。\n",
     '## 智慧型手機（INR）',f"- 原始 {b['raw_rows']} 筆；空白 {b['raw_blank_cells']} 格。",
     f"- 快充空白且標示無快充 → 0 W：{b['fast_charging_zero_w']}；有快充但瓦數未知 → 缺值：{b['fast_charging_unknown']}。",
     f"- 解析度寬高對調 {b['resolution_swapped_rows']} 支；晶片名稱合併 {b['chip_line_merges']} 筆；待補值格數 {b['generic_missing_cells']} → {b['semantic_missing_cells']}。",
     f"- avg_rating 不是硬體規格，排除；依基本機型分組切分：訓練 {b['n_train']}、測試 {b['n_test']}。\n",
     '## 如何檢查','- 開啟「資料清理前後對照.xlsx」篩選逐筆事件、解析稽核、消融、市場定位與品牌溢價。',
     '- 原始檔在 data/raw（附下載來源與 SHA-256）；固定規則解析後資料在 data/cleaned。','- 補值、縮放只在每折訓練資料內學習；細節見 Word／PPT 與 src。']
    (ROOT/'deliverables'/'資料清理摘要.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def package():
    files=[]
    for folder in ['src','data','outputs','deliverables']:
        files.extend(p for p in (ROOT/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and 'previews' not in p.parts)
    files.extend(ROOT/name for name in ['README.md','requirements.txt','requirements-lock.txt','run_all.py','run_all.sh','run_all.bat','run_all.ps1','HANDOFF.md','readme.pptx','.gitignore'] if (ROOT/name).exists())
    files=sorted(files);manifest={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    sums=ROOT/'SHA256SUMS.json';sums.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n', encoding='utf-8')
    archive=ROOT/'期末專題完整繳交.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in [*files,sums]:z.write(p,'期末專題/'+str(p.relative_to(ROOT)))
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    print(f'Packaged {len(files)} verified files: {archive.stat().st_size/1024/1024:.2f} MiB')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--documents-only',action='store_true');parser.add_argument('--skip-pdf',action='store_true')
    args=parser.parse_args()
    if not args.documents_only:run(sys.executable,'src/analysis.py');run(sys.executable,'src/extra_topics.py')
    (ROOT/'deliverables').mkdir(exist_ok=True)
    run(sys.executable,'src/documents.py');supplements()
    if not args.skip_pdf:
        office=shutil.which('libreoffice') or shutil.which('soffice')
        if office:
            profile=(ROOT/'.cache'/'lo-final-v2').resolve().as_uri()
            for name in ['期末專題報告.docx','期末專題簡報.pptx']:
                run(office,'-env:UserInstallation='+profile,'--headless','--convert-to','pdf','--outdir',ROOT/'deliverables',ROOT/'deliverables'/name)
        else:print('LibreOffice unavailable; required DOCX/PPTX are complete, PDF skipped.')
    run(sys.executable,'src/verify.py');package()
    print('Tech pricing project complete.')

if __name__=='__main__':main()
