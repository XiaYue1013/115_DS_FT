# Windows PowerShell：建立虛擬環境、安裝套件並重現完整專題。用法：.\run_all.ps1 [run_all.py 的參數，例如 --skip-pdf]
Set-Location $PSScriptRoot
$env:PYTHONIOENCODING = "utf-8"
$venv = '.venv'
$py = "$venv\Scripts\python.exe"
if ((Test-Path $venv) -and -not (Test-Path $py)) { $venv = '.venv-win'; $py = "$venv\Scripts\python.exe" }
if (-not (Test-Path $py)) { py -3 -m venv $venv; if ($LASTEXITCODE -ne 0) { python -m venv $venv } }
& $py -m pip install -q -r requirements.txt
& $py run_all.py @args
exit $LASTEXITCODE
