$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$python = Join-Path (Get-Location) '.venv\Scripts\python.exe'
$dest = [IO.Path]::GetFullPath((Join-Path (Get-Location) 'output/v7/desktop/FlowDoc'))
if ((Get-Process -Name FlowDoc -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq (Join-Path $dest 'FlowDoc.exe') })) {
    throw 'The target application is running. Build into a different directory.'
}
& $python -c "from flowdoc.inference import HASHES, verified; [verified(k) for k in HASHES]"
if ($LASTEXITCODE -ne 0) { throw 'Offline model check failed' }
& $python -m PyInstaller --noconfirm --onedir --windowed --name FlowDoc --noupx `
    --distpath output/v7/desktop --workpath tmp/build7 --specpath tmp `
    --add-data "$((Get-Location).Path)\models\det6\inference.onnx:models/det6" `
    --add-data "$((Get-Location).Path)\models\layout:models/layout" `
    --add-data "$((Get-Location).Path)\models\mfr\*.onnx:models/mfr" `
    --add-data "$((Get-Location).Path)\models\mfr\tokenizer.json:models/mfr" `
    --add-data "$((Get-Location).Path)\models\rec6\inference.onnx:models/rec6" `
    --add-data "$((Get-Location).Path)\models\rec6\inference.yml:models/rec6" `
    --add-data "$((Get-Location).Path)\models\wired\inference.onnx:models/wired" `
    --add-data "$((Get-Location).Path)\models\wireless\inference.onnx:models/wireless" `
    --collect-all rapidocr_onnxruntime --collect-binaries onnxruntime app.py
if ($LASTEXITCODE -ne 0) { throw 'PyInstaller build failed' }
Copy-Item -LiteralPath 'tools/portable.md' -Destination 'output/v7/desktop/FlowDoc/使用说明.md'
