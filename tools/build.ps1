param([switch]$UniRec, [switch]$PaddleVL)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$python = Join-Path (Get-Location) '.venv\Scripts\python.exe'
$release = if ($PaddleVL) { 'v10.1' } elseif ($UniRec) { 'v10.1-unirec' } else { 'v10.1-core' }
$desktop = Join-Path (Get-Location) "output/$release/desktop"
$dest = [IO.Path]::GetFullPath((Join-Path $desktop 'FlowDoc'))
$extraFiles = @()
if ($UniRec -or $PaddleVL) {
    & $python -c "from flowdoc.unirec import check_files; check_files()"
    if ($LASTEXITCODE -ne 0) { throw 'UniRec model check failed' }
    foreach ($name in @('unirec_encoder.onnx','unirec_decoder.onnx','unirec_tokenizer_mapping.json')) {
        $extraFiles += @('--add-data', "$((Get-Location).Path)/models/unirec/${name}:models/unirec")
    }
}
if ($PaddleVL) {
    & $python -c "from tokenizers import Tokenizer; from flowdoc.paddle_vl import verify_files; verify_files()"
    if ($LASTEXITCODE -ne 0) { throw 'PaddleOCR-VL model check failed' }
    foreach ($name in @('vision_encoder.onnx','vision_encoder.onnx.data','tokenizer.json')) {
        $extraFiles += @('--add-data', "$((Get-Location).Path)/models/paddle_vl18/${name}:models/paddle_vl18")
    }
    foreach ($name in @('decoder_prefill.onnx','decoder_cached.onnx','decoder_cpu.weights','embedding.onnx')) {
        $extraFiles += @('--add-data', "$((Get-Location).Path)/models/paddle_vl18/u8/${name}:models/paddle_vl18/u8")
    }
    $extraFiles += @('--collect-all', 'tokenizers')
}
if ((Get-Process -Name FlowDoc -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq (Join-Path $dest 'FlowDoc.exe') })) {
    throw 'The target application is running. Build into a different directory.'
}
& $python -c "from flowdoc.inference import HASHES, verified; [verified(k) for k in HASHES]"
if ($LASTEXITCODE -ne 0) { throw 'Offline model check failed' }
& $python -m PyInstaller --noconfirm --onedir --windowed --name FlowDoc --noupx `
    --distpath $desktop --workpath "tmp/build-$release" --specpath tmp @extraFiles `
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
Copy-Item -LiteralPath 'tools/portable.md' -Destination (Join-Path $dest '使用说明.md')
