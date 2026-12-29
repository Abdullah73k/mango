# Download Mango's open-source ONNX detection models into %LOCALAPPDATA%\mango\models.
param(
    [string]$OutDir = ""
)

$ErrorActionPreference = "Stop"

if (-not $OutDir) {
    if ($env:MANGO_MODELS) {
        $OutDir = $env:MANGO_MODELS
    } elseif ($env:LOCALAPPDATA) {
        $OutDir = Join-Path $env:LOCALAPPDATA "mango\models"
    } else {
        $OutDir = Join-Path $HOME ".cache\mango\models"
    }
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
Write-Host "Downloading Mango ONNX models into $OutDir ..."

$models = @(
    @{ Name = "anime_rating_mnv3_v1_384.onnx"; Url = "https://huggingface.co/deepghs/anime_rating/resolve/main/mobilenetv3_v1_pruned_ls0.1/model.onnx" },
    @{ Name = "booru_yolov8s_aa11.onnx";       Url = "https://huggingface.co/deepghs/booru_yolo/resolve/main/yolov8s_aa11/model.onnx" },
    @{ Name = "nevermore_v2_big_640.onnx";     Url = "https://huggingface.co/kinkyrvn/nevermore/resolve/main/det_v2_big/det_v2_big_640.onnx" },
    @{ Name = "marco_balloon_v8n_480.onnx";    Url = "https://huggingface.co/marco0antonio/Manga-Balloon-Detector/resolve/main/yolo.onnx" },
    @{ Name = "manga109_yolo11n.onnx";         Url = "https://huggingface.co/deepghs/manga109_yolo/resolve/main/v2023.12.07_n_yv11/model.onnx" }
)

foreach ($m in $models) {
    $dst = Join-Path $OutDir $m.Name
    Write-Host "  -> $($m.Name)"
    Invoke-WebRequest -Uri $m.Url -OutFile $dst -UseBasicParsing
}

Get-ChildItem -Path $OutDir -Filter *.onnx | Format-Table Name, @{Label="MB"; Expression={[math]::Round($_.Length / 1MB, 1)}} -AutoSize
Write-Host "Done. Models are ready in $OutDir"
