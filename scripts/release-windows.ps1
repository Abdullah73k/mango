# Build and package Mango installers for Windows x86_64 (.zip + Inno Setup -setup.exe + SHA256SUMS.txt).
#
# Usage:
#   powershell -File scripts/release-windows.ps1 [-SkipBuild] [-OutDir dist\release]
param(
    [switch]$SkipBuild,
    [string]$OutDir = ""
)

$ErrorActionPreference = "Stop"

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if (-not $OutDir) {
    $OutDir = Join-Path $Root "dist\release"
}
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$OutDir = (Resolve-Path $OutDir).Path

$pkgText = Get-Content -Raw (Join-Path $Root "package.blood")
$verMatch = [regex]::Match($pkgText, '(?m)^\s*version:\s*"([^"]+)"')
$Version = if ($env:MANGO_VERSION) { $env:MANGO_VERSION } elseif ($verMatch.Success) { $verMatch.Groups[1].Value } else { "0.3.0" }

$DistDir = Join-Path $Root "dist"
New-Item -ItemType Directory -Force -Path $DistDir | Out-Null
$BuiltExe = Join-Path $DistDir "mango.exe"

if (-not $SkipBuild) {
    Write-Host "==> Building release binary (Mango $Version windows-x86_64)..."
    Push-Location $Root
    try {
        & blood build --release -o $BuiltExe
        if ($LASTEXITCODE -ne 0) { throw "blood build failed with exit code $LASTEXITCODE" }
    } finally {
        Pop-Location
    }
}

if (-not (Test-Path $BuiltExe)) {
    throw "Missing built executable: $BuiltExe"
}

$StageDir = Join-Path $DistDir "windows-stage"
if (Test-Path $StageDir) { Remove-Item -Recurse -Force $StageDir }
New-Item -ItemType Directory -Force -Path (Join-Path $StageDir "resources\icons") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $StageDir "scripts") | Out-Null

$OrtDll = Join-Path $Root "vendor\onnxruntime\lib\onnxruntime.dll"
if (-not (Test-Path $OrtDll)) {
    throw "Missing $OrtDll (download onnxruntime-win-x64 into vendor\onnxruntime first)"
}

Copy-Item $BuiltExe (Join-Path $StageDir "mango.exe")
Copy-Item $OrtDll (Join-Path $StageDir "onnxruntime.dll")
$OrtProvDll = Join-Path $Root "vendor\onnxruntime\lib\onnxruntime_providers_shared.dll"
if (Test-Path $OrtProvDll) {
    Copy-Item $OrtProvDll (Join-Path $StageDir "onnxruntime_providers_shared.dll")
}
$LogoPng = Join-Path $Root "assets\logo_128.png"
if (Test-Path $LogoPng) {
    Copy-Item $LogoPng (Join-Path $StageDir "resources\icons\logo_128.png")
}
Copy-Item (Join-Path $Root "scripts\fetch_models.ps1") (Join-Path $StageDir "scripts\fetch_models.ps1")

Write-Host "==> Smoke-testing staged mango.exe --version..."
& (Join-Path $StageDir "mango.exe") --version
if ($LASTEXITCODE -ne 0) { throw "mango.exe --version failed with exit code $LASTEXITCODE" }

$ZipName = "Mango-$Version-windows-x86_64.zip"
$ZipOut = Join-Path $OutDir $ZipName
if (Test-Path $ZipOut) { Remove-Item -Force $ZipOut }

Write-Host "==> Creating $ZipName..."
Compress-Archive -Path (Join-Path $StageDir "*") -DestinationPath $ZipOut -CompressionLevel Optimal

$Artifacts = @($ZipName)

# Build Inno Setup installer when iscc is available (preinstalled on GitHub Actions windows-latest)
$IsccPath = $null
$IsccCmd = Get-Command iscc -ErrorAction SilentlyContinue
if ($IsccCmd) {
    $IsccPath = $IsccCmd.Source
} else {
    $DefaultIscc = "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe"
    if (Test-Path $DefaultIscc) { $IsccPath = $DefaultIscc }
}

if ($IsccPath) {
    $IssPath = Join-Path $Root "packaging\windows\mango.iss"
    $IconFile = Join-Path $Root "assets\AppIcon.ico"
    Write-Host "==> Creating Mango-$Version-windows-x86_64-setup.exe..."
    & $IsccPath `
        "/DAppVersion=$Version" `
        "/DStageDir=$StageDir" `
        "/DOutputDir=$OutDir" `
        "/DIconFile=$IconFile" `
        $IssPath
    if ($LASTEXITCODE -ne 0) { throw "iscc failed with exit code $LASTEXITCODE" }
    $Artifacts += "Mango-$Version-windows-x86_64-setup.exe"
} else {
    Write-Warning "Inno Setup (iscc) not found; skipping -setup.exe installer (portable .zip created)."
}

Write-Host "==> Writing SHA256SUMS.txt..."
$SumsOut = Join-Path $OutDir "SHA256SUMS.txt"
$Lines = foreach ($a in $Artifacts) {
    $hash = (Get-FileHash -Algorithm SHA256 (Join-Path $OutDir $a)).Hash.ToLowerInvariant()
    "$hash  $a"
}
[System.IO.File]::WriteAllLines($SumsOut, $Lines)

Get-Content $SumsOut
Write-Host "==> Windows release artifacts ready in $OutDir"
