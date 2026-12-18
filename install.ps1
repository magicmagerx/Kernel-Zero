# Kern0 (K0 v3.1) Windows Installer
$ErrorActionPreference = "Stop"

$InstallDir = Join-Path $env:LOCALAPPDATA "Programs\Kern0"
$LibDir = Join-Path $InstallDir "libs"
New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
New-Item -ItemType Directory -Force -Path $LibDir | Out-Null

$LocalManifest = Join-Path $PSScriptRoot "compiler\k0c\Cargo.toml"
if (Test-Path $LocalManifest) {
    Write-Host "[Kern0] Building from local repository..."
    cargo build --release --manifest-path $LocalManifest
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    $BinDir = Join-Path $PSScriptRoot "compiler\k0c\target\release"
    Copy-Item (Join-Path $BinDir "k0.exe") $InstallDir -Force
    Copy-Item (Join-Path $BinDir "k0c.exe") $InstallDir -Force
    $LocalLibs = Join-Path $PSScriptRoot "libs\*.k0lib"
    if (Test-Path $LocalLibs) {
        Copy-Item $LocalLibs $LibDir -Force
    }
} else {
    Write-Host "[Kern0] Downloading latest Kern0 release..."
    $ZipPath = Join-Path $env:TEMP "kern0-win-x64.zip"
    Invoke-WebRequest -Uri "https://github.com/magicmagerx/Kernel-Zero/releases/latest/download/kern0-win-x64.zip" -OutFile $ZipPath
    Expand-Archive -Path $ZipPath -DestinationPath $InstallDir -Force
    Remove-Item $ZipPath -Force
}

$UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
if (-not ($UserPath -split ";" | Where-Object { $_ -eq $InstallDir })) {
    [Environment]::SetEnvironmentVariable("Path", "$UserPath;$InstallDir", "User")
    Write-Host "[Kern0] Added $InstallDir to User PATH (restart terminal to pick up)."
}

Write-Host "[Kern0] Installed to $InstallDir"
Write-Host "  Quickstart: k0 init . ; k0 mcp ."
