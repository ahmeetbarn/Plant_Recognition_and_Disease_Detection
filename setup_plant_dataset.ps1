param(
    [string]$ArchivePath = "C:\Users\ahmee\Downloads\archive (5).zip"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$DataDir = Join-Path $ProjectRoot "data"
$Target = Join-Path $DataDir "plant_archive.zip"

New-Item -ItemType Directory -Force -Path $DataDir | Out-Null
Copy-Item -LiteralPath $ArchivePath -Destination $Target -Force
Write-Host "Plant recognition dataset copied to $Target"
