# Build the Windows installer from a release plugin archive and CLI archive.
# Run from the repository root:
#   powershell -ExecutionPolicy Bypass -File installers\win\build_installer.ps1 -Version 1.1.0 -Dist dist
# -Dist holds FabiocolorDeflicker-<version>-windows-x64.zip (tools\build_plugin.py) and
# FabiocolorDeflickerCLI-<version>-windows-x64.zip (tools\package_cli.py). The installer
# is written next to them. Needs Inno Setup 6 (iscc).
param(
    [Parameter(Mandatory = $true)][string]$Version,
    [Parameter(Mandatory = $true)][string]$Dist
)
$ErrorActionPreference = "Stop"
$dist = Resolve-Path $Dist
$iscc = Get-Command iscc -ErrorAction SilentlyContinue
if (-not $iscc) {
    foreach ($candidate in @("${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe", "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe")) {
        if (Test-Path $candidate) { $iscc = Get-Item $candidate; break }
    }
}
if (-not $iscc) { throw "Inno Setup (iscc) not found. Install it from https://jrsoftware.org/isinfo.php" }

$stage = Join-Path ([IO.Path]::GetTempPath()) ("fcd-installer-" + [guid]::NewGuid())
New-Item -ItemType Directory $stage | Out-Null
try {
    Expand-Archive (Join-Path $dist "FabiocolorDeflicker-$Version-windows-x64.zip") (Join-Path $stage "plugin")
    Expand-Archive (Join-Path $dist "FabiocolorDeflickerCLI-$Version-windows-x64.zip") (Join-Path $stage "cli")
    $bundle = Join-Path $stage "plugin\FabiocolorDeflicker.ofx.bundle"
    $cli = Join-Path $stage "cli\FabiocolorDeflickerCLI-$Version-windows-x64"
    if (-not (Test-Path (Join-Path $bundle "Contents\Win64\FabiocolorDeflicker.ofx"))) { throw "Plugin not found in $bundle" }
    if (-not (Test-Path (Join-Path $cli "fabiocolor-deflicker.exe"))) { throw "Command line not found in $cli" }
    $path = if ($iscc.Source) { $iscc.Source } else { $iscc.FullName }
    & $path "/DMyAppVersion=$Version" "/DBundleDir=$bundle" "/DCliDir=$cli" "/DOutputDir=$dist" (Join-Path $PSScriptRoot "FabiocolorDeflicker.iss")
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
} finally {
    Remove-Item $stage -Recurse -Force
}
