# Build the Windows installer on this computer: python\dist\RamanSuite-<version>.msi
#
#   powershell -ExecutionPolicy Bypass -File tools\build_msi.ps1
#   powershell -ExecutionPolicy Bypass -File tools\build_msi.ps1 -Version 2.0.1 -Repository owner/RamanSuite
#
# Briefcase brings its own Python and WiX; nothing else needs installing.
# -Fresh starts the app folder again (after a dependency changed).
#
# Qt has files nested deep enough that, under a long project folder, their
# paths pass Windows' 260-character limit. So the build runs from a spare
# drive letter mapped to this folder (subst), removed again at the end.
param(
    [string]$Version = "",
    [string]$Repository = "",
    [switch]$Fresh
)
$ErrorActionPreference = "Stop"
$here = Split-Path $PSScriptRoot -Parent
$used = (Get-PSDrive -PSProvider FileSystem).Name
$letter = @("R", "S", "T", "U", "V", "W", "X", "Y", "Q", "P") | Where-Object { $used -notcontains $_ } |
    Select-Object -First 1
if (-not $letter) { throw "No free drive letter to build from." }
subst "$($letter):" "$here"
try {
    Push-Location "$($letter):\"
    if ($Version) {
        uv run python tools/stamp_release.py --version $Version --repository $Repository
        if ($LASTEXITCODE) { throw "stamping failed" }
    }
    if ($Fresh -and (Test-Path build)) { Remove-Item -Recurse -Force build }
    if (-not (Test-Path build\ramansuite-app\windows\app\src\app_packages\PySide6)) {
        if (Test-Path build\ramansuite-app\windows) { Remove-Item -Recurse -Force build\ramansuite-app\windows }
        uv run briefcase create windows --no-input
    } else {
        uv run briefcase update windows --update-requirements --update-resources --no-input
    }
    if ($LASTEXITCODE) { throw "briefcase create/update failed" }
    uv run briefcase build windows --no-input
    if ($LASTEXITCODE) { throw "briefcase build failed" }
    # Precompiled Python, shipped in the installer. Installed for all users the
    # app sits in Program Files, where Python cannot save what it compiles,
    # without these it compiled numpy, scipy, pandas, Qt... at every start
    # (a minute or two). unchecked-hash: used as they are, whatever date the
    # installer gives the files; old caches go first so none is stale.
    $src = "build\ramansuite-app\windows\app\src"
    Get-ChildItem -Recurse -Directory $src -Filter __pycache__ | Remove-Item -Recurse -Force
    uv run python -m compileall -q -j 0 --invalidation-mode unchecked-hash "$src\app" `
        "$src\app_packages\PySide6" "$src\app_packages\shiboken6"
    if ($LASTEXITCODE) { throw "precompiling failed" }
    # the other libraries compiled only, and no type stubs: far fewer files to install
    uv run python tools/slim_packages.py "$src\app_packages"
    if ($LASTEXITCODE) { throw "slimming the libraries failed" }
    # the installer definition in line with pyproject.toml, and a quick install
    uv run python tools/tune_msi.py
    if ($LASTEXITCODE) { throw "tuning the installer failed" }
    uv run briefcase package windows --no-input
    if ($LASTEXITCODE) { throw "briefcase package failed" }
    Get-ChildItem dist\*.msi | ForEach-Object { "{0}  {1:N0} MB" -f $_.Name, ($_.Length / 1MB) }
}
finally {
    Pop-Location
    subst "$($letter):" /D
}
