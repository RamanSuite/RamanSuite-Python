# The Microsoft Store package: python\dist\RamanSuite-<version>.msix
#
#   powershell -ExecutionPolicy Bypass -File tools\build_msix.ps1
#   ... -IdentityName 12345Name.RamanSuite -Publisher "CN=..." -PublisherDisplayName "..."
#
# Run after tools\build_msi.ps1: it packs the same program folder the .msi
# installs (built, precompiled and slimmed there). The package is not signed;
# the Store signs it when it is published, so this file is for uploading to
# Partner Center, not for installing by double-click.
#
# The identity must be exactly what Partner Center shows under Product
# management > Product identity (Package/Identity/Name, Package/Identity/Publisher,
# Package/Properties/PublisherDisplayName); without it, stand-ins are used and the
# Store refuses the upload. Needs makeappx.exe from the Windows SDK (installed
# on GitHub's Windows machines).
param(
    [string]$Version = "",
    [string]$IdentityName = "",
    [string]$Publisher = "",
    [string]$PublisherDisplayName = ""
)
$ErrorActionPreference = "Stop"
$here = Split-Path $PSScriptRoot -Parent
# said in the log instead of the identity itself, which is kept out of public logs
$identityNote = "identity from Partner Center"
if (-not ($IdentityName -and $Publisher -and $PublisherDisplayName)) {
    $identityNote = "PLACEHOLDER identity: the Store will refuse this package"
}
if (-not $IdentityName) { $IdentityName = "RamanSuite.RamanSuite" }
if (-not $Publisher) { $Publisher = "CN=RamanSuite" }
if (-not $PublisherDisplayName) { $PublisherDisplayName = "RamanSuite" }
if (-not $Version) {
    $Version = (Select-String -Path "$here\pyproject.toml" -Pattern '^version = "(.+)"').Matches[0].Groups[1].Value
}
$Version = $Version.TrimStart("v")
# the Store wants four numbers, the last one 0: 0.1.0 -> 0.1.0.0
$parts = @($Version.Split(".") | ForEach-Object { [int]$_ })
while ($parts.Count -lt 3) { $parts += 0 }
$packageVersion = ($parts[0..2] -join ".") + ".0"

$makeappx = Get-ChildItem "${env:ProgramFiles(x86)}\Windows Kits\10\bin\*\x64\makeappx.exe" -ErrorAction SilentlyContinue |
    Sort-Object FullName | Select-Object -Last 1
if (-not $makeappx) { throw "makeappx.exe not found: install the Windows SDK." }

function Protect-Xml([string]$s) {
    return $s.Replace("&", "&amp;").Replace("<", "&lt;").Replace(">", "&gt;").Replace('"', "&quot;")
}

# Qt's deepest files pass Windows' 260-character path limit under a long
# project folder, as in build_msi.ps1: work from a spare drive letter.
$used = (Get-PSDrive -PSProvider FileSystem).Name
$letter = @("R", "S", "T", "U", "V", "W", "X", "Y", "Q", "P") | Where-Object { $used -notcontains $_ } |
    Select-Object -First 1
if (-not $letter) { throw "No free drive letter to build from." }
subst "$($letter):" "$here"
try {
    Push-Location "$($letter):\"
    $src = (Resolve-Path "build\ramansuite-app\windows\app\src" -ErrorAction SilentlyContinue)
    if (-not $src -or -not (Test-Path "$src\RamanSuite.exe")) {
        throw "No built program in build\ramansuite-app\windows\app\src: run tools\build_msi.ps1 first."
    }
    $src = $src.Path
    $stage = "$($letter):\build\msix"
    if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
    New-Item -ItemType Directory -Force $stage | Out-Null

    uv run python tools/msix_assets.py "$stage\Assets"
    if ($LASTEXITCODE) { throw "drawing the package pictures failed" }

    $manifest = (Get-Content "packaging\msix\AppxManifest.xml" -Raw -Encoding utf8).
        Replace("{{NAME}}", (Protect-Xml $IdentityName)).
        Replace("{{PUBLISHER}}", (Protect-Xml $Publisher)).
        Replace("{{PUBLISHER_NAME}}", (Protect-Xml $PublisherDisplayName)).
        Replace("{{VERSION}}", $packageVersion)
    Set-Content -Path "$stage\AppxManifest.xml" -Value $manifest -Encoding utf8 -NoNewline

    # what goes where in the package: the program folder as it is, the
    # manifest and the pictures; listed, not copied (600 MB, 4,000+ files)
    $map = [System.Collections.Generic.List[string]]::new()
    $map.Add("[Files]")
    $map.Add("`"$stage\AppxManifest.xml`" `"AppxManifest.xml`"")
    Get-ChildItem "$stage\Assets" -File | ForEach-Object { $map.Add("`"$($_.FullName)`" `"Assets\$($_.Name)`"") }
    Get-ChildItem $src -Recurse -File | ForEach-Object {
        $map.Add("`"$($_.FullName)`" `"$($_.FullName.Substring($src.Length + 1))`"")
    }
    Set-Content -Path "$stage\files.map" -Value $map -Encoding utf8

    New-Item -ItemType Directory -Force "dist" | Out-Null
    $out = "$($letter):\dist\RamanSuite-$Version.msix"
    & $makeappx.FullName pack /f "$stage\files.map" /p $out /o
    if ($LASTEXITCODE) { throw "makeappx failed" }
    "{0}  {1:N0} MB  (package {2}, {3})" -f (Split-Path $out -Leaf), ((Get-Item $out).Length / 1MB),
        $packageVersion, $identityNote
}
finally {
    Pop-Location
    subst "$($letter):" /D
}
