# Adds Plugins > SIM SoftCond > SIM SoftCond Reconstruct and > SIM SoftCond Adapt to my microscope to FIJI, with this install's program
# and weights filled in, so FIJI needs no PATH and no weights file picked by hand.
#   powershell -ExecutionPolicy Bypass -File sim-softcond-add-to-fiji.ps1 [-Fiji C:\path\to\Fiji.app]
param([string]$Fiji = "")
$ErrorActionPreference = "Stop"
$Prefix = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$Src = Join-Path $Prefix "fiji"

function Test-Fiji($d) { (Test-Path (Join-Path $d "jars")) -and ((Test-Path (Join-Path $d "scripts")) -or (Test-Path (Join-Path $d "plugins"))) }

$found = @()
if ($Fiji) {
  if (-not (Test-Fiji $Fiji)) { Write-Output "FIJI: $Fiji is not a FIJI folder (no jars and plugins folders inside)"; exit 1 }
  $found = @((Resolve-Path $Fiji).Path)
} else {
  $bases = @($env:USERPROFILE, "$env:USERPROFILE\Desktop", "$env:USERPROFILE\Downloads", "$env:USERPROFILE\Documents",
             "$env:USERPROFILE\OneDrive\Desktop", "$env:USERPROFILE\OneDrive\Documents", $env:LOCALAPPDATA, $env:ProgramFiles, "C:\")
  foreach ($b in $bases) {
    foreach ($n in @("Fiji.app", "Fiji", "fiji-win64\Fiji.app", "fiji-windows-x64\Fiji")) {
      if (-not $b) { continue }
      $d = Join-Path $b $n
      if ((Test-Path $d) -and (Test-Fiji $d)) { $found += (Resolve-Path $d).Path }
    }
    # one folder down: FIJI's zip unpacks to fiji-latest-win64-jdk\Fiji when Extract All names the folder after the zip
    if ($b -and (Test-Path $b)) {
      foreach ($sub in @(Get-ChildItem -Path $b -Directory -Filter "fiji*" -ErrorAction SilentlyContinue)) {
        foreach ($n in @("Fiji.app", "Fiji")) {
          $d = Join-Path $sub.FullName $n
          if ((Test-Path $d) -and (Test-Fiji $d)) { $found += (Resolve-Path $d).Path }
        }
      }
    }
  }
  $found = $found | Select-Object -Unique
}
if (-not $found) { Write-Output "FIJI: not found in the usual places"; exit 1 }

# forward slashes: Java reads them on Windows, and they need no escaping in the macro's parameter lines.
# Percent-encoded (%XX of UTF-8 for letters outside ASCII and for % + "), so FIJI reads them right whatever text
# encoding its Java uses (an old Java 8 FIJI reads files as Windows-1252); the macros decode them.
function Pct([string]$s) {
  (([Text.Encoding]::UTF8.GetBytes($s)) | ForEach-Object {
    if ($_ -ge 32 -and $_ -le 126 -and $_ -ne 37 -and $_ -ne 43 -and $_ -ne 34) { [string][char]$_ } else { '%{0:X2}' -f $_ } }) -join ''
}
$Exe = Pct (("$Prefix\env\Scripts\sim-softcond.exe") -replace "\\", "/")
$WRecon = Pct (("$Prefix\weights\biosr-CCPs-unet-w2-b16-robust.pt") -replace "\\", "/")
$WCal = Pct (("$Prefix\weights\biosr-CCPs-unet-w2-b16.pt") -replace "\\", "/")
$record = Join-Path $Prefix "fiji-installed.txt"
# the macros with this install's paths filled in, made once (they do not depend on the FIJI folder)
$r = (Get-Content -Raw "$Src\SIM_SoftCond.ijm").Replace(
      'value="sim-softcond", persistKey="simsoftcond.exe") exe', "value=`"$Exe`", persistKey=`"simsoftcond.exe`") exe").Replace(
      'style="file", persistKey="simsoftcond.reconstruct.weights") weights', "style=`"file`", value=`"$WRecon`", persistKey=`"simsoftcond.reconstruct.weights`") weights")
$c = (Get-Content -Raw "$Src\SIM_SoftCond_Calibrate.ijm").Replace(
      'value="sim-softcond", persistKey="simsoftcond.exe") exe', "value=`"$Exe`", persistKey=`"simsoftcond.exe`") exe").Replace(
      'style="file", persistKey="simsoftcond.calibrate.weights") weights', "style=`"file`", value=`"$WCal`", persistKey=`"simsoftcond.calibrate.weights`") weights")
if (-not ($r.Contains($Exe) -and $c.Contains($Exe) -and $r.Contains($WRecon) -and $c.Contains($WCal))) { Write-Output "FIJI: could not fill in the program and weights paths"; exit 1 }
$added = @()
foreach ($f in $found) {
  $dest = Join-Path $f "scripts\Plugins\SIM_SoftCond"
  try {
    New-Item -ItemType Directory -Force -Path $dest | Out-Null
    # recorded before writing, so the uninstaller removes whatever gets written
    if (-not ((Test-Path $record) -and ((Get-Content -Encoding UTF8 $record) -contains $dest))) { Add-Content -Encoding UTF8 -Path $record -Value $dest }
    foreach ($old in "Reconstruct.ijm", "Calibrate_to_my_microscope.ijm") { Remove-Item -Force -ErrorAction SilentlyContinue (Join-Path $dest $old) }  # the menu entries of 0.5.x
    [IO.File]::WriteAllText((Join-Path $dest "SIM_SoftCond_Reconstruct.ijm"), $r, (New-Object Text.UTF8Encoding $false))
    [IO.File]::WriteAllText((Join-Path $dest "SIM_SoftCond_Adapt_to_my_microscope.ijm"), $c, (New-Object Text.UTF8Encoding $false))
    $added += $f
  } catch {
    # a FIJI installed by an administrator, for example in C:\Program Files
    Write-Output "FIJI: cannot write into $f (no permission), skipped. A FIJI in your own folders works: powershell -ExecutionPolicy Bypass -File `"$Prefix\bin\sim-softcond-add-to-fiji.ps1`" -Fiji C:\path\to\Fiji.app"
  }
}
foreach ($f in $added) { Write-Output "FIJI: Plugins > SIM SoftCond added to $f (restart FIJI to see it)" }
if ($added.Count -eq 0) { exit 1 }
exit 0
