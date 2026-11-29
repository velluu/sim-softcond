# Adds Plugins > SIM SoftCond > Reconstruct and > Calibrate to my microscope to FIJI, with this install's program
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
  }
  $found = $found | Select-Object -Unique
}
if (-not $found) { Write-Output "FIJI: not found in the usual places"; exit 1 }

# forward slashes: Java reads them on Windows, and they need no escaping in the macro's parameter lines
$Exe = ("$Prefix\env\Scripts\sim-softcond.exe") -replace "\\", "/"
$WRecon = ("$Prefix\weights\biosr-CCPs-unet-w2-b16-robust.pt") -replace "\\", "/"
$WCal = ("$Prefix\weights\biosr-CCPs-unet-w2-b16.pt") -replace "\\", "/"
$record = Join-Path $Prefix "fiji-installed.txt"
foreach ($f in $found) {
  $dest = Join-Path $f "scripts\Plugins\SIM_SoftCond"
  New-Item -ItemType Directory -Force -Path $dest | Out-Null
  $r = (Get-Content -Raw "$Src\SIM_SoftCond.ijm").Replace('value="sim-softcond") exe', "value=`"$Exe`") exe").Replace(
        '#@ File (label="Weights file (.pt)", style="file") weights', "#@ File (label=`"Weights file (.pt)`", style=`"file`", value=`"$WRecon`") weights")
  $c = (Get-Content -Raw "$Src\SIM_SoftCond_Calibrate.ijm").Replace('value="sim-softcond") exe', "value=`"$Exe`") exe").Replace(
        '#@ File (label="Base weights file (.pt)", style="file") weights', "#@ File (label=`"Base weights file (.pt)`", style=`"file`", value=`"$WCal`") weights")
  if (-not ($r.Contains($Exe) -and $c.Contains($Exe))) { Write-Output "FIJI: could not fill in the program path"; exit 1 }
  [IO.File]::WriteAllText((Join-Path $dest "Reconstruct.ijm"), $r, (New-Object Text.UTF8Encoding $false))
  [IO.File]::WriteAllText((Join-Path $dest "Calibrate_to_my_microscope.ijm"), $c, (New-Object Text.UTF8Encoding $false))
  if (-not ((Test-Path $record) -and ((Get-Content $record) -contains $dest))) { Add-Content -Path $record -Value $dest }
}
foreach ($f in $found) { Write-Output "FIJI: Plugins > SIM SoftCond added to $f (restart FIJI to see it)" }
exit 0
