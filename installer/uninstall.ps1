# Removes sim-softcond: its install folder, its FIJI menu entries and its entry in your user PATH.
# Your images and results are not touched.
param([switch]$Yes)
$ErrorActionPreference = "Stop"
$Prefix = Split-Path -Parent $MyInvocation.MyCommand.Path
if ((Split-Path -Leaf $Prefix) -ne "sim-softcond" -or -not (Test-Path "$Prefix\env")) { Write-Host "$Prefix does not look like a sim-softcond install"; exit 1 }
if (-not $Yes) {
  $ans = Read-Host "Remove sim-softcond from $Prefix? [y/N]"
  if ($ans -ne "y" -and $ans -ne "Y") { Write-Host "Nothing removed."; exit 0 }
}
$record = Join-Path $Prefix "fiji-installed.txt"
if (Test-Path $record) {
  foreach ($d in Get-Content $record) {
    if ($d -like "*\scripts\Plugins\SIM_SoftCond" -and (Test-Path $d)) { Remove-Item -Recurse -Force $d; Write-Host "removed FIJI menu entries: $d" }
  }
}
$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
if ($userPath) {
  $keep = ($userPath -split ";") | Where-Object { $_ -and $_ -ne "$Prefix\bin" }
  [Environment]::SetEnvironmentVariable("Path", ($keep -join ";"), "User")
}
Set-Location $env:TEMP
Remove-Item -Recurse -Force $Prefix
Write-Host "sim-softcond is removed."
