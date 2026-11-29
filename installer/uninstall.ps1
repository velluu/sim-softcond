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
  foreach ($d in Get-Content -Encoding UTF8 $record) {
    if ($d -like "*\scripts\Plugins\SIM_SoftCond" -and (Test-Path $d)) {
      try { Remove-Item -Recurse -Force $d; Write-Host "removed FIJI menu entries: $d" }
      catch { Write-Host "could not remove $d (no permission), delete it by hand" }
    }
  }
}
$key = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey("Environment", $true)
$userPath = [string]$key.GetValue("Path", "", [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)
if (($userPath -split ";") -contains "$Prefix\bin") {
  $keep = ($userPath -split ";") | Where-Object { $_ -and $_ -ne "$Prefix\bin" }
  $key.SetValue("Path", ($keep -join ";"), [Microsoft.Win32.RegistryValueKind]::ExpandString)
  [Environment]::SetEnvironmentVariable("SIMSOFTCOND_PATH_REFRESH", "1", "User")
  [Environment]::SetEnvironmentVariable("SIMSOFTCOND_PATH_REFRESH", $null, "User")
}
$key.Close()
Set-Location $env:TEMP                                   # leave the folder before deleting it
[Environment]::CurrentDirectory = $env:TEMP
try { Remove-Item -Recurse -Force $Prefix }
catch {
  Write-Host "Could not remove all of $Prefix ($($_.Exception.Message))"
  Write-Host "Close any terminal or program that uses that folder (FIJI running sim-softcond too), then delete the folder by hand."
  exit 1
}
Write-Host "sim-softcond is removed."
