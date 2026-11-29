# sim-softcond installer for Windows.
#
# Installs, in one folder of its own (%LOCALAPPDATA%\sim-softcond): a private Python, PyTorch (the CUDA build on a
# PC with an NVIDIA GPU, else the CPU build), sim-softcond, the published weights, a `sim-softcond` command (added
# to your user PATH) and, when FIJI is found, the menu entries Plugins > SIM SoftCond. Needs internet: Python and
# PyTorch are downloaded during the install.
#
#   powershell -ExecutionPolicy Bypass -File install.ps1 [-Fiji C:\path\Fiji.app] [-NoFiji] [-Cpu] [-Prefix DIR] [-NoPath]
param(
  [string]$Fiji = "",
  [switch]$NoFiji,
  [switch]$Cpu,
  [string]$Prefix = "",
  [switch]$NoPath
)
$ErrorActionPreference = "Stop"
$UvVersion = "0.13.8"
$PythonVersion = "3.12"
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Payload = Join-Path $Here "payload"
if (-not $Prefix) { $Prefix = if ($env:SIMSOFTCOND_HOME) { $env:SIMSOFTCOND_HOME } else { Join-Path $env:LOCALAPPDATA "sim-softcond" } }
if ((Split-Path -Leaf $Prefix) -ne "sim-softcond") { $Prefix = Join-Path $Prefix "sim-softcond" }   # the uninstaller removes only such a folder
$Prefix = [IO.Path]::GetFullPath($Prefix)
if ($Prefix -match '[\[\]]') {                         # PowerShell reads [ and ] in a path as a wildcard
  Write-Host "sim-softcond cannot be installed into a folder whose path contains [ or ] ($Prefix)."
  Write-Host "Choose another folder: powershell -ExecutionPolicy Bypass -File install.ps1 -Prefix C:\sim-softcond"; exit 1
}
if ($Here -match '[\[\]]') { Write-Host "Unpack the download into a folder whose path has no [ or ] ($Here), then run it again."; exit 1 }
if ((Test-Path $Prefix) -and (Get-ChildItem -Force $Prefix | Select-Object -First 1) -and -not (Test-Path "$Prefix\install.log")) {
  Write-Host "$Prefix exists and is not a sim-softcond install. Move it away or choose another folder with -Prefix."; exit 1
}

function Say($m) { Write-Host ""; Write-Host $m -ForegroundColor Cyan }
function Fail($m) { Write-Host ""; Write-Host "sim-softcond install failed: $m" -ForegroundColor Red; Write-Host "The log is in $Prefix\install.log"; exit 1 }

$Wheel = Get-ChildItem -Path $Payload -Filter "sim_softcond-*.whl" -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $Wheel) { Write-Host "The payload folder with the sim-softcond package is missing next to install.ps1. Unpack the whole download."; exit 1 }
$Version = $Wheel.Name.Split("-")[1]

New-Item -ItemType Directory -Force -Path "$Prefix\bin", "$Prefix\weights", "$Prefix\fiji" | Out-Null
Start-Transcript -Path "$Prefix\install.log" -Force | Out-Null
Say "Installing sim-softcond $Version into $Prefix"

# 1. uv, a single program that downloads Python and installs packages (pinned version, kept in the install folder)
$env:UV_PYTHON_INSTALL_DIR = "$Prefix\python"; $env:UV_CACHE_DIR = "$Prefix\cache"; $env:UV_NO_CONFIG = "1"
$Uv = "$Prefix\uv\uv.exe"
if (-not (Test-Path $Uv)) {
  Say "1/6 Downloading uv $UvVersion"
  # in a separate PowerShell, so the uv installer's own variables and its exit cannot touch this script
  $env:UV_UNMANAGED_INSTALL = "$Prefix\uv"
  & powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/$UvVersion/install.ps1 | iex"
  $rc = $LASTEXITCODE
  Remove-Item Env:\UV_UNMANAGED_INSTALL -ErrorAction SilentlyContinue
  if ($rc -ne 0) { Fail "could not download uv" }
  if (-not (Test-Path $Uv)) { $Uv = "$Prefix\uv\bin\uv.exe" }
  if (-not (Test-Path $Uv)) { Fail "uv was not installed" }
}

function Run($what, [string[]]$a) {
  & $Uv @a
  if ($LASTEXITCODE -ne 0) { Fail $what }
}

# 2. Python
Say "2/6 Python $PythonVersion"
Run "could not set up Python" @("venv", "--quiet", "--allow-existing", "--python", $PythonVersion, "--python-preference", "only-managed", "$Prefix\env")
$Py = "$Prefix\env\Scripts\python.exe"

# 3. PyTorch: uv picks the build that fits this PC (CUDA for an NVIDIA GPU, CPU otherwise)
Say "3/6 PyTorch (this download is the largest step)"
$Backend = if ($Cpu) { "cpu" } else { "auto" }
Run "could not install PyTorch" @("pip", "install", "--python", $Py, "--torch-backend", $Backend, "torch")

# 4. sim-softcond from this download
Say "4/6 sim-softcond $Version"
Run "could not install sim-softcond" @("pip", "install", "--python", $Py, "$($Wheel.FullName)[mrc]")

# 5. the published weights, checked against their checksums
Say "5/6 Weights"
Copy-Item "$Payload\weights\*.pt", "$Payload\weights\SHA256SUMS" "$Prefix\weights\" -Force
foreach ($line in Get-Content "$Prefix\weights\SHA256SUMS") {
  $parts = $line -split "\s+", 2
  $file = Join-Path "$Prefix\weights" ($parts[1].TrimStart("*"))
  if ((Get-FileHash -Algorithm SHA256 $file).Hash.ToLower() -ne $parts[0].ToLower()) { Fail "a weights file is damaged (checksum): $file" }
}

# the command: the installed program with the weights folder set, so short names such as CCPs-b16-robust work
# paths relative to the .cmd itself (%~dp0), so a user folder with letters outside ASCII needs no encoding
@'
@echo off
if not defined SIMSOFTCOND_WEIGHTS set "SIMSOFTCOND_WEIGHTS=%~dp0..\weights"
"%~dp0..\env\Scripts\sim-softcond.exe" %*
'@ | Set-Content -Encoding ASCII "$Prefix\bin\sim-softcond.cmd"
Copy-Item "$Payload\fiji\*.ijm" "$Prefix\fiji\" -Force
Copy-Item "$Here\add-to-fiji.ps1" "$Prefix\bin\sim-softcond-add-to-fiji.ps1" -Force
Copy-Item "$Here\uninstall.ps1" "$Prefix\uninstall.ps1" -Force
# one line, read whole before it runs: cmd leaves the folder, (goto) ends the batch file so cmd never reads it again
# (no "The batch file cannot be found" once it is deleted), the rest of the line still runs
'@echo off & cd /d "%TEMP%" & (goto) 2>nul & powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0uninstall.ps1" %* & pause' |
  Set-Content -Encoding ASCII "$Prefix\Uninstall sim-softcond.bat"

# the self-test before FIJI and PATH are touched
Say "Checking the install"
& "$Prefix\bin\sim-softcond.cmd" selftest
if ($LASTEXITCODE -ne 0) { Fail "the self-test failed (FIJI and your PATH were not changed)" }

# 6. FIJI menu entries
Say "6/6 FIJI"
$FijiNote = "FIJI: skipped (-NoFiji)."
if (-not $NoFiji) {
  $fa = @{}; if ($Fiji) { $fa["Fiji"] = $Fiji }
  # FIJI never stops the install: the tool is installed and checked by now
  try { $out = @(& "$Prefix\bin\sim-softcond-add-to-fiji.ps1" @fa); $code = $LASTEXITCODE }
  catch { $out = @("FIJI: could not add the menu entries ($($_.Exception.Message))"); $code = 1 }
  $out | ForEach-Object { Write-Host $_ }
  if ($code -eq 0 -and $out) { $FijiNote = ($out | Select-Object -Last 1) }
  elseif ($out -match "cannot write|could not") { $FijiNote = ($out -match "cannot write|could not" | Select-Object -Last 1) }
  else { $FijiNote = "FIJI: not found. When it is installed, run: powershell -ExecutionPolicy Bypass -File `"$Prefix\bin\sim-softcond-add-to-fiji.ps1`" -Fiji C:\path\to\Fiji.app" }
}

# user PATH, so `sim-softcond` works in a new terminal (removed again by the uninstaller)
$PathNote = "In a terminal, run it as: `"$Prefix\bin\sim-softcond.cmd`" --help"
if (-not $NoPath) {
  # in the registry, keeping the value's type (entries such as %USERPROFILE%\... stay expandable)
  $key = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey("Environment", $true)
  $userPath = [string]$key.GetValue("Path", "", [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)
  if (($userPath -split ";") -notcontains "$Prefix\bin") {
    $key.SetValue("Path", ($userPath.TrimEnd(";") + ";$Prefix\bin").TrimStart(";"), [Microsoft.Win32.RegistryValueKind]::ExpandString)
  }
  $key.Close()
  [Environment]::SetEnvironmentVariable("SIMSOFTCOND_PATH_REFRESH", "1", "User")      # tells Windows that PATH changed,
  [Environment]::SetEnvironmentVariable("SIMSOFTCOND_PATH_REFRESH", $null, "User")    # so new terminals see it
  $PathNote = "Open a new terminal, then type: sim-softcond --help"
}

Remove-Item -Recurse -Force "$Prefix\cache" -ErrorAction SilentlyContinue   # downloaded packages, not needed after the install
$Device = & $Py -c "import torch; print('NVIDIA GPU (CUDA)' if torch.cuda.is_available() else 'CPU')"

Say "sim-softcond $Version is installed."
Write-Host "  Folder:   $Prefix"
Write-Host "  Runs on:  $Device"
Write-Host "  $FijiNote"
Write-Host "  $PathNote"
Write-Host "  Remove:   double-click `"Uninstall sim-softcond.bat`" in the folder above"
Stop-Transcript | Out-Null
