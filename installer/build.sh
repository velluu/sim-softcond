#!/usr/bin/env bash
# Builds the three downloads into dist/ (or the folder given):
#   sim-softcond-<version>-macos.zip, sim-softcond-<version>-linux.tar.gz, sim-softcond-<version>-windows.zip
# Each holds the installer, the package (wheel), the 8 published small weights and the FIJI macros. Needs uv.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-$ROOT/dist}"
mkdir -p "$OUT" && OUT="$(cd "$OUT" && pwd)"            # absolute: the script changes folder below
PY="${PYTHON:-python3}"
STAGE="$OUT/stage"
rm -rf "$STAGE" && mkdir -p "$STAGE/wheel"
uv build --quiet --wheel -o "$STAGE/wheel" "$ROOT"
WHEEL="$(ls "$STAGE"/wheel/sim_softcond-*.whl)"
V="$(basename "$WHEEL" | cut -d- -f2)"

readme() {   # $1 os
  case "$1" in
    macos) cat <<EOF
sim-softcond $V for macOS (Apple Silicon, M1 or later)

Install
  1. Double-click "Install sim-softcond.command".
     If macOS says it cannot check the file: open System Settings > Privacy & Security, click
     "Open Anyway" next to the message, then double-click it again.
     Or in Terminal: type  bash  and a space, drag install.sh into the window, press Return.
  2. It downloads Python and PyTorch, so it needs internet and takes a few minutes.
  3. Restart FIJI. The tool is in Plugins > SIM SoftCond.

It installs into ~/Library/Application Support/sim-softcond and changes nothing else, except the
FIJI menu folder, if you agree one line in your shell profile, and matplotlib's font cache
(~/.matplotlib, shared with other programs, left in place by the uninstaller).
Remove it with:  bash ~/Library/Application\ Support/sim-softcond/uninstall.sh
EOF
    ;;
    linux) cat <<EOF
sim-softcond $V for Linux (x86-64 or ARM64)

Install
  1. In a terminal in this folder:  bash install.sh
  2. It downloads Python and PyTorch (the CUDA build when the PC has an NVIDIA GPU), so it needs
     internet and takes a few minutes.
  3. Restart FIJI. The tool is in Plugins > SIM SoftCond.

It installs into ~/.local/share/sim-softcond and changes nothing else, except the FIJI menu folder,
if you agree one line in your shell profile, and matplotlib's font cache and settings folders
(~/.cache/matplotlib, ~/.config/matplotlib, shared with other programs, left in place by the
uninstaller). Options: bash install.sh --help
Remove it with:  bash ~/.local/share/sim-softcond/uninstall.sh
EOF
    ;;
    windows) cat <<EOF
sim-softcond $V for Windows

Install
  1. Unpack this folder, then double-click "Install sim-softcond.bat".
     If Windows shows "Windows protected your PC": click "More info", then "Run anyway".
  2. It downloads Python and PyTorch (the CUDA build when the PC has an NVIDIA GPU), so it needs
     internet and takes a few minutes.
  3. Restart FIJI. The tool is in Plugins > SIM SoftCond.

It installs into %LOCALAPPDATA%\sim-softcond and adds that folder's bin to your user PATH. Outside that
folder it also changes the FIJI menu folder and matplotlib's font cache (%LOCALAPPDATA%\matplotlib,
or %USERPROFILE%\.matplotlib if that folder already exists; shared with other programs, left in
place by the uninstaller).
Remove it with "Uninstall sim-softcond.bat" in that folder.
EOF
    ;;
  esac
}

for os in macos linux windows; do
  D="$STAGE/sim-softcond-$V-$os"
  mkdir -p "$D/payload/weights" "$D/payload/fiji"
  cp "$WHEEL" "$D/payload/"
  cp "$ROOT"/weights/*.pt "$ROOT/weights/SHA256SUMS" "$D/payload/weights/"
  cp "$ROOT"/fiji/*.ijm "$D/payload/fiji/"
  cp "$ROOT/LICENSE" "$D/"
  case "$os" in
    macos)   cp "$ROOT/installer/install.sh" "$ROOT/installer/add-to-fiji.sh" "$ROOT/installer/uninstall.sh" \
                "$ROOT/installer/Install sim-softcond.command" "$D/" ;;
    linux)   cp "$ROOT/installer/install.sh" "$ROOT/installer/add-to-fiji.sh" "$ROOT/installer/uninstall.sh" "$D/" ;;
    windows) cp "$ROOT/installer/install.ps1" "$ROOT/installer/add-to-fiji.ps1" "$ROOT/installer/uninstall.ps1" \
                "$ROOT/installer/Install sim-softcond.bat" "$D/" ;;
  esac
  chmod +x "$D"/*.sh "$D"/*.command 2>/dev/null || true
  readme "$os" > "$D/README.txt"
  [ "$os" = windows ] && "$PY" -c "import sys; p = sys.argv[1]; t = open(p).read(); open(p, 'w', newline='\r\n').write(t)" "$D/README.txt"
done

cd "$STAGE"
rm -f "$OUT"/sim-softcond-"$V"-*
# zip with Python's zipfile, which keeps the files' execute permission (the .command and .sh files need it)
"$PY" - "$OUT" "$V" <<'EOF'
import os, sys, zipfile
out, v = sys.argv[1], sys.argv[2]
for osname in ("macos", "windows"):
    top = f"sim-softcond-{v}-{osname}"
    with zipfile.ZipFile(os.path.join(out, top + ".zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for d, _, files in os.walk(top):
            for f in sorted(files):
                z.write(os.path.join(d, f))
EOF
tar czf "$OUT/sim-softcond-$V-linux.tar.gz" "sim-softcond-$V-linux"
cd "$OUT" && sha256sum sim-softcond-"$V"-* > "SHA256SUMS-$V.txt" 2>/dev/null || shasum -a 256 sim-softcond-"$V"-* > "SHA256SUMS-$V.txt"
ls -la "$OUT"/sim-softcond-"$V"-* "$OUT/SHA256SUMS-$V.txt"
