#!/usr/bin/env bash
# sim-softcond installer for macOS (Apple Silicon) and Linux.
#
# Installs, in one folder of its own: a private Python, PyTorch (the CUDA build on a Linux PC with an NVIDIA GPU,
# else the CPU build; on a Mac it runs on the CPU), sim-softcond, the published weights, a `sim-softcond` command
# and, when FIJI is found, the menu entries Plugins > SIM SoftCond. Nothing outside that folder is changed except
# the FIJI menu folder, if you agree one line in your shell profile, and matplotlib's font cache (shared with other
# programs: ~/.cache/matplotlib and ~/.config/matplotlib on Linux, ~/.matplotlib on macOS). Needs internet: Python and PyTorch are
# downloaded during the install.
#
#   bash install.sh                      install, ask before changing the shell profile
#   bash install.sh --fiji /path/Fiji.app   use this FIJI (default: looked for in the usual places)
#   bash install.sh --no-fiji            skip FIJI
#   bash install.sh --cpu                CPU-only PyTorch (smaller download)
#   bash install.sh --prefix DIR         install into DIR
#   bash install.sh --yes                no questions (the shell profile is left alone)
set -euo pipefail

UV_VERSION="0.13.8"
PYTHON_VERSION="3.12"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PAYLOAD="$HERE/payload"

OS="$(uname -s)"
case "$OS" in
  Darwin) PREFIX="${SIMSOFTCOND_HOME:-$HOME/Library/Application Support/sim-softcond}" ;;
  Linux)  PREFIX="${SIMSOFTCOND_HOME:-${XDG_DATA_HOME:-$HOME/.local/share}/sim-softcond}" ;;
  *) echo "This installer is for macOS and Linux. On Windows run 'Install sim-softcond.bat'."; exit 1 ;;
esac
FIJI_DIR=""; NO_FIJI=0; BACKEND="auto"; YES=0
while [ $# -gt 0 ]; do
  case "$1" in
    --fiji) FIJI_DIR="${2:?--fiji needs a folder}"; shift 2 ;;
    --no-fiji) NO_FIJI=1; shift ;;
    --cpu) BACKEND="cpu"; shift ;;
    --prefix) PREFIX="${2:?--prefix needs a folder}"; shift 2 ;;
    --yes|-y) YES=1; shift ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "unknown option: $1 (see bash install.sh --help)"; exit 2 ;;
  esac
done
[ -t 0 ] || YES=1                                   # no terminal to ask in
case "$PREFIX" in */sim-softcond) ;; *) PREFIX="$PREFIX/sim-softcond" ;; esac   # the uninstaller removes only such a folder
case "$PREFIX" in /*) ;; *) PREFIX="$PWD/$PREFIX" ;; esac                      # absolute: the command and FIJI store it
case "$PREFIX" in *[\"\$\`\\]*)                     # the command and the shell profile line hold the folder in "..."
  echo "sim-softcond cannot be installed into a folder whose path contains \" \$ \` or \\ ($PREFIX). Choose another with --prefix."; exit 1 ;;
esac
if [ -d "$PREFIX" ] && [ -n "$(ls -A "$PREFIX" 2>/dev/null)" ] && [ ! -f "$PREFIX/install.log" ]; then
  echo "$PREFIX exists and is not a sim-softcond install. Move it away or choose another folder with --prefix."; exit 1
fi

say()  { printf '\n\033[1m%s\033[0m\n' "$*"; }
fail() { printf '\n\033[31msim-softcond install failed: %s\033[0m\nThe log is in %s\n' "$*" "$PREFIX/install.log"; exit 1; }

if [ "$OS" = "Darwin" ]; then
  # PyTorch 2.4 and newer, which sim-softcond needs, is built for Apple Silicon only (checked on PyPI, 2026-11-29)
  if [ "$(sysctl -n hw.optional.arm64 2>/dev/null || echo 0)" != "1" ]; then
    echo "This Mac has an Intel processor. PyTorch 2.4 and newer, which sim-softcond needs, is only built for"
    echo "Macs with Apple Silicon (M1 and later). Use a Linux or Windows PC, or an Apple Silicon Mac."
    exit 1
  fi
fi
if [ ! -d "$PAYLOAD" ] || ! ls "$PAYLOAD"/sim_softcond-*.whl >/dev/null 2>&1; then
  echo "The payload folder with the sim-softcond package is missing next to install.sh. Unpack the whole download."
  exit 1
fi
WHEEL="$(ls "$PAYLOAD"/sim_softcond-*.whl | head -1)"
VERSION="$(basename "$WHEEL" | cut -d- -f2)"

mkdir -p "$PREFIX/bin" "$PREFIX/weights"
exec > >(tee "$PREFIX/install.log") 2>&1
say "Installing sim-softcond $VERSION into $PREFIX"

# 1. uv, a single program that downloads Python and installs packages (pinned version, kept in the install folder)
export UV_PYTHON_INSTALL_DIR="$PREFIX/python" UV_CACHE_DIR="$PREFIX/cache" UV_NO_CONFIG=1
UV="$PREFIX/uv/uv"
if [ ! -x "$UV" ]; then
  say "1/6 Downloading uv $UV_VERSION"
  if command -v curl >/dev/null; then
    curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" | env UV_UNMANAGED_INSTALL="$PREFIX/uv" UV_PRINT_QUIET=1 sh || fail "could not download uv"
  elif command -v wget >/dev/null; then
    wget -qO- "https://astral.sh/uv/$UV_VERSION/install.sh" | env UV_UNMANAGED_INSTALL="$PREFIX/uv" UV_PRINT_QUIET=1 sh || fail "could not download uv"
  else
    fail "neither curl nor wget is installed"
  fi
  [ -x "$UV" ] || UV="$PREFIX/uv/bin/uv"
  [ -x "$UV" ] || fail "uv was not installed"
fi

# 2. Python
say "2/6 Python $PYTHON_VERSION"
"$UV" venv --quiet --allow-existing --python "$PYTHON_VERSION" --python-preference only-managed "$PREFIX/env" \
  || fail "could not set up Python"
PY="$PREFIX/env/bin/python"

# 3. PyTorch: uv picks the build that fits this computer (CUDA for an NVIDIA GPU on Linux, CPU otherwise)
say "3/6 PyTorch (this download is the largest step)"
"$UV" pip install --python "$PY" --torch-backend "$BACKEND" torch || fail "could not install PyTorch"

# 4. sim-softcond from this download
say "4/6 sim-softcond $VERSION"
"$UV" pip install --python "$PY" "$WHEEL[mrc]" || fail "could not install sim-softcond"

# 5. the published weights, checked against their checksums
say "5/6 Weights"
cp "$PAYLOAD"/weights/*.pt "$PAYLOAD"/weights/SHA256SUMS "$PREFIX/weights/"
if command -v sha256sum >/dev/null; then SUM="sha256sum"; else SUM="shasum -a 256"; fi
(cd "$PREFIX/weights" && $SUM -c SHA256SUMS >/dev/null) || fail "a weights file is damaged (checksum)"

# the command: the installed program with the weights folder set, so short names such as CCPs-b16-robust work
cat > "$PREFIX/bin/sim-softcond" <<EOF
#!/bin/sh
if [ -z "\${SIMSOFTCOND_WEIGHTS:-}" ]; then SIMSOFTCOND_WEIGHTS="$PREFIX/weights"; export SIMSOFTCOND_WEIGHTS; fi
exec "$PREFIX/env/bin/sim-softcond" "\$@"
EOF
chmod +x "$PREFIX/bin/sim-softcond"
cp "$HERE/add-to-fiji.sh" "$PREFIX/bin/sim-softcond-add-to-fiji" && chmod +x "$PREFIX/bin/sim-softcond-add-to-fiji"
mkdir -p "$PREFIX/fiji" && cp "$PAYLOAD"/fiji/*.ijm "$PREFIX/fiji/"
cp "$HERE/uninstall.sh" "$PREFIX/uninstall.sh" && chmod +x "$PREFIX/uninstall.sh"
say "Checking the install"
"$PREFIX/bin/sim-softcond" selftest || fail "the self-test failed (FIJI and your shell profile were not changed)"

# 6. FIJI menu entries
say "6/6 FIJI"
FIJI_NOTE="FIJI: skipped (--no-fiji)."
if [ "$NO_FIJI" = 0 ]; then
  if out="$("$PREFIX/bin/sim-softcond-add-to-fiji" ${FIJI_DIR:+"$FIJI_DIR"})"; then
    echo "$out"; FIJI_NOTE="$(echo "$out" | tail -1)"
  else
    echo "$out"
    case "$out" in
      *"cannot write"*) FIJI_NOTE="$(echo "$out" | grep "cannot write" | tail -1)" ;;
      *) FIJI_NOTE="FIJI: not found. When it is installed, run: \"$PREFIX/bin/sim-softcond-add-to-fiji\" /path/to/Fiji.app" ;;
    esac
  fi
fi

# shell profile (asked, never silently)
PATH_NOTE=""
case ":$PATH:" in *":$PREFIX/bin:"*) ;; *)
  case "$(basename "${SHELL:-bash}")" in zsh) RC="$HOME/.zshrc" ;; *) RC="$HOME/.bashrc" ;; esac
  LINE="export PATH=\"$PREFIX/bin:\$PATH\"  # sim-softcond"
  if [ "$YES" = 0 ]; then
    printf '\nAdd sim-softcond to your terminal (one line in %s)? [y/N] ' "$RC"; read -r ans || ans=""
  else ans=""; fi
  if [ "$ans" = "y" ] || [ "$ans" = "Y" ]; then
    if ! grep -qF "# sim-softcond" "$RC" 2>/dev/null; then
      [ -s "$RC" ] && [ -n "$(tail -c 1 "$RC")" ] && printf '\n' >> "$RC"     # end the last line first
      printf '%s\n' "$LINE" >> "$RC"
    fi
    PATH_NOTE="Open a new terminal, then type: sim-softcond --help"
  else
    PATH_NOTE="In a terminal, run it as: \"$PREFIX/bin/sim-softcond\" --help"
  fi ;;
esac

rm -rf "$PREFIX/cache"                                     # downloaded packages, not needed after the install
DEVICE="$("$PY" -c 'import torch; print("NVIDIA GPU (CUDA)" if torch.cuda.is_available() else "CPU")')"

say "sim-softcond $VERSION is installed."
echo "  Folder:   $PREFIX"
echo "  Runs on:  $DEVICE"
echo "  $FIJI_NOTE"
echo "  $PATH_NOTE"
echo "  Remove:   bash \"$PREFIX/uninstall.sh\""
