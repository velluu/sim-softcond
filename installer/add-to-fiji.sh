#!/usr/bin/env bash
# Adds Plugins > SIM SoftCond > Reconstruct and > Calibrate to my microscope to FIJI, with this install's program
# and weights filled in, so FIJI needs no PATH and no weights file picked by hand.
#   sim-softcond-add-to-fiji                  look for FIJI in the usual places
#   sim-softcond-add-to-fiji /path/to/Fiji.app
set -euo pipefail
PREFIX="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$PREFIX/fiji"

is_fiji() { [ -d "$1/jars" ] && { [ -d "$1/scripts" ] || [ -d "$1/plugins" ]; }; }

found=()
if [ $# -gt 0 ]; then
  is_fiji "$1" || { echo "FIJI: $1 is not a FIJI folder (no jars and plugins folders inside)"; exit 1; }
  found=("$(cd "$1" && pwd)")
else
  for base in "$HOME/Applications" "/Applications" "$HOME" "$HOME/Desktop" "$HOME/Downloads" "$HOME/Documents" \
              "$HOME/fiji" "$HOME/fiji-linux64" "$HOME/Downloads/fiji-linux64" "$HOME/.local/share" "/opt" "/opt/fiji"; do
    for name in Fiji.app Fiji fiji; do
      d="$base/$name"
      if is_fiji "$d"; then found+=("$(cd "$d" && pwd)"); fi
    done
  done
fi
[ ${#found[@]} -gt 0 ] || { echo "FIJI: not found in the usual places"; exit 1; }

esc() { printf '%s' "$1" | sed 's/[&|\\]/\\&/g'; }      # for the sed replacement below
EXE="$PREFIX/env/bin/sim-softcond"
W_RECON="$PREFIX/weights/biosr-CCPs-unet-w2-b16-robust.pt"
W_CAL="$PREFIX/weights/biosr-CCPs-unet-w2-b16.pt"
done_list=()
for f in "${found[@]}"; do
  dest="$f/scripts/Plugins/SIM_SoftCond"
  mkdir -p "$dest"
  sed -e "s|value=\"sim-softcond\") exe|value=\"$(esc "$EXE")\") exe|" \
      -e "s|#@ File (label=\"Weights file (.pt)\", style=\"file\") weights|#@ File (label=\"Weights file (.pt)\", style=\"file\", value=\"$(esc "$W_RECON")\") weights|" \
      "$SRC/SIM_SoftCond.ijm" > "$dest/Reconstruct.ijm"
  sed -e "s|value=\"sim-softcond\") exe|value=\"$(esc "$EXE")\") exe|" \
      -e "s|#@ File (label=\"Base weights file (.pt)\", style=\"file\") weights|#@ File (label=\"Base weights file (.pt)\", style=\"file\", value=\"$(esc "$W_CAL")\") weights|" \
      "$SRC/SIM_SoftCond_Calibrate.ijm" > "$dest/Calibrate_to_my_microscope.ijm"
  grep -qF "$EXE" "$dest/Reconstruct.ijm" && grep -qF "$EXE" "$dest/Calibrate_to_my_microscope.ijm" \
    || { echo "FIJI: could not fill in the program path in $dest"; exit 1; }
  grep -qxF "$dest" "$PREFIX/fiji-installed.txt" 2>/dev/null || echo "$dest" >> "$PREFIX/fiji-installed.txt"
  done_list+=("$f")
done
for f in "${done_list[@]}"; do
  echo "FIJI: Plugins > SIM SoftCond added to $f (restart FIJI to see it)"
done
