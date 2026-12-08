#!/usr/bin/env bash
# Adds Plugins > SIM SoftCond > SIM SoftCond Reconstruct and > SIM SoftCond Adapt to my microscope to FIJI, with this install's program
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
    # one folder down: FIJI's zip unpacks to fiji-latest-linux64-jdk/Fiji, and a download folder named after the zip
    for d in "$base"/fiji*/Fiji.app "$base"/fiji*/Fiji "$base"/Fiji*/Fiji.app "$base"/Fiji*/Fiji; do
      if [ -d "$d" ] && is_fiji "$d"; then found+=("$(cd "$d" && pwd)"); fi
    done
  done
  uniq=()                                          # the same FIJI reached twice (bash 3.2 on macOS: no mapfile)
  for f in ${found[@]+"${found[@]}"}; do
    dup=0
    for u in ${uniq[@]+"${uniq[@]}"}; do [ "$u" = "$f" ] && dup=1; done
    [ $dup = 1 ] || uniq+=("$f")
  done
  found=(${uniq[@]+"${uniq[@]}"})
fi
[ ${#found[@]} -gt 0 ] || { echo "FIJI: not found in the usual places"; exit 1; }

esc() { printf '%s' "$1" | sed 's/[&|\\]/\\&/g'; }      # for the sed replacement below
# the paths go into the macros percent-encoded (%XX for bytes outside ASCII and for % + "), so FIJI reads them right
# whatever text encoding its Java uses; the macros decode them. An ASCII path without % + " stays as it is.
PY="$PREFIX/env/bin/python"
[ -x "$PY" ] || { echo "FIJI: $PY is missing, install sim-softcond again"; exit 1; }
pct() { "$PY" -c 'import os, sys, urllib.parse
sys.stdout.write(urllib.parse.quote(os.fsencode(sys.argv[1]), safe="".join(chr(c) for c in range(32, 127) if chr(c) not in "%+\"")))' "$1"; }
EXE="$(pct "$PREFIX/env/bin/sim-softcond")"
W_RECON="$(pct "$PREFIX/weights/biosr-CCPs-unet-w2-b16-robust.pt")"
W_CAL="$(pct "$PREFIX/weights/biosr-CCPs-unet-w2-b16.pt")"
# one FIJI: 1 if its menu folder cannot be written (a FIJI installed by an administrator), and nothing is left half done
add_one() {
  local dest="$1/scripts/Plugins/SIM_SoftCond"
  { mkdir -p "$dest" && [ -w "$dest" ]; } 2>/dev/null || return 1
  # recorded before writing, so the uninstaller removes whatever gets written
  grep -qxF "$dest" "$PREFIX/fiji-installed.txt" 2>/dev/null || echo "$dest" >> "$PREFIX/fiji-installed.txt"
  rm -f "$dest/Reconstruct.ijm" "$dest/Calibrate_to_my_microscope.ijm"     # the menu entries of 0.5.x
  sed -e "s|value=\"sim-softcond\", persistKey=\"simsoftcond.exe\") exe|value=\"$(esc "$EXE")\", persistKey=\"simsoftcond.exe\") exe|" \
      -e "s|style=\"file\", persistKey=\"simsoftcond.reconstruct.weights\") weights|style=\"file\", value=\"$(esc "$W_RECON")\", persistKey=\"simsoftcond.reconstruct.weights\") weights|" \
      "$SRC/SIM_SoftCond.ijm" 2>/dev/null > "$dest/SIM_SoftCond_Reconstruct.ijm" || return 1
  sed -e "s|value=\"sim-softcond\", persistKey=\"simsoftcond.exe\") exe|value=\"$(esc "$EXE")\", persistKey=\"simsoftcond.exe\") exe|" \
      -e "s|style=\"file\", persistKey=\"simsoftcond.calibrate.weights\") weights|style=\"file\", value=\"$(esc "$W_CAL")\", persistKey=\"simsoftcond.calibrate.weights\") weights|" \
      "$SRC/SIM_SoftCond_Calibrate.ijm" 2>/dev/null > "$dest/SIM_SoftCond_Adapt_to_my_microscope.ijm" || return 1
  grep -qF "$EXE" "$dest/SIM_SoftCond_Reconstruct.ijm" && grep -qF "$EXE" "$dest/SIM_SoftCond_Adapt_to_my_microscope.ijm" \
    && grep -qF "$W_RECON" "$dest/SIM_SoftCond_Reconstruct.ijm" && grep -qF "$W_CAL" "$dest/SIM_SoftCond_Adapt_to_my_microscope.ijm" \
    || { echo "FIJI: could not fill in the program and weights paths in $dest"; exit 1; }
}
done_list=()
for f in "${found[@]}"; do
  if add_one "$f"; then done_list+=("$f")
  else echo "FIJI: cannot write into $f (no permission), skipped. A FIJI in your own folders works: \"$PREFIX/bin/sim-softcond-add-to-fiji\" /path/to/Fiji.app"
  fi
done
[ ${#done_list[@]} -gt 0 ] || exit 1
for f in "${done_list[@]}"; do
  echo "FIJI: Plugins > SIM SoftCond added to $f (restart FIJI to see it)"
done
