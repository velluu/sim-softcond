#!/usr/bin/env bash
# Lays out the files of a FIJI update site for sim-softcond in OUT (default dist/update-site): the two menu commands as
# they are in fiji/, without any install path filled in. Installed from an update site, they find the engine in the
# installer's default folder (or SIMSOFTCOND_HOME) and otherwise say where to get it (see docs/update-site.md).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-$ROOT/dist/update-site}"
D="$OUT/scripts/Plugins/SIM_SoftCond"
rm -rf "$OUT" && mkdir -p "$D"
cp "$ROOT/fiji/SIM_SoftCond.ijm" "$D/SIM_SoftCond_Reconstruct.ijm"
cp "$ROOT/fiji/SIM_SoftCond_Calibrate.ijm" "$D/SIM_SoftCond_Adapt_to_my_microscope.ijm"
echo "update-site files in $OUT:"
find "$OUT" -type f | sed "s|$OUT/|  |"
