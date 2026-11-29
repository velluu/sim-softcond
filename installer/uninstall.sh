#!/usr/bin/env bash
# Removes sim-softcond: its install folder, its FIJI menu entries and the line the installer may have added to the
# shell profile. Your images and results are not touched.
set -euo pipefail
PREFIX="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -x "$PREFIX/env/bin/sim-softcond" ] || [ -f "$PREFIX/install.log" ] || { echo "$PREFIX does not look like a sim-softcond install"; exit 1; }
if [ -t 0 ] && [ "${1:-}" != "--yes" ]; then
  printf 'Remove sim-softcond from %s? [y/N] ' "$PREFIX"; read -r ans || ans=""
  [ "$ans" = "y" ] || [ "$ans" = "Y" ] || { echo "Nothing removed."; exit 0; }
fi
if [ -f "$PREFIX/fiji-installed.txt" ]; then
  while IFS= read -r d; do
    case "$d" in */scripts/Plugins/SIM_SoftCond) rm -rf "$d" && echo "removed FIJI menu entries: $d" ;; esac
  done < "$PREFIX/fiji-installed.txt"
fi
for rc in "$HOME/.zshrc" "$HOME/.bashrc"; do
  if [ -f "$rc" ] && grep -qF "# sim-softcond" "$rc"; then
    grep -vF "# sim-softcond" "$rc" > "$rc.sim-softcond-tmp" && mv "$rc.sim-softcond-tmp" "$rc" && echo "removed the line from $rc"
  fi
done
case "$PREFIX" in */sim-softcond) rm -rf "$PREFIX" && echo "removed $PREFIX" ;; *) echo "not removing $PREFIX (unexpected name)" ;; esac
echo "sim-softcond is removed."
