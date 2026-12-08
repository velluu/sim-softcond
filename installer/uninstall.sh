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
    case "$d" in */scripts/Plugins/SIM_SoftCond)
      if rm -rf "$d" 2>/dev/null; then echo "removed FIJI menu entries: $d"; else echo "could not remove $d (no permission), delete it by hand"; fi ;;
    esac
  done < "$PREFIX/fiji-installed.txt"
fi
for rc in "$HOME/.zshrc" "$HOME/.bashrc"; do
  if [ -f "$rc" ] && grep -qF "# sim-softcond" "$rc"; then
    tmp="$(mktemp)"                                # written back in place: keeps a symlink and the file's permissions
    grep -vF "# sim-softcond" "$rc" > "$tmp" || true
    cat "$tmp" > "$rc" && rm -f "$tmp" && echo "removed the line from $rc"
  fi
done
case "$PREFIX" in */sim-softcond) rm -rf "$PREFIX" 2>/dev/null ;; *) echo "not removing $PREFIX (unexpected name)"; exit 1 ;; esac
# on a network home (NFS) the running script keeps a file open and the folder can stay: say so instead of "removed"
if [ -e "$PREFIX" ]; then
  echo "could not remove all of $PREFIX (a file there is still in use, common on network drives): delete that folder by hand"
  exit 1
fi
echo "removed $PREFIX"
echo "sim-softcond is removed."
