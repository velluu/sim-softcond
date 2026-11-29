#!/bin/bash
# Double-click to install sim-softcond (macOS). Needs internet for Python and PyTorch.
cd "$(dirname "$0")" || exit 1
bash ./install.sh "$@"
echo
read -r -p "Press Return to close this window. " _
