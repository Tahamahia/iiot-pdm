#!/usr/bin/env bash
# Download the CWRU bearing data used in this project (12 kHz & 48 kHz drive end + healthy baseline)
# from the public GitHub mirror, without pulling the whole repository history.
set -euo pipefail
DEST="${1:-data/cwru_mirror}"
git clone --depth 1 --filter=blob:none --no-checkout https://github.com/XiongMeijing/CWRU-1 "$DEST"
git -C "$DEST" sparse-checkout set --no-cone 'Data/12k_DE/*' 'Data/12k_FE/*' 'Data/48k_DE/*' 'Data/Normal/*'
git -C "$DEST" checkout
ln -sfn "$(cd "$DEST" && pwd)/Data" data/cwru
echo "CWRU data ready in data/cwru"
