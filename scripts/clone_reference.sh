#!/usr/bin/env bash
set -euo pipefail

DEST="${1:-reference/ddae-original}"
URL="https://github.com/Shanghua-Zhang/Deep-Denoising-Autoencoder-for-Seismic-Random-Noise-Attenuation.git"

if [ -d "$DEST/.git" ]; then
  echo "Reference repository already exists at $DEST"
  exit 0
fi

mkdir -p "$(dirname "$DEST")"
git clone --depth 1 "$URL" "$DEST"
