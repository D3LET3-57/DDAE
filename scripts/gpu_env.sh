#!/usr/bin/env bash
# Make pip-installed NVIDIA CUDA libraries visible to TensorFlow.
# Source this before importing TensorFlow in GPU jobs.

ENV_PREFIX="${DDAE_ENV_PREFIX:-$HOME/.conda/envs/ddae}"
NVIDIA_DIR="$ENV_PREFIX/lib/python3.11/site-packages/nvidia"

if [ -d "$NVIDIA_DIR" ]; then
  _nvidia_libs="$(find "$NVIDIA_DIR" -maxdepth 2 -type d -name lib | paste -sd:)"
  export LD_LIBRARY_PATH="${_nvidia_libs}:${LD_LIBRARY_PATH:-}"
fi
