#!/bin/bash
# Builds the engine as a shared library: build/libtinyserve.so (sm_86 = RTX 30xx; change ARCH for another GPU).
set -e
cd "$(dirname "$0")/.."
source setup/cuda_env.sh
command -v nvcc > /dev/null || { echo "nvcc not found: activate the environment you installed nvidia-cuda-nvcc in"; exit 1; }
mkdir -p build
nvcc -O3 -std=c++17 -arch="${ARCH:-sm_86}" -shared -Xcompiler -fPIC -cudart static -lineinfo \
    csrc/engine.cu -o build/libtinyserve.so
echo "built build/libtinyserve.so"
