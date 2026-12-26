#!/bin/bash
# Puts the CUDA 13.0 compiler (installed from NVIDIA's PyPI packages, no admin rights needed) on the PATH.
# Use:  source setup/cuda_env.sh      (looks in the active Python environment; set VENV to use another one)
VENV=${VENV:-${VIRTUAL_ENV:-$(python -c 'import sys; print(sys.prefix)')}}
for CUDA_HOME in "$VENV"/lib/python3*/site-packages/nvidia/cu13; do break; done
export CUDA_HOME
export PATH="$CUDA_HOME/bin:$VENV/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib:${LD_LIBRARY_PATH:-}"
export LIBRARY_PATH="$CUDA_HOME/lib:${LIBRARY_PATH:-}"            # for the linker
