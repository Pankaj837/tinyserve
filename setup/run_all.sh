#!/bin/bash
# Everything from scratch: build, export weights, reference outputs, tests, quality and speed.
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH=.
PY=${PY:-python}
bash setup/build.sh
$PY -m src.tinyserve.export
$PY -m src.tinyserve.reference
$PY -m pytest -q
$PY -m src.tinyserve.quality
$PY -m src.tinyserve.fresh
$PY -m src.tinyserve.bench
$PY -m src.tinyserve.record
$PY -m src.tinyserve.make_results
