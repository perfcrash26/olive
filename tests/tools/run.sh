#!/usr/bin/env bash
# Tests of the analysis tools (tools/*.py) in the olive-wiiu image (python3):
#   tests/tools/run.sh samples      tools/samples.py on hand-made logs (samples_test.py)
#   tests/tools/run.sh costmodel    tools/costmodel.py's parsing, fit and prediction (costmodel_test.py)
#   tests/tools/run.sh framecompare tools/frame-compare.py on hand-made frames (framecompare_test.py)
set -euo pipefail
cd "$(dirname "$0")/../.."
WHAT="${1:-samples}"
docker --context "${CTX:-desktop-linux}" run --rm -v "$PWD:/src:ro" olive-wiiu python3 "/src/tests/tools/${WHAT}_test.py"
