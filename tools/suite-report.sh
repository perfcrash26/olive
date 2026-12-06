#!/usr/bin/env bash
# Summarize the last olivesuite run in out/hw/udplog.txt (or a given log): tools/suite-report.sh [log]
# The log is read on the host (the Docker view of a growing udplog.txt can be stale) and piped into Python in Docker.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
LOG="${1:-$HERE/../../../out/hw/udplog.txt}"
cat "$LOG" | docker run --rm -i -v "$HERE/suite-report.py:/r.py:ro" python:3-alpine python3 -I /r.py
