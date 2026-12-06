#!/usr/bin/env bash
# tools/check-settings.py in Docker (the switch table against the code; --doc writes docs/SETTINGS.md)
cd "$(dirname "$0")/.." && exec docker --context desktop-linux run --rm -v "$PWD:/r" -w /r wut-tools:latest \
  bash -c 'git config --global --add safe.directory /r && python3 tools/check-settings.py "$@"' _ "$@"
