#!/usr/bin/env bash
# tools/check-settings.py in Docker (the switch table against the code; --doc writes docs/SETTINGS.md)
# A git worktree made in Docker (.git a file naming /p/<repo>/.git/worktrees/...): the parent folder is mounted at /p
# read-only, so git in the container finds the repository
cd "$(dirname "$0")/.." || exit 1
P=(); [ -f .git ] && P=(-v "$(cd .. && pwd):/p:ro")
exec docker --context desktop-linux run --rm -v "$PWD:/r" "${P[@]}" -w /r wut-tools:latest \
  bash -c 'git config --global --add safe.directory "*" && python3 tools/check-settings.py "$@"' _ "$@"
