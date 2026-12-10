#!/usr/bin/env bash
# tools/check-titles.py in Docker: no title names or title-folder includes outside src/titles (allowlist:
# tools/check-titles-allow.txt). A git worktree made in Docker: the parent folder is mounted at /p read-only, as in
# tools/check-settings.sh
cd "$(dirname "$0")/.." || exit 1
. tools/host.sh
P=(); [ -f .git ] && P=(-v "$(cd .. && pwd):/p:ro")
exec docker --context desktop-linux run --rm -v "$PWD:/r:ro" "${P[@]}" -w /r "$TOOLS_IMAGE" \
  bash -c 'git config --global --add safe.directory "*" && python3 tools/check-titles.py "$@"' _ "$@"
