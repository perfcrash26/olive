#!/usr/bin/env bash
# Game files into a Cemu container's SD card (CTX, NAME set; used by tools/cemu-battery.sh):
#   tools/cemu-prep.sh <fsroot> <game-dir> [state-dir]
# fsroot: the kit's fsroot.txt folder under sd:/wiiu/olive ("" = the default fs/ with state.xst beside it).
# game-dir: holds cdrom0/ (and hdd0/). state-dir: holds state.xst and the hdd0/ that matches it (copied over).
set -euo pipefail
FSROOT="$1"; GAME="$2"; STATE="${3:-}"
D="docker --context $CTX"
SD=/home/cemu/.local/share/Cemu/sdcard/wiiu/olive
DIR="$SD/${FSROOT:-fs}"
$D exec -u 0 "$NAME" mkdir -p "$DIR"
tar -C "$GAME" -cf - $(cd "$GAME" && ls -d cdrom0 hdd0 2>/dev/null) | $D exec -i -u 0 "$NAME" tar -C "$DIR" -xf -
if [ -n "$STATE" ]; then
  [ -d "$STATE/hdd0" ] && tar -C "$STATE" -cf - hdd0 | $D exec -i -u 0 "$NAME" tar -C "$DIR" -xf -
  if [ -n "$FSROOT" ]; then DEST="$DIR/state.xst"; else DEST="$SD/state.xst"; fi
  $D cp "$STATE/state.xst" "$NAME:$DEST"
fi
$D exec -u 0 "$NAME" chown -R cemu "$SD"
