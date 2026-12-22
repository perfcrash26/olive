#!/usr/bin/env bash
# Console sampler analysis (tools/samples.py) in the olive-wiiu image (python3 + the objdumps it uses).
#   tools/samples.sh --a A1.log [--a A2.log ..] --b B1.log [--b B2.log ..] [--out prefix] [--no-disasm]
# Each log's folder (and --out's) is mounted read-only / read-write as /in/N; paths are rewritten to match.
set -euo pipefail
trap 'echo "!! tools/samples.sh line $LINENO: $BASH_COMMAND failed" >&2' ERR
cd "$(dirname "$0")/.."
MOUNTS=(); ARGS=(); n=0
add() {  # $1 path, $2 ro|rw -> RES: the container path (no subshell: MOUNTS and n must stick)
    local d b; d=$(cd "$(dirname "$1")" && pwd); b=$(basename "$1")
    MOUNTS+=(-v "$d:/in/$n:$2"); RES="/in/$n/$b"; n=$((n + 1))
}
while [ $# -gt 0 ]; do
    case $1 in
    --a|--b) add "$2" ro; ARGS+=("$1" "$RES"); shift 2 ;;
    --out) add "$2" rw; ARGS+=(--out "$RES"); shift 2 ;;
    *) ARGS+=("$1"); shift ;;
    esac
done
docker --context "${CTX:-desktop-linux}" run --rm -v "$PWD:/src:ro" "${MOUNTS[@]}" olive-wiiu python3 /src/tools/samples.py "${ARGS[@]}"
