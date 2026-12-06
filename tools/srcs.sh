#!/bin/sh
# Print the sources of the given groups of src/sources.list, space separated, in list order.
# usage: tools/srcs.sh [-p prefix] [-s suffix] group...   e.g. tools/srcs.sh -p /src/ -s .cpp cpu jit
#   (no options: "src/cpu/x86_decode ..." as the xargs builds want them)
set -eu
P= S=
while [ $# -gt 0 ]; do
    case $1 in
    -p) P=$2; shift 2 ;;
    -s) S=$2; shift 2 ;;
    *) break ;;
    esac
done
awk -v groups=" $* " -v p="$P" -v s="$S" '
    /^#/ || NF < 2 { next }
    index(groups, " " $1 " ") { out = out (out == "" ? "" : " ") p $2 s }
    END { print out }' "$(dirname "$0")/../src/sources.list"
