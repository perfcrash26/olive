#!/usr/bin/env bash
# Run nxdk_pgraph_tests suites on the host runner and compare the saved images with the hardware goldens.
#   tools/pgraph-tests.sh "Suite name" ["Suite name"...]     (names as in ref/pgraph_release/sample-config.json)
# Inputs: ref/pgraph_release/disc (tools/xiso-extract.py of the release xiso), ref/pgraph_golden (golden results).
# Output: out/olive/pgraph/<suite>/<test>.png and a table: test, mean abs difference, % of pixels off by > 16
# (also saved as results.txt). BASELINE=<results.txt of an earlier run> adds REGRESSED lines for images more than
# 0.5 points worse than there.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(cd ../.. && pwd)"
OUT="${PGOUT:-$ROOT/out/olive/pgraph}"
LIMIT="${LIMIT:-60000}"  # million instructions
rm -rf "$OUT"; mkdir -p "$OUT/fs/cdrom0" "$OUT/fs/hdd0/p1"
cp -R ref/pgraph_release/disc/. "$OUT/fs/cdrom0/"
# config: only the named suites, start at once, shut down when done
docker run --rm -v "$PWD/ref/pgraph_release:/r:ro" -v "$OUT/fs/cdrom0:/o" python:3-alpine python3 -I -c '
import json, sys
d = json.load(open("/r/sample-config.json"))
want = set(sys.argv[1:])
missing = want - set(d["test_suites"])
if missing: sys.exit("unknown suites: %s" % sorted(missing))
for name, suite in d["test_suites"].items():
    suite["skipped"] = name not in want
s = d["settings"]
s.update(enable_autorun_immediately=True, enable_shutdown_on_completion=True, delay_milliseconds_before_exit=0,
         output_directory_path="e:/nxdk_pgraph_tests", enable_progress_log=True)
json.dump(d, open("/o/nxdk_pgraph_tests_config.json", "w"), indent=1)
' "$@"
docker --context "${CTX:-desktop-linux}" run --rm -e OLIVE_TRACE_ALLOC -e OLIVE_TRACE_KCALL -e OLIVE_TRACE_PGRAPH -v "$PWD:/src:ro" -v "$OUT/fs:/fs" olive-x86test bash -c "
  set -e
  export SF=/src/third_party/softfloat/source
  /src/tools/build-softfloat.sh
  cd /tmp && for s in \$(/src/tools/srcs.sh cpu jit machine gpu) frontends/host/olive_run; do echo \$s; done |
    xargs -P8 -I{} sh -c 'mkdir -p /tmp/o/\$(dirname {}) && g++ -std=c++17 -O2 -g -I/src/src -I/src/src/cpu/softfloat_platform -I\$SF/include -I\$SF/8086 -c /src/{}.cpp -o /tmp/o/{}.o'
  g++ -o /tmp/olive_run \$(find /tmp/o -name '*.o') /tmp/libsoftfloat.a
  /tmp/olive_run /fs/cdrom0/default.xbe $LIMIT --fs /fs > /fs/run.log 2>&1 || true
  grep -a '^\[pgraph\]\|^\[mcpx\]\|not supported\|not implemented\|fault\|unimplemented' /fs/run.log | sort | uniq -c | sort -rn | head -20
  grep -av '^\[nv2a\]\|^\[pgraph\]' /fs/run.log | tail -4
" 2>&1 | grep -v "^/src/third_party"
[ -d "$OUT/fs/hdd0/p1/nxdk_pgraph_tests" ] || { echo "no results written"; exit 1; }
cp -R "$OUT/fs/hdd0/p1/nxdk_pgraph_tests/." "$OUT/"
docker --context desktop-linux run --rm -v "$OUT:/o" -v "$PWD/ref/pgraph_golden/results:/g:ro" wiiu-tools python3 -I -c '
import os
from PIL import Image, ImageChops
rows = []
for dp, dn, fn in sorted(os.walk("/o")):
    if dp.startswith("/o/fs"): continue
    for f in sorted(fn):
        if not f.endswith(".png"): continue
        rel = os.path.relpath(os.path.join(dp, f), "/o")
        g = os.path.join("/g", rel)
        if not os.path.exists(g):
            rows.append((rel, "no golden", "")); continue
        a = Image.open(os.path.join(dp, f)).convert("RGB"); b = Image.open(g).convert("RGB")
        if a.size != b.size:
            rows.append((rel, "size %sx%s vs %sx%s" % (a.size + b.size), "")); continue
        d = ImageChops.difference(a, b).convert("L")
        h = d.histogram(); n = a.size[0] * a.size[1]
        mean = sum(i * c for i, c in enumerate(h)) / n
        off = sum(h[17:]) * 100.0 / n
        rows.append((rel, "%.2f" % mean, "%.2f%%" % off))
for r in rows: print("%-70s %10s %10s" % r)
print("%d images" % len(rows))
with open("/o/results.txt", "w") as f:
    for r in rows: f.write("%s %s %s\n" % r)
' | tee /dev/stderr > /dev/null
if [ -n "${BASELINE:-}" ] && [ -f "$BASELINE" ]; then
  awk 'NR == FNR { if ($3 ~ /%$/) { v = $3; sub("%", "", v); base[$1] = v } next }
       $3 ~ /%$/ { v = $3; sub("%", "", v); if (($1 in base) && v + 0 > base[$1] + 0.5) printf "REGRESSED %s %s%% -> %s%%\n", $1, base[$1], v }' \
      "$BASELINE" "$OUT/results.txt"
fi

