# thumb-compare.py screenshot.ppm udplog.txt : compare the console's THUMB lines (olive, vblank 361) with a
# host screenshot of the same frame (tools/run-xbe.sh X.xbe <Minstr> --shot 361 out.ppm). Prints the mean and
# largest per-channel difference over the 16x12 blocks. python:3-alpine, no deps.
import re, sys

def ppm(path):
    d = open(path, "rb").read()
    parts = d.split(maxsplit=4)
    w, h = int(parts[1]), int(parts[2])
    return w, h, parts[4][:w * h * 3]

w, h, px = ppm(sys.argv[1])
ref = []
for by in range(12):
    row = []
    for bx in range(16):
        x0, x1, y0, y1 = bx * w // 16, (bx + 1) * w // 16, by * h // 12, (by + 1) * h // 12
        s = [0, 0, 0]
        for y in range(y0, y1):
            for x in range(x0, x1):
                for c in range(3):
                    s[c] += px[(y * w + x) * 3 + c]
        n = (x1 - x0) * (y1 - y0)
        row.append([v // n for v in s])
    ref.append(row)
got = {}
for line in open(sys.argv[2], errors="replace"):
    m = re.search(r"THUMB (\d\d) ((?:[0-9a-f]{6} ?){16})", line)
    if m:
        got[int(m.group(1))] = [[int(t[i:i + 2], 16) for i in (0, 2, 4)] for t in m.group(2).split()]
if len(got) < 12:
    sys.exit("only %d THUMB lines in %s" % (len(got), sys.argv[2]))
diffs = [abs(got[y][x][c] - ref[y][x][c]) for y in range(12) for x in range(16) for c in range(3)]
print("blocks 16x12: mean |diff| %.2f, max %d (0 = identical)" % (sum(diffs) / len(diffs), max(diffs)))
