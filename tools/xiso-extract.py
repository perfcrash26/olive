# xiso-extract.py image.iso outdir : unpack an Xbox disc image (XDVDFS) into a folder (python:3-alpine, no deps)
# Handles plain xiso images (volume at 0x10000) and full redump images (game partition at 0x18300000).
import os
import struct
import sys

SECTOR = 2048
MAGIC = b"MICROSOFT*XBOX*MEDIA"


def main():
    iso, out = sys.argv[1], sys.argv[2]
    f = open(iso, "rb")
    base = None
    for off in (0, 0x18300000, 0x0FD90000, 0x02080000):
        f.seek(off + 32 * SECTOR)
        if f.read(20) == MAGIC:
            base = off
            break
    if base is None:
        sys.exit("not an Xbox disc image")
    f.seek(base + 32 * SECTOR + 20)
    root_sector, root_size = struct.unpack("<II", f.read(8))
    count = [0, 0]

    def walk(sector, size, path):
        if size == 0:
            return
        f.seek(base + sector * SECTOR)
        table = f.read(size)
        seen = set()

        def entry(o):
            if o in seen or o * 4 + 14 > len(table):
                return
            seen.add(o)
            left, right, start, length, attr, nlen = struct.unpack_from("<HHIIBB", table, o * 4)
            if left == 0xFFFF and right == 0xFFFF and start == 0xFFFFFFFF:
                return
            name = table[o * 4 + 14 : o * 4 + 14 + nlen].decode("latin-1")
            target = os.path.join(path, name)
            if attr & 0x10:
                os.makedirs(target, exist_ok=True)
                walk(start, length, target)
                count[1] += 1
            else:
                f.seek(base + start * SECTOR)
                with open(target, "wb") as w:
                    left_bytes = length
                    while left_bytes:
                        chunk = f.read(min(left_bytes, 1 << 20))
                        if not chunk:
                            break
                        w.write(chunk)
                        left_bytes -= len(chunk)
                count[0] += 1
            here = f.tell()
            if left and left != 0xFFFF:
                entry(left)
            if right and right != 0xFFFF:
                entry(right)
            f.seek(here)

        entry(0)

    os.makedirs(out, exist_ok=True)
    walk(root_sector, root_size, out)
    print("%d files, %d directories -> %s" % (count[0], count[1], out))


main()
