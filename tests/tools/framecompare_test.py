#!/usr/bin/env python3
"""tools/frame-compare.py on hand-made frames with known answers (tests/tools/run.sh framecompare; gate row
"tools framecompare").

A 64x48 X8R8G8B8 frame (gradient) against: itself (SAME); +-2 noise everywhere (CLOSE); one channel of a
16x16 object wrong by 60 (DIFFER by the tile rule at any pixel fraction); 24 isolated
pixels off by 30 (CLOSE at max-bad 0.02, DIFFER at the default); another size (DIFFER). R5G6B5 and X1R5G5B5
decode, a PPM side, pitch padding, and a truncated file (ERROR)."""
import os
import subprocess
import sys
import tempfile

TOOLS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tools')
sys.path.insert(0, TOOLS)
fc = __import__('frame-compare')

W, H = 64, 48
fails = []


def check(name, cond, detail=''):
    if not cond:
        fails.append(f'{name} {detail}')
    print(('ok   ' if cond else 'FAIL ') + name + (f' ({detail})' if detail else ''))


def frm(path, fmt, w, h, pitch, pixels, bpp):
    with open(path, 'wb') as f:
        f.write(f'OLIVEFRM fmt={fmt:x} w={w} h={h} pitch={pitch}\n'.encode())
        body = bytearray(pitch * h)
        for y in range(h):
            for x in range(w):
                o = y * pitch + x * bpp
                body[o:o + bpp] = pixels[y * w + x].to_bytes(bpp, 'little')
        f.write(bytes(body))


def base():
    return [(0xFF << 24) | ((x * 4) << 16) | ((y * 5) << 8) | ((x + y) & 255) for y in range(H) for x in range(W)]


def clamp(v):
    return max(0, min(255, v))


def run(a, b, *opts):
    r = subprocess.run([sys.executable, os.path.join(TOOLS, 'frame-compare.py'), a, b, *opts],
                       capture_output=True, text=True)
    return r.returncode, r.stdout.strip()


with tempfile.TemporaryDirectory() as d:
    p = lambda n: os.path.join(d, n)  # noqa: E731
    ref = base()
    frm(p('a.frm'), 0x4, W, H, W * 4 + 16, ref, 4)  # pitch padding: 16 bytes a row the reader must skip

    rc, out = run(p('a.frm'), p('a.frm'))
    check('same', rc == 0 and out.startswith('FRAMECMP: SAME') and 'max=0' in out, out)

    noise = [(v & 0xFF000000) | (clamp(((v >> 16) & 255) + (2 if i % 3 else -2)) << 16) |
             (clamp(((v >> 8) & 255) - 1) << 8) | (v & 255) for i, v in enumerate(ref)]
    frm(p('noise.frm'), 0x4, W, H, W * 4, noise, 4)
    rc, out = run(p('a.frm'), p('noise.frm'))
    check('noise is close', rc == 0 and out.startswith('FRAMECMP: CLOSE') and 'max=2' in out, out)

    obj = list(ref)  # 16x16 object at (16, 16): blue off by 60 (256 of 3072 pixels = 8 %: the pixel rule alone
    for y in range(16, 32):  # would need max-bad 0.1; the tile rule must catch it at any max-bad)
        for x in range(16, 32):
            v = obj[y * W + x]
            obj[y * W + x] = (v & ~0xFF) | clamp((v & 255) + 60)
    frm(p('obj.frm'), 0x4, W, H, W * 4, obj, 4)
    rc, out = run(p('a.frm'), p('obj.frm'), '--max-bad', '0.5')
    check('missing object differs (tile rule)', rc == 1 and out.startswith('FRAMECMP: DIFFER') and
          'worst_tile=16,16' in out, out)

    dots = list(ref)  # 24 isolated pixels (every 8th of rows 0, 20, 40) off by 30 in red
    k = 0
    for y in range(0, H, 20):
        for x in range(0, W, 8):
            if k < 40:
                v = dots[y * W + x]
                dots[y * W + x] = (v & 0xFF00FFFF) | (clamp(((v >> 16) & 255) + 30) << 16)
                k += 1
    frm(p('dots.frm'), 0x4, W, H, W * 4, dots, 4)
    rc, out = run(p('a.frm'), p('dots.frm'))
    check('scattered pixels differ at the default fraction', rc == 1 and 'over_tol=' in out, out)
    rc2, out2 = run(p('a.frm'), p('dots.frm'), '--max-bad', '0.02', '--block', '64')
    check('scattered pixels close at max-bad 0.02', rc2 == 0 and out2.startswith('FRAMECMP: CLOSE'), out2)

    frm(p('small.frm'), 0x4, W - 1, H, (W - 1) * 4, [v for i, v in enumerate(ref) if i % W != W - 1], 4)
    rc, out = run(p('a.frm'), p('small.frm'))
    check('size differs', rc == 1 and 'size' in out, out)

    # 16-bit formats decode to the same 8-bit colours as their 32-bit equivalent
    c565 = [((x & 31) << 11) | ((y & 63) << 5) | ((x + y) & 31) for y in range(H) for x in range(W)]
    frm(p('c565.frm'), 0x3, W, H, W * 2, c565, 2)
    c888 = [(((x & 31) * 255 // 31) << 16) | (((y & 63) * 255 // 63) << 8) | (((x + y) & 31) * 255 // 31)
            for y in range(H) for x in range(W)]
    frm(p('c888.frm'), 0x4, W, H, W * 4, c888, 4)
    rc, out = run(p('c565.frm'), p('c888.frm'))
    check('r5g6b5 decode', rc == 0 and out.startswith('FRAMECMP: SAME'), out)

    c555 = [(1 << 15) | ((x & 31) << 10) | ((y & 31) << 5) | ((x + y) & 31) for y in range(H) for x in range(W)]
    frm(p('c555.frm'), 0x2, W, H, W * 2, c555, 2)
    c888b = [(((x & 31) * 255 // 31) << 16) | (((y & 31) * 255 // 31) << 8) | (((x + y) & 31) * 255 // 31)
             for y in range(H) for x in range(W)]
    frm(p('c888b.frm'), 0x5, W, H, W * 4, c888b, 4)
    rc, out = run(p('c555.frm'), p('c888b.frm'))
    check('x1r5g5b5 decode (alpha bit ignored)', rc == 0 and out.startswith('FRAMECMP: SAME'), out)

    with open(p('a.ppm'), 'wb') as f:  # the same frame as a P6 PPM
        f.write(f'P6\n{W} {H}\n255\n'.encode())
        f.write(bytes(c for v in ref for c in ((v >> 16) & 255, (v >> 8) & 255, v & 255)))
    rc, out = run(p('a.frm'), p('a.ppm'))
    check('ppm side', rc == 0 and out.startswith('FRAMECMP: SAME'), out)

    with open(p('a.frm'), 'rb') as f:
        data = f.read()
    with open(p('cut.frm'), 'wb') as f:
        f.write(data[:len(data) // 2])
    rc, out = run(p('a.frm'), p('cut.frm'))
    check('truncated file is an error', rc == 2 and 'ERROR' in out, out)

print('FRAMECOMPARE: ' + ('PASS' if not fails else f'FAIL ({len(fails)}: {"; ".join(fails)})'))
sys.exit(1 if fails else 0)
