#!/usr/bin/env python3
"""Compare two guest frames with a tolerance (D1d: the non-exact part of a host draw path, D2).

  tools/frame-compare.py a.frm b.frm [--tol N] [--max-bad F] [--block N]

Frames are OLIVEFRM files (Nv2a::flip_shot, the colour surface of the guest's Nth finished frame, as flip hash@N
hashes it): one header line "OLIVEFRM fmt=<hex> w=<w> h=<h> pitch=<p>" then pitch x h bytes of guest RAM
(little-endian). PPM (P6) files work too, so a host screenshot can be one side.

Per pixel the largest channel difference (8-bit RGB; alpha / X bits ignored) is taken:
  SAME    every byte of RGB equal
  CLOSE   at most --max-bad (fraction, default 0.001) of the pixels differ by more than --tol (default 8), and no
          --block x --block tile (default 16) has its mean difference over --tol (a missing object is local: the
          tile catches it even when it is under the pixel fraction)
  DIFFER  otherwise, or the sizes differ
Prints "FRAMECMP: <verdict> ..." with the counts, the largest difference, PSNR and the worst tile. Exit 0 / 1 / 2."""
import math
import sys

# NV097 SET_SURFACE_FORMAT colour formats -> (bytes per pixel, decoder to (r, g, b))


def _x1r5g5b5(v):
    return ((v >> 10) & 31) * 255 // 31, ((v >> 5) & 31) * 255 // 31, (v & 31) * 255 // 31


def _r5g6b5(v):
    return ((v >> 11) & 31) * 255 // 31, ((v >> 5) & 63) * 255 // 63, (v & 31) * 255 // 31


def _x8r8g8b8(v):
    return (v >> 16) & 255, (v >> 8) & 255, v & 255


def _b8(v):
    return v, v, v


def _g8b8(v):
    return 0, (v >> 8) & 255, v & 255


FORMATS = {0x1: (2, _x1r5g5b5), 0x2: (2, _x1r5g5b5), 0x3: (2, _r5g6b5), 0x4: (4, _x8r8g8b8), 0x5: (4, _x8r8g8b8),
           0x6: (4, _x8r8g8b8), 0x7: (4, _x8r8g8b8), 0x8: (4, _x8r8g8b8), 0x9: (1, _b8), 0xA: (2, _g8b8)}


class Frame:
    def __init__(self, w, h, rgb):
        self.w, self.h, self.rgb = w, h, rgb  # rgb: list of (r, g, b), row-major


def parse_header(line):
    f = {}
    for part in line.split()[1:]:
        k, v = part.split('=')
        f[k] = int(v, 16) if k == 'fmt' else int(v)
    return f


def load(path):
    data = open(path, 'rb').read()
    if data.startswith(b'OLIVEFRM'):
        nl = data.index(b'\n')
        hd = parse_header(data[:nl].decode())
        fmt, w, h, pitch = hd['fmt'] & 0xF, hd['w'], hd['h'], hd['pitch']
        if fmt not in FORMATS:
            raise ValueError(f'{path}: colour format {fmt:#x} unknown')
        bpp, dec = FORMATS[fmt]
        if w * bpp > pitch:
            raise ValueError(f'{path}: width {w} x {bpp} bytes over pitch {pitch}')
        body = data[nl + 1:]
        if len(body) < pitch * h:
            raise ValueError(f'{path}: {len(body)} bytes, header says {pitch * h}')
        rgb = []
        for y in range(h):
            row = y * pitch
            for x in range(w):
                o = row + x * bpp
                rgb.append(dec(int.from_bytes(body[o:o + bpp], 'little')))
        return Frame(w, h, rgb)
    if data.startswith(b'P6'):
        parts = data.split(maxsplit=4)
        w, h = int(parts[1]), int(parts[2])
        px = parts[4][:w * h * 3]
        return Frame(w, h, [tuple(px[i:i + 3]) for i in range(0, w * h * 3, 3)])
    raise ValueError(f'{path}: neither OLIVEFRM nor P6 PPM')


def compare(a, b, tol=8, max_bad=0.001, block=16):
    """-> (verdict, info dict)."""
    if (a.w, a.h) != (b.w, b.h):
        return 'DIFFER', {'why': f'size {a.w}x{a.h} vs {b.w}x{b.h}'}
    w, h = a.w, a.h
    n = w * h
    diff_px = bad = maxd = 0
    sq = 0
    tw, th = (w + block - 1) // block, (h + block - 1) // block
    tile_sum = [0] * (tw * th)
    tile_n = [0] * (tw * th)
    for i in range(n):
        pa, pb = a.rgb[i], b.rgb[i]
        d = max(abs(pa[0] - pb[0]), abs(pa[1] - pb[1]), abs(pa[2] - pb[2]))
        if d:
            diff_px += 1
            sq += (pa[0] - pb[0]) ** 2 + (pa[1] - pb[1]) ** 2 + (pa[2] - pb[2]) ** 2
            if d > maxd:
                maxd = d
            if d > tol:
                bad += 1
        t = (i // w // block) * tw + (i % w) // block
        tile_sum[t] += d
        tile_n[t] += 1
    worst_t = max(range(tw * th), key=lambda t: tile_sum[t] / tile_n[t])
    worst = tile_sum[worst_t] / tile_n[worst_t]
    mse = sq / (3 * n)
    info = {'pixels': n, 'differ': diff_px, 'over_tol': bad, 'max': maxd,
            'psnr': 'inf' if mse == 0 else f'{10 * math.log10(255 * 255 / mse):.1f}',
            'worst_tile': f'{(worst_t % tw) * block},{(worst_t // tw) * block} mean {worst:.1f}'}
    if diff_px == 0:
        return 'SAME', info
    if bad <= max_bad * n and worst <= tol:
        return 'CLOSE', info
    return 'DIFFER', info


def main(argv):
    args, opts = [], {'--tol': 8, '--max-bad': 0.001, '--block': 16}
    i = 0
    while i < len(argv):
        if argv[i] in opts:
            opts[argv[i]] = float(argv[i + 1]) if argv[i] == '--max-bad' else int(argv[i + 1])
            i += 2
        else:
            args.append(argv[i])
            i += 1
    if len(args) != 2:
        print(__doc__)
        return 2
    try:
        verdict, info = compare(load(args[0]), load(args[1]), opts['--tol'], opts['--max-bad'], opts['--block'])
    except (OSError, ValueError, KeyError) as e:
        print(f'FRAMECMP: ERROR {e}')
        return 2
    print('FRAMECMP: ' + verdict + ' ' + ' '.join(f'{k}={v}' for k, v in info.items()))
    return {'SAME': 0, 'CLOSE': 0, 'DIFFER': 1}[verdict]


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
