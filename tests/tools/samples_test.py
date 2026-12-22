#!/usr/bin/env python3
"""tools/samples.py on hand-made logs with known answers (tests/tools/run.sh samples; gate row "tools samples").

One IR unit at 00001000 (10 words: body 0-1, guard 2-3, body 4-7, exit 8-9 out of line; instructions 00001000 at
word 0, 00001004 at word 4) sampled in two B runs (repeats), and its tier-1 block (6 words) in two A runs, one of
them with a bad sampler (generated code 10 permille: must be flagged and left out). A third B-side log without
purpose records must be flagged as untagged."""
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tools'))
import samples  # noqa: E402

UNIT = ('[olive] [irblk] 00001000 ninsn 2 words 10 body_end 8\n'
        '[olive] [irmap] 00001000 0:00001000 4:00001004\n'
        '[olive] [ircold] 00001000 8-10\n')
PURP = '[olive] [irpurp] 00001000 0:0 2:13 4:0 8:9\n'
T1 = ('[olive] [t1blk] 00001000 ninsn 2 words 6 body_end 6\n'
      '[olive] [t1map] 00001000 0:00001000 3:00001004\n'
      '[olive] [t1purp] 00001000 0:0\n')


def sample_line(permille):
    return f'[olive] SAMPLE 1000 samples (1000 with another current thread): generated code {permille} permille\n'


fails = []


def check(cond, what):
    if not cond:
        fails.append(what)
        print('SAMPLES FAIL', what)


def row(lines, title, key):
    """(A mean, A spread, B mean, B spread, extra) of a table row."""
    in_t = False
    for l in lines:
        if l.startswith('\n' + title) or l.strip() == title:
            in_t = True
            continue
        if in_t and l.split() and l.split()[0] == key:
            a, sa, b, sb, ex = l.split()[1:6]
            return float(a), int(sa), float(b), int(sb), float(ex)
        if in_t and l.startswith('\n'):
            break
    return None


def main():
    d = tempfile.mkdtemp()
    def write(name, text):
        p = os.path.join(d, name)
        open(p, 'w').write(text)
        return p
    b1 = write('b1.log', sample_line(500) + UNIT + PURP + '[olive] [sampi] 00001000 0:5 2:3 5:4 8:2\n'
               '[olive] [samphi] 00001000 4:1\n')
    b2 = write('b2.log', sample_line(520) + UNIT + PURP + '[olive] [sampi] 00001000 0:7 2:3 5:4 8:2\n'
               '[olive] [samphi] 00001000 4:1\n')
    a1 = write('a1.log', sample_line(510) + T1 + '[olive] [sampw] 00001000 0:4 3:2\n')
    abad = write('abad.log', sample_line(10) + T1 + '[olive] [sampw] 00001000 0:400 3:200\n')
    run = lambda p: samples.Run(p)
    lines = samples.report([run(a1), run(abad)], [run(b1), run(b2)], None, disasm=False)
    text = '\n'.join(lines)
    check('SANITY WARN abad.log' in text and 'SANITY LEFT OUT abad.log' in text, 'the bad-sampler run is flagged and left out')
    check('UNITS 1: 00001000' in text, 'the unit comes from the B runs\' IR maps')
    u = row(lines, 'per unit (samples = ms)', '00001000')
    check(u == (6.0, 0, 16.0, 2, 10.0), f'per unit: {u} (A 4+2, B 15 / 17 -> 16 +-2)')
    body = row(lines, 'by purpose, all units (samples = ms)', 'body')
    check(body == (6.0, 0, 10.0, 2, 4.0), f'purpose body: {body} (A 6, B 5+4 / 7+4)')
    guard = row(lines, 'by purpose, all units (samples = ms)', 'guard')
    check(guard == (0.0, 0, 3.0, 0, 3.0), f'purpose guard: {guard}')
    ex = row(lines, 'by purpose, all units (samples = ms)', 'exit')
    check(ex == (0.0, 0, 2.0, 0, 2.0), f'purpose exit (out of line): {ex}')
    hb = None
    for l in lines:
        if l.strip().startswith('helper body'):
            hb = l.split()
    check(hb is not None and float(hb[4]) == 1.0, f'helper samples: {hb}')
    r = samples.Run(b1)
    check(r.locate('ir', '00001000', 5) == (0x1004, 'body') and r.locate('ir', '00001000', 8) == (0x1004, 'stub')
          and r.locate('ir', '00001000', 1) == (0x1000, 'body'), 'locate: word -> instruction, out-of-line part')
    check(r.purpose('ir', '00001000', 3) == 'guard' and r.purpose('ir', '00001000', 4) == 'body', 'purpose lookup by record')
    nop = write('nopurp.log', sample_line(500) + UNIT + '[olive] [sampi] 00001000 0:5\n')
    lines2 = samples.report([run(a1)], [run(nop)], None, disasm=False)
    check(any('nopurp.log: 5 untagged samples' in l for l in lines2), 'untagged samples are flagged')
    print(f'SAMPLES {len(fails)} failures')
    print('SAMPLES:', 'FAIL' if fails else 'PASS')
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
