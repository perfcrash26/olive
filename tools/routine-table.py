#!/usr/bin/env python3
"""routine-table.py <log>...: BENCHF / BENCHA lines of the console bench (markers blockbench, apubench) as Markdown.

Cycles per call, "l1" (L1 caches emptied first: closest to a call inside a frame); several captures of a routine are
averaged. Ratios are against tier 1: above 1.00 is faster. A row whose end state differs from the interpreter's
(flags not 0) is left out and counted; a native that refused its call, or a tier-2 run that made no unit, shows "-".
Rows named x87:<operation> and sse:<operation> (marker x87bench) become cycles per operation: warm, less the operation's
base row (the loop, an operand load ...: src/jit/x87_ops.h, sse_ops.h), over the 32 operations of a routine.
"""
import collections
import os
import re
import sys

F = re.compile(r'BENCHF (\w+) (\S+) (t1|t2|t1n|t2n) insns (\d+) warm (\d+) l1 (\d+) mem (\d+) tier2 (\w+) '
               r'natives (\d+) refused (\d+) granules \d+ flags (\d+)')
A = re.compile(r'BENCHA (\w+) frames (\d+) voices (\d+) cycles (\d+) voice (\d+) jobs (\w+)')
rows, names, bad, audio = collections.OrderedDict(), {}, [], []
OPS = 32
SETS = ('x87', 'sse')
ops = {k: collections.OrderedDict() for k in SETS}
BASE = {k: {} for k in SETS}  # operation -> the row whose time is taken off ("": it is such a row), from the tables
for k in SETS:
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src', 'jit', k + '_ops.h')) as f:
        BASE[k] = dict(re.findall(r'\{"(\w+)", "(\w*)", \d+, \{0x', f.read()))
for path in sys.argv[1:]:
    seen = set()  # a UDP log repeats lines
    for line in open(path, errors='replace'):
        m = F.search(line) or A.search(line)
        if not m or m.group(0) in seen:
            continue
        seen.add(m.group(0))
        if m := F.search(line):
            eip, name, engine, insns, warm, l1, mem, unit, ran, refused, flags = m.groups()
            if flags != '0':
                bad.append(f"{name if ':' in name else eip} {engine} flags {flags}")
                continue
            if name[:4] in ('x87:', 'sse:'):
                r = ops[name[:3]].setdefault(name[4:], collections.defaultdict(list))
                if engine != 't2' or unit == 'unit':
                    r[engine].append((int(warm), int(l1), int(mem)))
                continue
            names[eip] = name
            r = rows.setdefault(eip, collections.defaultdict(list))
            r['insns'].append(int(insns))
            if engine == 't2' and unit != 'unit':
                continue
            if engine in ('t1n', 't2n') and (int(refused) or not int(ran)):
                continue
            r[engine].append((int(warm), int(l1), int(mem)))
        elif m := A.search(line):
            audio.append(m.groups())


def mean(v, i):
    return sum(x[i] for x in v) / len(v) if v else None


def cell(r, engine):
    v, base = mean(r[engine], 1), mean(r['t1'], 1)
    return '-' if v is None else f'{v:.0f}' if engine == 't1' or not base else f'{v:.0f} ({base / v:.2f}x)'


print('| Routine | Native | Guest instructions | Tier 1 | Tier 2 | Tier 1 + natives | Tier 2 + natives |')
print('|---|---|---|---|---|---|---|')
for eip, r in sorted(rows.items()):
    n = sum(r['insns']) / len(r['insns'])
    print(f"| {eip.lstrip('0')} | {names[eip]} | {n:.0f} | " + ' | '.join(cell(r, e) for e in ('t1', 't2', 't1n', 't2n')) + ' |')
for k in SETS:
    if not ops[k]:
        continue
    print(f'\n| {k} operation | Tier 1, cycles | Tier 2, cycles | Tier 2 against tier 1 |\n|---|---|---|---|')
    bases = set(BASE[k].values())
    for op, r in ops[k].items():
        if op == 'loop' or (k == 'x87' and op in bases):
            continue
        base = ops[k].get(BASE[k].get(op, ''), {})
        v = [(mean(r[e], 0) - mean(base[e], 0)) / OPS if r.get(e) and base.get(e) else None for e in ('t1', 't2')]
        ratio = f'{v[0] / v[1]:.2f}x' if None not in v and v[1] > 0 else '-'
        print(f'| {op} | ' + ' | '.join('-' if q is None else f'{q:.1f}' for q in v) + f' | {ratio} |')
if audio:
    print('\n| Voice engine | Voices | Cycles a frame | Cycles a voice | Job hash |\n|---|---|---|---|---|')
    for mode, _, voices, cycles, voice, jobs in audio:
        print(f'| {mode} | {int(voices) / 10:.1f} | {cycles} | {voice} | {jobs} |')
print(f'\n{len(bad)} rows left out (end state differs)' + (': ' + ', '.join(bad) if bad else ''))
