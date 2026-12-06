# suite-report.py < log: summarize `[olive] GATE <engine> <name> PASS|FAIL ... [N ms]` lines (the last run in the log)
import re, sys
lines = sys.stdin.read().splitlines()
start = 0
for i, l in enumerate(lines):
    if 'olivesuite start' in l: start = i  # last run only
gates, order, suite = {}, [], None
for l in lines[start:]:
    m = re.search(r'\[olive\] GATE (\S+)\s+(\S+)\s+(PASS|FAIL)\s+(.*)\[(\d+) ms\]', l)
    if m:
        eng, name, res, detail, ms = m.groups()
        if name not in gates: gates[name] = {}; order.append(name)
        gates[name][eng] = (res, int(ms), detail.strip())
    m = re.search(r'\[olive\] SUITE (.*)', l)
    if m: suite = m.group(1)
print(f"{'gate':20} {'jit':>6} {'jit ms':>8} {'interp':>6} {'int ms':>8} {'speedup':>8}")
for n in order:
    j, i = gates[n].get('jit'), gates[n].get('interp')
    sp = f"{i[1] / j[1]:.1f}x" if j and i and j[1] > 0 else ''
    print(f"{n:20} {j[0] if j else '-':>6} {j[1] if j else '':>8} {i[0] if i else '-':>6} {i[1] if i else '':>8} {sp:>8}")
for n in order:
    for e, v in gates[n].items():
        if v[0] == 'FAIL': print(f"FAIL {e} {n}: {v[2]}")
print('SUITE', suite or '(no summary yet: still running?)')
