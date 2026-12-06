#!/usr/bin/env python3
"""Check a battery's RESULT lines against its battery.cfg (after pcsx_rearmed's gate check):
    gate-check.py <battery.cfg> <log> [<log>...]     (run<n>.txt / results.txt from tools/cemu-battery.sh, or udplog)
Every run= in the cfg must have a RESULT with status=OK, and:
  - NOVIDEO: its checkpoint hashes must not all be the same when it has 2+ checkpoints (a frozen picture);
  - SILENT: runs named in a '# audio: <run> [<run>...]' comment must have audio_nonzero > 0;
  - '# hash: <a> <b>' comments: those runs' checkpoint hashes must be identical;
  - '# pair: <a> <b> [what]' comments: printed as wall-time deltas (A/B), not checked.
The last RESULT of a run counts (a later launch replaces an earlier one). Exit 1 on any failure."""
import re
import sys


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    cfg = open(sys.argv[1], encoding='utf-8', errors='replace').read().splitlines()
    runs, hashes, pairs, audio = [], [], [], set()
    for line in cfg:
        s = line.strip()
        if s.startswith('run='):
            runs.append(s[4:].split()[0])
        m = re.match(r'#\s*hash:\s*(\S+)\s+(\S+)', s)
        if m:
            hashes.append((m.group(1), m.group(2)))
        m = re.match(r'#\s*pair:\s*(\S+)\s+(\S+)\s*(.*)', s)
        if m:
            pairs.append((m.group(1), m.group(2), m.group(3)))
        m = re.match(r'#\s*audio:\s*(.+)', s)
        if m:
            audio.update(m.group(1).split())
    res = {}
    for path in sys.argv[2:]:
        for line in open(path, encoding='utf-8', errors='replace'):
            m = re.search(r'RESULT (\S+) status=(\S+)(.*)', line)
            if not m:
                continue
            kv = dict(re.findall(r'(\w+)=(\S+)', m.group(3)))
            ck = {k: v for k, v in kv.items() if re.fullmatch(r'v\d+', k)}
            res[m.group(1)] = {'status': m.group(2), 'kv': kv, 'ck': ck}
    fails = []
    print(f"{'run':<24} {'status':<8} {'wall ms':>9} {'vblanks':>8} {'audio nz':>10}  checkpoints")
    for r in runs:
        e = res.get(r)
        if not e:
            fails.append(f'{r}: no RESULT')
            print(f'{r:<24} MISSING')
            continue
        kv, ck = e['kv'], e['ck']
        print(f"{r:<24} {e['status']:<8} {kv.get('wall', '-'):>9} {kv.get('vblanks', '-'):>8} {kv.get('audio_nonzero', '-'):>10}  "
              + ' '.join(f'{k}={v}' for k, v in sorted(ck.items(), key=lambda x: int(x[0][1:]))))
        if e['status'] != 'OK':
            fails.append(f"{r}: status={e['status']}")
        if len(ck) >= 2 and len(set(ck.values())) == 1:
            fails.append(f'{r}: NOVIDEO (every checkpoint hash {next(iter(ck.values()))})')
        if r in audio and int(kv.get('audio_nonzero', '0') or 0) == 0:
            fails.append(f'{r}: SILENT')
    for a, b in hashes:
        if a in res and b in res and res[a]['ck'] != res[b]['ck']:
            fails.append(f'hash {a} vs {b}: {res[a]["ck"]} != {res[b]["ck"]}')
    for a, b, what in pairs:
        if a in res and b in res:
            key = 'fps_win' if 'fps_win' in res[a]['kv'] and 'fps_win' in res[b]['kv'] else 'fps'  # a scene window if there is one
            fa, fb = float(res[a]['kv'].get(key, 0) or 0), float(res[b]['kv'].get(key, 0) or 0)
            if fa:  # the game's own frame rate: wall time misleads when a variant makes the game skip frames
                print(f'pair {a} -> {b} {what}: {fa} -> {fb} game {key} ({(fb - fa) * 100.0 / fa:+.1f} %)')
                continue
            wa, wb = int(res[a]['kv'].get('wall', 0) or 0), int(res[b]['kv'].get('wall', 0) or 0)
            if wa:
                print(f'pair {a} -> {b} {what}: {wa} -> {wb} ms ({(wb - wa) * 100.0 / wa:+.1f} %)')
    for f in fails:
        print('FAIL', f)
    print('GATE', 'FAIL' if fails else 'OK', f'({len(runs)} runs)')
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
