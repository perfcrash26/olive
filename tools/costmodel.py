#!/usr/bin/env python3
"""Offline cost model (plan T5 / S1): console samples = executed PowerPC words x a cost per word class.

Executed words come from the unit harness (tools/unit.sh: olive_unit on the exact guest profile, tier 2 or --tier1,
optionally --noguard), measured samples from console sampler logs (tools/samples.py's booking, same units).
  fit:      a cost per word class (int, load, store, branch, indirect, fp, spr; the harness's WORDSCLS lines),
            non-negative least squares over every (fit run, purpose) row: one cost per class, whichever tier or
            purpose emitted the word. "helper body" (samples inside called helpers) gets its own cost per helper word
            (A per-purpose constant was tried first and rejected: tier 1 and tier 2 body words cost 2.4 vs 3.4
            samples per million, so words alone do not transfer between tiers)
  predict:  a variant's samples = its executed words x the constants
  check:    each --delta X,Y: predicted (Y - X) against measured (Y - X); accepted within --tolerance (25 %)
    costmodel.py --fit NAME=words.txt:log[,log..] ... --predict NAME=words.txt ... --measure NAME=log[,log..] ...
                 --delta X,Y ... [--tolerance 0.25]
Purposes without executed words ("helper body": samples inside helpers) are charged to the helper-call words.
Prints COST lines; the last: "COST: PASS" (every delta within tolerance) or "COST: FAIL".
"""
import argparse
import collections
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import samples  # noqa: E402

SAMPLE_NAME = {'helper': 'helper call'}  # harness purpose name -> the sampler's


CLASSES = ['int', 'load', 'store', 'branch', 'indirect', 'fp', 'spr']
PRIOR = {'int': 1, 'load': 2, 'store': 2, 'branch': 1, 'indirect': 7, 'fp': 3.5, 'spr': 5.5}  # espbench (I6), cycles


def read_words(path):
    """Harness totals: purpose -> {class: executed words} (WORDSCLS lines)."""
    out = {}
    for l in open(path, errors='replace'):
        m = re.match(r'^WORDSCLS (.+?):((?: \w+=\d+)+)\s*$', l)
        if m:
            out[SAMPLE_NAME.get(m.group(1), m.group(1))] = {c: float(n) for c, n in re.findall(r'(\w+)=(\d+)', m.group(2))}
    if not out:
        raise SystemExit(f'{path}: no WORDSCLS lines (tools/unit.sh output?)')
    return out


def features(p, w):
    """The model's inputs for purpose p: class words, plus the helper-body column (helper-call words)."""
    if p == 'helper body':
        return [0.0] * len(CLASSES) + [sum(w.get('helper call', {}).values())]
    return [w.get(p, {}).get(c, 0.0) for c in CLASSES] + [0.0]


def nnls(rows, ys, iters=20000):
    """min |X k - y|^2, k >= 0 (coordinate descent; a handful of columns)."""
    n = len(rows[0])
    k = [0.0] * n
    for _ in range(iters):
        moved = 0.0
        for j in range(n):
            num = den = 0.0
            for x, y in zip(rows, ys):
                if x[j]:
                    r = y - sum(x[i] * k[i] for i in range(n) if i != j)
                    num += x[j] * r
                    den += x[j] * x[j]
            if den:
                v = max(0.0, num / den)
                moved = max(moved, abs(v - k[j]) * (den ** 0.5))
                k[j] = v
        if moved < 1e-9:
            break
    return k


def predict(k, w, purposes):
    return {p: sum(a * b for a, b in zip(k, features(p, w))) for p in purposes}


def measured(paths, owner):
    """Mean samples per purpose in the units over the logs (repeats); bad-sampler runs left out (samples.py)."""
    runs = [samples.Run(p) for p in paths]
    best = max((r.gen_permille or 0) for r in runs)
    good = [r for r in runs if not samples.bad_sampler(r, best)] or runs
    agg = collections.Counter()
    for r in good:
        _, by_purp, _, _ = samples.book(r, owner)
        for (u, p), n in by_purp.items():
            if p != 'untagged':
                agg[p] += n
    return {p: n / len(good) for p, n in agg.items()}, len(good), len(runs)


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--fit', action='append', default=[], help='NAME=words.txt:log[,log..]')
    ap.add_argument('--predict', action='append', default=[], help='NAME=words.txt')
    ap.add_argument('--measure', action='append', default=[], help='NAME=log[,log..]')
    ap.add_argument('--delta', action='append', default=[], help='X,Y')
    ap.add_argument('--tolerance', type=float, default=0.25)
    ap.add_argument('--prior', action='store_true', help='espbench cycle costs per class, one fitted scale')
    a = ap.parse_args(argv)
    prior = a.prior

    fits = []
    for f in a.fit:
        name, rest = f.split('=', 1)
        wp, logs = rest.split(':', 1)
        fits.append((name, read_words(wp), logs.split(',')))
    preds = {n: read_words(p) for n, p in (x.split('=', 1) for x in a.predict)}
    meas_logs = {n: l.split(',') for n, l in (x.split('=', 1) for x in a.measure)}

    # the units: IR units dumped in any log given (their [irmap] entries)
    all_logs = [l for _, _, ls in fits for l in ls] + [l for ls in meas_logs.values() for l in ls]
    units, owner = samples.unit_map([samples.Run(p) for p in dict.fromkeys(all_logs)])
    print(f'COST units {len(units)}: {" ".join(units)}')

    # fit: one cost per class over the (run, purpose) rows
    rows, ys, purposes = [], [], set()
    fit_meas = {}
    for name, w, logs in fits:
        m, ng, nr = measured(logs, owner)
        fit_meas[name] = (m, w)
        print(f'COST fit {name}: {ng} of {nr} logs, {sum(m.values()):.0f} samples in units')
        for p in set(m) | set(w):
            purposes.add(p)
            rows.append(features(p, w))
            ys.append(m.get(p, 0.0))
    if prior:  # espbench cycles per class, one fitted scale (cycles -> samples); helper body stays free
        cyc = [PRIOR[c] for c in CLASSES]
        rows2 = [[sum(a * b for a, b in zip(x[:len(CLASSES)], cyc)), x[-1]] for x in rows]
        sc, hb = nnls(rows2, ys)
        k = [sc * c for c in cyc] + [hb]
    else:
        k = nnls(rows, ys)
    print('COST costs (samples per million executed words, by class)')
    for c, v in zip(CLASSES + ['helper body'], k):
        print(f'  {c:12} {v * 1e6:8.3f}')
    for name, (m, w) in fit_meas.items():
        pr = predict(k, w, purposes)
        print(f'COST fit residual {name}: predicted {sum(pr.values()):.0f}, measured {sum(m.values()):.0f}')
        for p in sorted(pr, key=lambda p: -m.get(p, 0))[:6]:
            print(f'    {p:14} predicted {pr[p]:7.0f}  measured {m.get(p, 0):7.0f}')

    pred = {n: predict(k, w, purposes | set(w)) for n, w in preds.items()}
    pred_tot = {n: sum(v.values()) for n, v in pred.items()}
    meas_tot = {}
    for n, logs in meas_logs.items():
        m, ng, nr = measured(logs, owner)
        meas_tot[n] = (sum(m.values()), m)
        print(f'COST measured {n}: {meas_tot[n][0]:.0f} samples ({ng} of {nr} logs)')
    for n in preds:
        print(f'COST predicted {n}: {pred_tot[n]:.0f} samples')

    ok = True
    for d in a.delta:
        x, y = d.split(',')
        pd = pred_tot[y] - pred_tot[x]
        md = meas_tot[y][0] - meas_tot[x][0]
        err = abs(pd - md) / abs(md) if md else float('inf')
        good = err <= a.tolerance
        ok &= good
        print(f'COST delta {x} -> {y}: predicted {pd:+.0f}, measured {md:+.0f}, error {err * 100:.0f} %: {"ok" if good else "OUT"}')
        rows = []
        for p in sorted(set(pred[x]) | set(pred[y]) | set(meas_tot[x][1]) | set(meas_tot[y][1])):
            pp = pred[y].get(p, 0) - pred[x].get(p, 0)
            mm = meas_tot[y][1].get(p, 0) - meas_tot[x][1].get(p, 0)
            rows.append((abs(mm) + abs(pp), p, pp, mm))
        for _, p, pp, mm in sorted(rows, reverse=True)[:8]:
            print(f'    {p:14} predicted {pp:+7.0f}  measured {mm:+7.0f}')
    print('COST:', 'PASS' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
