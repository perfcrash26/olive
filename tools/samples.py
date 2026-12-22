#!/usr/bin/env python3
"""Console sampler analysis: where unit time goes, run A against run B (tools/samples.sh runs it in olive-wiiu).

A battery log with the sampler (marker sampler) and code dumps (t1dump ranges and / or funitdump units) has, per
dumped block, its words ([t1blk] / [irblk], [..map] word -> guest instruction, [..purp] word -> purpose, [..cold],
[..hex]) and the samples per word ([sampw] / [sampi] in code, [samph] / [samphi] in helpers called from it). Runs of
the same guest work (same hashes) compare sample for sample (1 kHz: 1 sample = 1 ms).

    samples.py --a A1.log [--a A2.log ..] --b B1.log [--b B2.log ..] [--out prefix] [--no-disasm]

Several logs per side are repeats: rows show the mean and the spread (max - min) per side, the noise to read a
difference against. Units: the IR units dumped in the B runs (the entries of their [irmap] lines). Sanity: a run
whose generated-code share (SAMPLE line) is under half of the best run's is flagged and left out of its side (the
sampler caught another thread); untagged samples and runs without per-word samples are flagged.
Reports: per unit, by purpose (the emitted word's tag), by word class (needs --disasm: PowerPC and guest
disassembly by objdump), top guest instructions; --out writes prefix.txt (every guest instruction) and
prefix.purp.txt (purpose per unit).
"""
import argparse
import collections
import os
import re
import struct
import subprocess
import sys
import tempfile

PURPOSES = ["body", "budget", "reentry", "commit gpr", "commit flags", "commit fpu", "reload gpr", "reload flags",
            "reload fpu", "exit", "ret lookup", "helper call", "interp", "guard", "x87 status"]


class Run:
    """One battery log: dumped blocks per tier ('t1' / 'ir') and the sampler's counts."""

    def __init__(self, path):
        self.path = path
        self.blk, self.maps, self.hexw, self.cold, self.purp = {}, {}, {}, {}, {}  # (tier, block eip) -> ...
        self.samp = collections.Counter()   # (tier, block eip, word) -> samples in code
        self.helper = collections.Counter()  # the same, for samples in helpers called from that word
        self.totals = None
        self.gen_permille = None
        self.gbytes = {}
        self._parse()

    def _parse(self):
        for l in open(self.path, errors='replace'):
            m = re.search(r'\[(t1|ir)blk\] ([0-9a-f]{8}) ninsn (\d+) words (\d+) body_end (\d+)', l)
            if m:
                k = (m.group(1), m.group(2))
                self.blk[k] = int(m.group(4))
                self.maps[k], self.hexw[k], self.cold[k], self.purp[k] = [], {}, [], []
                continue
            m = re.search(r'\[(t1|ir)map\] ([0-9a-f]{8})((?: \d+:[0-9a-f]{8})+)', l)
            if m:
                self.maps.setdefault((m.group(1), m.group(2)), []).extend(
                    (int(a), int(b, 16)) for a, b in re.findall(r'(\d+):([0-9a-f]{8})', m.group(3)))
                continue
            m = re.search(r'\[(t1|ir)purp\] ([0-9a-f]{8})((?: \d+:\d+)+)', l)
            if m:
                self.purp.setdefault((m.group(1), m.group(2)), []).extend(
                    (int(a), int(b)) for a, b in re.findall(r'(\d+):(\d+)', m.group(3)))
                continue
            m = re.search(r'\[(t1|ir)cold\] ([0-9a-f]{8}) (\d+)-(\d+)', l)
            if m:
                self.cold.setdefault((m.group(1), m.group(2)), []).append((int(m.group(3)), int(m.group(4))))
                continue
            m = re.search(r'\[(t1|ir)hex\] ([0-9a-f]{8}) (\d+)((?: [0-9a-f]{8})+)', l)
            if m:
                h = self.hexw.setdefault((m.group(1), m.group(2)), {})
                for i, w in enumerate(m.group(4).split()):
                    h[int(m.group(3)) + i] = int(w, 16)
                continue
            if '[sampw] totals' in l:
                self.totals = l.split('[sampw] totals', 1)[1].strip()
                continue
            m = re.search(r'\[(sampw|sampi|samph|samphi)\] ([0-9a-f]{8})((?: \d+:\d+)+)', l)
            if m:
                c = self.samp if m.group(1) in ('sampw', 'sampi') else self.helper
                tier = 'ir' if m.group(1).endswith('i') else 't1'
                for a, b in re.findall(r'(\d+):(\d+)', m.group(3)):
                    c[(tier, m.group(2), int(a))] += int(b)
                continue
            m = re.search(r'SAMPLE \d+ samples .*generated code (\d+) permille', l)
            if m and self.gen_permille is None:
                self.gen_permille = int(m.group(1))
                continue
            m = re.search(r'\[gbytes\] ([0-9a-f]{8}) ([0-9a-f]+)', l)
            if m:
                self.gbytes[int(m.group(1), 16)] = bytes.fromhex(m.group(2))

    def locate(self, tier, be, w):
        """(guest eip, part) of a sampled word: part = stub (out of line) / prologue / body / undumped."""
        k = (tier, be)
        if k not in self.blk:
            return None, 'undumped'
        mp = sorted(self.maps.get(k, []))
        if any(a <= w < b for a, b in self.cold.get(k, [])):
            part = 'stub'
        elif not mp or w < mp[0][0]:
            part = 'prologue'
        else:
            part = 'body'
        eip = None
        for a, x in mp:
            if a > w:
                break
            eip = x
        return (eip if eip is not None else int(be, 16)), part

    def purpose(self, tier, be, w):
        p = None
        for a, q in self.purp.get((tier, be), []):
            if a > w:
                break
            p = q
        return PURPOSES[p] if p is not None and p < len(PURPOSES) else None

    def word(self, tier, be, w):
        return self.hexw.get((tier, be), {}).get(w)


def unit_map(runs):
    """Unit entry -> guest eips, from the IR maps of the runs given."""
    units = collections.OrderedDict()
    for r in runs:
        for (tier, e), mp in sorted(r.maps.items()):
            if tier == 'ir':
                units.setdefault(e, set()).update(x for _, x in mp)
    owner = {}
    for u, s in units.items():
        for x in s:
            owner.setdefault(x, u)
    return units, owner


def book(run, owner):
    """Samples of one run inside the units: by unit, by (unit, purpose), by guest eip; untagged samples."""
    by_unit, by_purp, by_eip = collections.Counter(), collections.Counter(), collections.Counter()
    untagged = 0
    for (t, be, w), n in run.samp.items():
        eip, part = run.locate(t, be, w)
        u = owner.get(eip)
        if not u:
            continue
        p = run.purpose(t, be, w)
        if p is None:
            untagged += n
            p = 'untagged'
        by_unit[u] += n
        by_purp[(u, p)] += n
        by_eip[eip] += n
    for (t, be, w), n in run.helper.items():
        eip, part = run.locate(t, be, w)
        u = owner.get(eip)
        if u:
            by_unit[u] += n
            by_purp[(u, 'helper body')] += n
            by_eip[eip] += n
    return by_unit, by_purp, by_eip, untagged


def bad_sampler(r, best):
    """The run's generated-code share is under half the best run's: the sampler caught another thread."""
    return r.gen_permille is not None and best and r.gen_permille * 2 < best


def sanity(runs):
    """Warnings: a run's generated-code share under half the best run's; untagged samples; no samples."""
    out = []
    best = max((r.gen_permille or 0) for r in runs)
    for r in runs:
        g = r.gen_permille
        if g is None:
            out.append(f'SANITY WARN {os.path.basename(r.path)}: no SAMPLE line (sampler off?)')
        elif bad_sampler(r, best):
            out.append(f'SANITY WARN {os.path.basename(r.path)}: generated code {g} permille, best run {best}: '
                       'the sampler likely caught another thread')
        if not r.samp:
            out.append(f'SANITY WARN {os.path.basename(r.path)}: no per-word samples (dumps or sampler lines missing)')
    return out


def keep_good(side, best, out):
    """The side's runs without bad-sampler runs (all of them if none is good)."""
    good = [r for r in side if not bad_sampler(r, best)]
    for r in side:
        if r not in good and good:
            out.append(f'SANITY LEFT OUT {os.path.basename(r.path)}')
    return good or side


def side_stats(values):
    """(mean, spread) of a list of numbers."""
    if not values:
        return 0.0, 0
    return sum(values) / len(values), max(values) - min(values)


def table(title, keys, a_counts, b_counts, out):
    """Rows: key, mean A (spread), mean B (spread), extra B - A; sorted by extra."""
    out.append(f'\n{title}')
    out.append(f'  {"":16} {"A":>8} {"+-A":>5} {"B":>8} {"+-B":>5} {"extra":>8}')
    rows = []
    for k in keys:
        ma, sa = side_stats([c[k] for c in a_counts])
        mb, sb = side_stats([c[k] for c in b_counts])
        rows.append((mb - ma, k, ma, sa, mb, sb))
    for extra, k, ma, sa, mb, sb in sorted(rows, key=lambda r: -r[0]):
        out.append(f'  {str(k):16} {ma:8.0f} {sa:5} {mb:8.0f} {sb:5} {extra:+8.0f}')
    ta = side_stats([sum(c[k] for k in keys) for c in a_counts])
    tb = side_stats([sum(c[k] for k in keys) for c in b_counts])
    out.append(f'  {"all":16} {ta[0]:8.0f} {ta[1]:5} {tb[0]:8.0f} {tb[1]:5} {tb[0] - ta[0]:+8.0f}')


def disasm_guest(runs):
    """Guest eip -> instruction text, from the [gbytes] lines (objdump i386)."""
    gb = {}
    for r in runs:
        gb.update(r.gbytes)
    if not gb:
        return {}
    lo = min(gb)
    blob = bytearray(max(a + len(b) for a, b in gb.items()) - lo)
    for a, b in gb.items():
        blob[a - lo:a - lo + len(b)] = b
    with tempfile.NamedTemporaryFile(suffix='.g') as f:
        f.write(bytes(blob))
        f.flush()
        o = subprocess.run(['x86_64-linux-gnu-objdump', '-D', '-b', 'binary', '-m', 'i386', '--adjust-vma=0x%x' % lo, f.name],
                           capture_output=True, text=True).stdout
    return {int(m.group(1), 16): m.group(2).strip()
            for m in (re.match(r'\s*([0-9a-f]+):\t[0-9a-f ]+\t(.*)', ln) for ln in o.splitlines()) if m}


def report(a_runs, b_runs, out_prefix=None, disasm=True):
    """The report as a list of lines (tests read it; main prints it)."""
    out = []
    runs = a_runs + b_runs
    out += sanity(runs)
    best = max((r.gen_permille or 0) for r in runs)
    a_runs, b_runs = keep_good(a_runs, best, out), keep_good(b_runs, best, out)
    runs = a_runs + b_runs
    units, owner = unit_map(b_runs)
    out.append(f'UNITS {len(units)}: {" ".join(units)}')
    for r in runs:
        out.append(f'RUN {os.path.basename(r.path)}: generated code {r.gen_permille} permille; totals {r.totals}')
    bk_a = [book(r, owner) for r in a_runs]
    bk_b = [book(r, owner) for r in b_runs]
    for name, bks in (('A', bk_a), ('B', bk_b)):
        for r, b in zip(a_runs if name == 'A' else b_runs, bks):
            if b[3]:
                out.append(f'SANITY WARN {os.path.basename(r.path)}: {b[3]} untagged samples in units')
    table('per unit (samples = ms)', list(units), [b[0] for b in bk_a], [b[0] for b in bk_b], out)
    purps = sorted({p for b in bk_a + bk_b for (_, p) in b[1]})
    agg = lambda b: collections.Counter({p: sum(n for (u, q), n in b[1].items() if q == p) for p in purps})
    table('by purpose, all units (samples = ms)', purps, [agg(b) for b in bk_a], [agg(b) for b in bk_b], out)
    gx = disasm_guest(runs) if disasm else {}
    ea = [b[2] for b in bk_a]
    eb = [b[2] for b in bk_b]
    eips = sorted({e for c in ea + eb for e in c})
    rows = []
    for e in eips:
        ma = side_stats([c[e] for c in ea])[0]
        mb = side_stats([c[e] for c in eb])[0]
        rows.append((mb - ma, e, ma, mb))
    rows.sort(key=lambda r: -r[0])
    out.append('\ntop 20 guest instructions by extra samples (B - A, means)')
    for extra, e, ma, mb in rows[:20]:
        out.append(f'  {extra:+6.0f}  {e:08x} ({owner.get(e)})  A {ma:5.0f}  B {mb:5.0f}  {gx.get(e, "?")[:50]}')
    if out_prefix:
        with open(out_prefix + '.txt', 'w') as f:
            f.write('extra  eip       unit      A      B  guest\n')
            for extra, e, ma, mb in rows:
                f.write(f'{extra:+6.0f}  {e:08x}  {owner.get(e)}  {ma:6.0f} {mb:6.0f}  {gx.get(e, "?")}\n')
        with open(out_prefix + '.purp.txt', 'w') as f:
            for u in units:
                f.write(f'== {u}\n')
                for p in purps:
                    ma = side_stats([b[1][(u, p)] for b in bk_a])[0]
                    mb = side_stats([b[1][(u, p)] for b in bk_b])[0]
                    if ma or mb:
                        f.write(f'  {p:14} {ma:7.0f} {mb:7.0f} {mb - ma:+7.0f}\n')
    return out


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--a', action='append', required=True, help='a log of side A (repeat for repeats)')
    ap.add_argument('--b', action='append', required=True, help='a log of side B (repeat for repeats)')
    ap.add_argument('--out', help='prefix for the .txt / .purp.txt files')
    ap.add_argument('--no-disasm', action='store_true', help='no objdump (guest instruction text)')
    args = ap.parse_args(argv)
    lines = report([Run(p) for p in args.a], [Run(p) for p in args.b], args.out, not args.no_disasm)
    print('\n'.join(lines))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
