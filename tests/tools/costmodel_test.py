#!/usr/bin/env python3
"""tools/costmodel.py's parts on hand-made data (tests/tools/run.sh costmodel; gate row "tools costmodel"):
WORDSCLS parsing, the non-negative fit recovering known costs, prediction, and the helper-body column."""
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tools'))
import costmodel  # noqa: E402

fails = []


def check(cond, what):
    if not cond:
        fails.append(what)
        print('COSTMODEL FAIL', what)


def main():
    d = tempfile.mkdtemp()
    p = os.path.join(d, 'w.txt')
    open(p, 'w').write('UNITS 1 compiled\nWORDSCLS body: int=100 load=50 store=0 branch=10 indirect=0 fp=0 spr=0\n'
                       'WORDSCLS helper: int=4 load=0 store=0 branch=2 indirect=0 fp=0 spr=0\n')
    w = costmodel.read_words(p)
    check(w.get('body', {}).get('load') == 50 and 'helper call' in w, f'read_words: {w}')
    f = costmodel.features('helper body', w)
    check(f[-1] == 6 and sum(f[:-1]) == 0, f'features: helper body column = helper-call words ({f})')
    # known costs: int 1, load 3, branch 2, fp 5, helper body 10 per helper word; rows with independent mixes
    true = [1, 3, 0, 2, 0, 5, 0, 10]
    rows = [[100, 50, 0, 10, 0, 0, 0, 0], [10, 0, 0, 40, 0, 20, 0, 0], [0, 30, 0, 0, 0, 5, 0, 0], [70, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 6], [5, 5, 0, 5, 0, 5, 0, 0]]
    ys = [sum(a * b for a, b in zip(r, true)) for r in rows]
    k = costmodel.nnls(rows, ys)
    check(all(abs(a - b) < 1e-3 for a, b in zip(k, true)), f'nnls recovers the costs: {[round(x, 3) for x in k]}')
    k2 = costmodel.nnls([[1, 1], [1, 2]], [-5, -1])
    check(min(k2) >= 0, f'nnls stays non-negative: {k2}')
    pr = costmodel.predict(true, w, {'body', 'helper body'})
    check(pr['body'] == 100 + 150 + 20 and pr['helper body'] == 60, f'predict: {pr}')
    print(f'COSTMODEL {len(fails)} failures')
    print('COSTMODEL:', 'FAIL' if fails else 'PASS')
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
