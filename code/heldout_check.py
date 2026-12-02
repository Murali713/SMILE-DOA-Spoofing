"""Held-out check.  The SMILE code was frozen before trials 301-1000 of the main table and power
sweep (101-300 of the adaptive attacker) were generated.  This script repeats the cell-by-cell
comparison of compare_cells.py on those trials only, so the verdicts do not depend on the trials
seen while SMILE was designed."""
import numpy as np
from rio import load, rmse
import make_overview as ov

METH = [m for m in ov.METH if m != 'SMILE']
FIRST = {'main': 300, 'rho': 300, 'adapt': 100}          # trials available while SMILE was designed
rng = np.random.default_rng(2027); count = {}
cells = [('main', k) for k in ['clean', 'coh -30', 'coh -25', 'coh -20', 'coh -15', 'coh -6', 'coh -2',
                               'side -6', 'incoh -6', 'partial -6', 'two-ant -6']]
cells += [(ex, k) for _, ex, k in ov.cells if ex in ('rho', 'adapt')]
for ex, k in cells:
    E = {m: v[FIRST[ex]:] for m, v in load(ex, k)[0].items()}
    n = len(E['SMILE']); bm = min(METH, key=lambda m: rmse(E[m])); idx = rng.integers(0, n, (4000, n))
    rat = np.sqrt(np.mean(E[bm][idx] ** 2, 1) / np.mean(E['SMILE'][idx] ** 2, 1)); lo, hi = np.percentile(rat, [2.5, 97.5])
    v = 'win' if lo > 1 else ('loss' if hi < 1 else 'tie'); count[v] = count.get(v, 0) + 1
    print(f'{ex:6s} {k:11s} n={n:4d}  best baseline {bm:13s} ratio {rmse(E[bm]) / rmse(E["SMILE"]):.3f} [{lo:.3f}, {hi:.3f}]  {v}')
print('held-out verdicts:', count)
