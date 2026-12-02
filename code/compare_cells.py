"""Cell-by-cell comparison of SMILE with all twelve baselines on every experiment cell of
Table II.  For each cell: RMSE and RMSE/CRB of every method, the best baseline, the ratio
best baseline / SMILE with a 95% paired bootstrap interval (common trials), and a verdict:
'win' (interval above 1), 'loss' (interval below 1) or 'tie'.
Writes ../results/cell_comparison.csv and ../tex/numbers_compare.tex; prints the losses."""
import numpy as np, csv
from rio import load, rmse
from paths import RES, TEX
import make_overview as ov            # reuses the cell list (scenario families) of Table II

METH = [m for m in ov.METH if m != 'SMILE']
B, rng = 4000, np.random.default_rng(2026)
rows, verdict = [], {}
for f, ex, k in ov.cells:
    E, crb, _, _ = load(ex, k)
    r = {m: rmse(E[m]) for m in METH + ['SMILE']}
    bm = min(METH, key=lambda m: r[m])
    n = len(E['SMILE']); idx = rng.integers(0, n, (B, n))
    rat = np.sqrt(np.mean(E[bm][idx] ** 2, 1) / np.mean(E['SMILE'][idx] ** 2, 1))
    lo, hi = np.percentile(rat, [2.5, 97.5])
    v = 'win' if lo > 1 else ('loss' if hi < 1 else 'tie')
    verdict[f, ex, k] = v
    rows.append([f, ex, k, n, f'{crb:.5f}', bm, f'{r[bm]:.5f}', f"{r['SMILE']:.5f}", f"{r[bm] / r['SMILE']:.4f}", f'{lo:.4f}', f'{hi:.4f}', v]
                + [f'{r[m]:.5f}' for m in METH])
with open(f'{RES}/cell_comparison.csv', 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['family', 'experiment', 'cell', 'trials', 'CRB_deg', 'best_baseline', 'best_RMSE_deg', 'SMILE_RMSE_deg',
                'gain_best_over_SMILE', 'gain_CI_lo', 'gain_CI_hi', 'verdict'] + [m + '_RMSE_deg' for m in METH])
    w.writerows(rows)
att = [c for c in ov.cells if c[0] != 'attack-free']
cnt = lambda cs, v: sum(verdict[c] == v for c in cs)
mac = {'cmpWin': cnt(ov.cells, 'win'), 'cmpTie': cnt(ov.cells, 'tie'), 'cmpLoss': cnt(ov.cells, 'loss'),
       'cmpWinAtt': cnt(att, 'win'), 'cmpTieAtt': cnt(att, 'tie'), 'cmpLossAtt': cnt(att, 'loss'),
       'cmpLossClean': cnt([c for c in ov.cells if c[0] == 'attack-free'], 'loss')}
loss = [r for r in rows if r[11] == 'loss']
mac['cmpLossMax'] = f"{max([100 * (1 / float(r[8]) - 1) for r in loss] + [0]):.1f}"
print('loss cells:', '; '.join(f'{r[1]} {r[2]}' for r in loss))
open(f'{TEX}/numbers_compare.tex', 'w').write(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in mac.items()))
print(mac)
for row in rows:
    if row[11] != 'win': print(' '.join(str(x) for x in row[:12]))
