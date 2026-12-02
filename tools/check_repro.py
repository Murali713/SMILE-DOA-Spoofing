"""Recompute the last trials of a few merged cells from scratch with the released drivers' functions
and compare with the stored per-trial errors (exact for all methods except the iterative-solver
baselines StructCov-AS and ANM-AS, which agree to solver tolerance)."""
import numpy as np, os, sys, zlib, warnings
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'code'))
import exp, exp2, exp_new
from core import simulate, scm, w2deg
from anm import anm_as
from il import smile_parts, smile_combine
from rio import load
from fig_results_io import load2
LAST = 3
for e, k in [('main', 'coh -6'), ('rho', '-35'), ('main', 'clean'), ('adapt', '2.5_0.000')]:
    if e == 'adapt':
        job = [j for j in exp2.jobs() if j[0] == e and j[1] == k][0]; _, _, M, att, N, snr, ntr = job; w0, th0 = exp2.W0, exp2.TH0
        E, _, _ = load2(e, k); d = np.load(os.path.join(exp.RES, f'{e}__{k}.npz'))
        for m in exp.METHODS: E[m] = d['e_' + m]
    else:
        job = [j for j in exp.jobs() if j[0] == e and j[1] == k][0]; _, _, att, N, snr, ntr = job; M, w0, th0 = exp.M, exp.W0, exp.TH0
        E = load(e, k)[0]
    n = len(E['SMILE']); assert n == ntr, (e, k, n, ntr)
    rng = np.random.default_rng(zlib.crc32(f'{e}/{k}'.encode()))
    dev = {}
    for i in range(n):
        X, _ = simulate(M, N, w0, snr, att, rng)
        if i < n - LAST: continue
        R = scm(X)
        f = dict(exp.METHODS); f.update({m: (lambda g: (lambda X, R, N: g(R, N)))(g) for m, g in exp_new.METH.items()})
        f['ANM-AS'] = lambda X, R, N: anm_as(X, 1.0)
        for m, g in f.items(): dev[m] = max(dev.get(m, 0), abs(w2deg(g(X, R, N)) - th0 - E[m][i]))
        dev['SMILE'] = max(dev.get('SMILE', 0), abs(w2deg(smile_combine(smile_parts(R, N))[0]) - th0 - E['SMILE'][i]))
    print(f'{e} {k}: n = {n}; max |recomputed - stored| (deg) over trials {n - LAST}..{n - 1}:')
    print('   ' + ', '.join(f'{m} {v:.1e}' for m, v in dev.items()), flush=True)
