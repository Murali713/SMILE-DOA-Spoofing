import numpy as np, os, zlib, time, warnings
warnings.filterwarnings('ignore')
from multiprocessing import Pool
from core import simulate, scm, w2deg
from baselines2 import fbss_pavel, ftmr_as, structcov_as
import exp, exp2
RES = exp.RES
METH = {'Pavel-FBSS': lambda R, N: fbss_pavel(R), 'FTMR-AS': lambda R, N: ftmr_as(R), 'StructCov-AS': lambda R, N: structcov_as(R, N=N)}
def job(a):
    ex, key, M, att, N, snr, ntr, th0, w0 = a
    fn = f'{RES}/new__{ex}__{key}.npz'
    if os.path.exists(fn): return ex, key
    rng = np.random.default_rng(zlib.crc32(f'{ex}/{key}'.encode()))
    E = {k: np.zeros(ntr) for k in METH}; T = {k: 0.0 for k in METH}
    for i in range(ntr):
        X, _ = simulate(M, N, w0, snr, att, rng); R = scm(X)
        for k, f in METH.items():
            t0 = time.time(); E[k][i] = w2deg(f(R, N)) - th0; T[k] += time.time() - t0
    np.savez(fn, **{'e_' + k: v for k, v in E.items()}, **{'t_' + k: T[k] / ntr for k in T}); return ex, key
def jobs():
    J = [(e, k, exp.M, att, N, snr, ntr, exp.TH0, exp.W0) for (e, k, att, N, snr, ntr) in exp.jobs()]
    J += [(e, k, M, att, N, snr, ntr, exp2.TH0, exp2.W0) for (e, k, M, att, N, snr, ntr) in exp2.jobs()]
    order = {'main': 0, 'rho': 1, 'adapt': 2, 'delta': 3, 'two': 4, 'snr': 5, 'snrclean': 6, 'N': 7, 'M': 8, 'beyond': 9}
    return sorted(J, key=lambda j: order.get(j[0], 10))
if __name__ == '__main__':
    with Pool(os.cpu_count() or 2) as p:
        for r in p.imap_unordered(job, jobs()):
            print(time.strftime('%H:%M:%S'), *r, flush=True)
