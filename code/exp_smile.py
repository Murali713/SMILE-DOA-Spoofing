"""Final SMILE on the identical trials (same seeds) of every experiment.
For each trial the data-dependent parts of SMILE are stored (results/parts__*.pkl);
the final combination (coherence test, fusion, Bayes-factor averaging) is
deterministic given the parts and is applied in make_results.py / smile_final()."""
import numpy as np, os, zlib, time, pickle, warnings
warnings.filterwarnings('ignore')
from multiprocessing import Pool
from core import simulate, scm
from il import smile_parts, smile_combine
import exp, exp2
RES = exp.RES
def job(a):
    ex, key, M, att, N, snr, ntr, th0, w0 = a
    fn = f'{RES}/parts__{ex}__{key}.pkl'
    if os.path.exists(fn): return ex, key
    rng = np.random.default_rng(zlib.crc32(f'{ex}/{key}'.encode()))
    parts, t = [], np.zeros(ntr)
    for i in range(ntr):
        X, _ = simulate(M, N, w0, snr, att, rng); R = scm(X)
        t0 = time.time(); p = smile_parts(R, N); smile_combine(p); t[i] = time.time() - t0
        parts.append(p)
    with open(fn + '.tmp', 'wb') as f:
        pickle.dump(dict(parts=parts, t=t, th0=th0, w0=w0), f)
    os.replace(fn + '.tmp', fn); return ex, key
def jobs():
    J = [(e, k, exp.M, att, N, snr, ntr, exp.TH0, exp.W0) for (e, k, att, N, snr, ntr) in exp.jobs()]
    J += [(e, k, M, att, N, snr, ntr, exp2.TH0, exp2.W0) for (e, k, M, att, N, snr, ntr) in exp2.jobs()]
    order = {'main': 0, 'adapt': 1, 'rho': 2, 'delta': 3, 'snr': 4, 'snrclean': 5, 'N': 6, 'M': 7, 'beyond': 8}
    return sorted(J, key=lambda j: order.get(j[0], 10))
if __name__ == '__main__':
    with Pool(os.cpu_count() or 2) as p:
        for r in p.imap_unordered(job, jobs()):
            print(time.strftime('%H:%M:%S'), *r, flush=True)
