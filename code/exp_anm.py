import numpy as np, os, zlib, time, warnings
warnings.filterwarnings('ignore')
from multiprocessing import Pool
from exp import jobs, M, W0, TH0, RES
from core import simulate, w2deg
from anm import anm_as
def job(a):
    exp, key, att, N, snr, ntr = a
    fn = f'{RES}/anm__{exp}__{key}.npz'
    if os.path.exists(fn): return exp, key
    rng = np.random.default_rng(zlib.crc32(f'{exp}/{key}'.encode()))
    e = np.zeros(ntr); t = 0.0
    for i in range(ntr):
        X, _ = simulate(M, N, W0, snr, att, rng)
        t0 = time.time(); e[i] = w2deg(anm_as(X, 1.0)) - TH0; t += time.time() - t0
    np.savez(fn, e=e, t=t / ntr); return exp, key
if __name__ == '__main__':
    with Pool(os.cpu_count() or 2) as p:
        for r in p.imap_unordered(job, jobs()):
            print(time.strftime('%H:%M:%S'), *r, flush=True)
