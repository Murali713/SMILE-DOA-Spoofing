import numpy as np, os, zlib, time, warnings
warnings.filterwarnings('ignore')
from multiprocessing import Pool
from core import *
from anm import anm_as
from exp import METHODS, RES
TH0 = 10.0; W0 = deg2w(TH0)
def att(M, db, r_bw, psi=0.0):
    return dict(w=np.array([W0 + r_bw * 2 * np.pi / M]), alpha=np.array([10 ** (db / 20) * np.exp(1j * psi)]), q=np.array([0.]))
def job(a):
    exp, key, M, at, N, snr, ntr = a
    fn = f'{RES}/{exp}__{key}.npz'
    if os.path.exists(fn): return exp, key
    rng = np.random.default_rng(zlib.crc32(f'{exp}/{key}'.encode()))
    meth = dict(METHODS); meth['ANM-AS'] = lambda X, R, N: anm_as(X, 1.0)
    E = {k: np.zeros(ntr) for k in meth}
    for t in range(ntr):
        X, _ = simulate(M, N, W0, snr, at, rng); R = scm(X)
        for k, f in meth.items(): E[k][t] = w2deg(f(X, R, N)) - TH0
    crb = float(np.sqrt(crb_deg(M, N, TH0, snr, at)))
    np.savez(fn, crb=crb, M=M, **{'e_' + k: v for k, v in E.items()}); return exp, key
def jobs():
    J = []
    for r in [0.25, 0.5, 0.66, 1.0, 1.5, 2.5]:
        for psi in [0.0, np.pi / 4, np.pi / 2]:
            J.append(('adapt', f'{r}_{psi:.3f}', 16, att(16, -10, r, psi), 200, 10.0, 300))
    for M in [8, 12, 24, 32]:
        J.append(('M', f'{M}', M, att(M, -10, 0.66), 200, 10.0, 150))
    for db in [0, 3]:
        J.append(('beyond', f'{db}', 16, att(16, db, 0.66), 200, 10.0, 150))
    return J
if __name__ == '__main__':
    with Pool(os.cpu_count() or 2) as p:
        for r in p.imap_unordered(job, jobs()):
            print(time.strftime('%H:%M:%S'), *r, flush=True)
