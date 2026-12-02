import numpy as np, os, sys, time, zlib, json
from multiprocessing import Pool
from core import *

M = 16; TH0 = 10.0; W0 = deg2w(TH0); DSTAR = 4.163 / M; BW = 2 * np.pi / M
from paths import RES

def coh(db, d=DSTAR):
    return dict(w=np.array([W0 + d]), alpha=np.array([10 ** (db / 20)]), q=np.array([0.]))

SCEN = {
 'clean': None,
 'coh -30': coh(-30), 'coh -25': coh(-25), 'coh -20': coh(-20), 'coh -15': coh(-15),
 'coh -6': coh(-6), 'coh -2': coh(-2),
 'side -6': coh(-6, 3 * np.pi / (M - 1)),
 'incoh -6': dict(w=np.array([W0 + DSTAR]), alpha=np.array([0.]), q=np.array([10 ** -0.6])),
 'partial -6': dict(w=np.array([W0 + DSTAR]), alpha=np.array([np.sqrt(0.7 * 10 ** -0.6)]), q=np.array([0.3 * 10 ** -0.6])),
 'two-ant -6': dict(w=np.array([W0 + DSTAR, W0 - 1.3 * DSTAR]),
                    alpha=np.array([np.sqrt(0.5 * 10 ** -0.6), 1j * np.sqrt(0.5 * 10 ** -0.6)]), q=np.array([0., 0.])),
}

METHODS = {
 'MUSIC': lambda X, R, N: music(R, 1)[0],
 'root-MUSIC': lambda X, R, N: root_music(R, 1)[0],
 'ESPRIT': lambda X, R, N: esprit(R, 1)[0],
 'MDL-MUSIC': lambda X, R, N: mdl_music(R, N),
 'FBSS-AS': lambda X, R, N: fbss_as(R),
 'Tyler-MUSIC': lambda X, R, N: music(tyler_cov(X), 1)[0],
 'SBL-AS': lambda X, R, N: sbl(R, N)[0],
 'IAA-AS': lambda X, R, N: iaa(X),
}

def job(args):
    exp, key, att, N, snr, ntr = args
    fn = f'{RES}/{exp}__{key}.npz'
    if os.path.exists(fn):
        return exp, key, None
    rng = np.random.default_rng(zlib.crc32(f'{exp}/{key}'.encode()))
    E = {k: np.zeros(ntr) for k in METHODS}
    T = {k: 0.0 for k in E}
    for t in range(ntr):
        X, _ = simulate(M, N, W0, snr, att, rng); R = scm(X)
        for k, f in METHODS.items():
            t0 = time.time(); E[k][t] = w2deg(f(X, R, N)) - TH0; T[k] += time.time() - t0
    crb = float(np.sqrt(crb_deg(M, N, TH0, snr, att)))
    np.savez(fn, crb=crb, N=N, snr=snr, **{'e_' + k: v for k, v in E.items()}, **{'t_' + k: v / ntr for k, v in T.items()})
    return exp, key, crb

def jobs():
    J = []
    for nm, att in SCEN.items():
        J.append(('main', nm, att, 200, 10.0, 1000))
    for db in [-40, -35, -30, -25, -20, -15, -10, -6, -3, -1]:
        J.append(('rho', f'{db}', coh(db), 200, 10.0, 1000))
    for r in [0.15, 0.25, 0.35, 0.5, 0.66, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]:
        J.append(('delta', f'{r}', coh(-6, r * BW), 200, 10.0, 200))
    for s in [-5, 0, 5, 10, 15, 20]:
        J.append(('snr', f'{s}', coh(-6), 200, float(s), 200))
        J.append(('snrclean', f'{s}', None, 200, float(s), 200))
    for n in [25, 50, 100, 200, 500, 1000]:
        J.append(('N', f'{n}', coh(-6), n, 10.0, 200))
    return J

if __name__ == '__main__':
    J = jobs()
    with Pool(os.cpu_count() or 2) as p:
        for exp, key, crb in p.imap_unordered(job, J):
            print(time.strftime('%H:%M:%S'), exp, key, 'skip' if crb is None else f'crb={crb:.4f}', flush=True)
