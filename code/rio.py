"""Shared loaders for the per-trial results (used by make_results.py and fig_results.py)."""
import numpy as np, os
from paths import RES
BASE = ['MUSIC', 'ESPRIT', 'ANM-AS', 'Pavel-FBSS', 'FTMR-AS', 'StructCov-AS']
OLD = ['root-MUSIC', 'MDL-MUSIC', 'FBSS-AS', 'Tyler-MUSIC', 'SBL-AS', 'IAA-AS']
PLOT = ['MUSIC', 'ESPRIT', 'ANM-AS', 'Pavel-FBSS', 'FTMR-AS', 'StructCov-AS', 'SMILE']
rmse = lambda e: float(np.sqrt(np.mean(np.square(e))))
KAPPA = 1.0
def smile_from_logs(d, kappa=KAPPA):
    N = float(d['N']) if 'N' in d else 200.0; th0 = 10.0
    w = lambda e: np.pi * np.sin(np.deg2rad(e + th0))
    P = 1 / (1 + np.exp(-np.clip(d['x_lbf0'] - kappa * np.log(N), -60, 60)))
    wo = P * w(d['x_smile_marg']) + (1 - P) * w(d['x_w1'])
    return np.rad2deg(np.arcsin(np.clip(wo / np.pi, -1, 1))) - th0
def load(exp, key):
    d = dict(np.load(f'{RES}/{exp}__{key}.npz'))
    E = {k[2:]: d[k] for k in d if k.startswith('e_')}
    if 'x_lbf0' in d: E['SMILE'] = smile_from_logs(d)
    a = f'{RES}/anm__{exp}__{key}.npz'
    if os.path.exists(a): E['ANM-AS'] = np.load(a)['e']
    T = {k[2:]: float(d[k]) for k in d if k.startswith('t_')}
    if os.path.exists(a): T['ANM-AS'] = float(np.load(a)['t'])
    sfn = f'{RES}/smile__{exp}__{key}.npz'
    if os.path.exists(sfn):
        sd = np.load(sfn); E['SMILE'] = sd['e']; T['SMILE'] = float(sd['t'])
    nfn = f'{RES}/new__{exp}__{key}.npz'
    if os.path.exists(nfn):
        nd = np.load(nfn)
        for k in nd.files:
            if k.startswith('e_'): E[k[2:]] = nd[k]
            if k.startswith('t_'): T[k[2:]] = float(nd[k])
    return E, float(d['crb']), d, T
def boot_win(a, b, B=2000, seed=0):
    rng = np.random.default_rng(seed); n = len(a); idx = rng.integers(0, n, (B, n))
    return float(np.mean(np.sqrt(np.mean(a[idx] ** 2, 1)) < np.sqrt(np.mean(b[idx] ** 2, 1))))
