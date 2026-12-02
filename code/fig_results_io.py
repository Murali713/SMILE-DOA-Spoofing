"""Loader for exp2-type result files (adaptive grid, array size)."""
import numpy as np, os
from paths import RES
from rio import BASE
def load2(ex, key):
    """exp2-type files (adaptive grid, M sweep): baselines + recent baselines + final SMILE."""
    d = dict(np.load(f'{RES}/{ex}__{key}.npz'))
    E = {k[2:]: d[k] for k in d if k.startswith('e_') and k[2:] in BASE}
    n = f'{RES}/new__{ex}__{key}.npz'
    if os.path.exists(n): E.update({k[2:]: v for k, v in np.load(n).items() if k.startswith('e_')})
    s = np.load(f'{RES}/smile__{ex}__{key}.npz'); E['SMILE'] = s['e']
    return E, float(d['crb']), s
