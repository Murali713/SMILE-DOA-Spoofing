"""Per-trial predicted MSE of SMILE (posterior risk of eq. (15) at the chosen weight) for
every experiment; writes results/selfcheck.npz (cell tag -> predicted and actual RMSE)."""
import numpy as np, pickle, glob, os, warnings
warnings.filterwarnings('ignore')
from il import fusion_weight, smile_combine
from paths import RES
def w2e(w, th0): return np.rad2deg(np.arcsin(np.clip(np.asarray(w) / np.pi, -1, 1))) - th0
tags, pred, act = [], [], []
for fn in sorted(glob.glob(f'{RES}/parts__*.pkl')):
    tag = os.path.basename(fn)[7:-4]
    D = pickle.load(open(fn, 'rb')); th0 = D['th0']; pm, err = [], []
    for p in D['parts']:
        o, inf = smile_combine(p); M, N = p['M'], p['N']
        if inf['coherent']: wl, Pi, s2, j, dg = p['wm'], p['Pim'], p['s2m'], 0, False
        else:
            j = int(np.argmax(p['pu'])); wl, Pi, s2, dg = p['wu'], np.diag(p['pu']).astype(complex), p['su'], True
        _, q = fusion_weight(p['w1'], wl, Pi, s2, M, N, j, p['R0'], dg)
        if not q: continue
        L, Pa = inf['lam'], inf['P_attack']
        m2 = L ** 2 * (q['v1'] + q['b1'] ** 2) + (1 - L) ** 2 * q['va'] + 2 * L * (1 - L) * q['c']
        m1 = q['v1'] + (1 - L) ** 2 * max(q['va'] - q['c'], 0)
        pm.append(Pa * m2 + (1 - Pa) * m1); err.append(w2e(o, th0))
    sc = np.rad2deg(1 / (np.pi * np.cos(np.deg2rad(th0))))
    tags.append(tag); pred.append(np.sqrt(np.mean(pm)) * sc); act.append(np.sqrt(np.mean(np.square(err))))
    print(tag, f'{pred[-1]:.4f} {act[-1]:.4f}', flush=True)
np.savez(f'{RES}/selfcheck.npz', tags=np.array(tags), pred=np.array(pred), act=np.array(act))
