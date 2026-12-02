"""Design check: SMILE variants (from stored parts) vs. the recent baselines on identical trials."""
import numpy as np, glob, os, pickle, sys, warnings
warnings.filterwarnings('ignore')
from paths import RES
from il import smile_combine
BASE = ['MUSIC', 'ESPRIT', 'ANM-AS', 'Pavel-FBSS', 'FTMR-AS', 'StructCov-AS']
rmse = lambda e: float(np.sqrt(np.mean(np.square(e))))
def w2e(w, th0): return np.rad2deg(np.arcsin(np.clip(np.asarray(w) / np.pi, -1, 1))) - th0
def base_errs(ex, key):
    E = {}
    for pre in ['', 'new__', 'anm__']:
        fn = f'{RES}/{pre}{ex}__{key}.npz'
        if not os.path.exists(fn): continue
        d = np.load(fn)
        for k in d.files:
            if k.startswith('e_') and k[2:] in BASE: E[k[2:]] = d[k]
        if pre == 'anm__': E['ANM-AS'] = d['e']
    return E
def boot_win(a, b, B=2000, seed=0):
    rng = np.random.default_rng(seed); n = len(a); idx = rng.integers(0, n, (B, n))
    return float(np.mean(np.sqrt(np.mean(a[idx] ** 2, 1)) < np.sqrt(np.mean(b[idx] ** 2, 1))))
def variants(parts, th0, V):
    return {name: w2e([smile_combine(p, **kw)[0] for p in parts], th0) for name, kw in V.items()}
if __name__ == '__main__':
    V = {'A': dict(fusion='risk'), 'G': dict(fusion='risk', guard=True)}
    pat = sys.argv[1] if len(sys.argv) > 1 else '*'
    tally = {k: [0, 0, 0] for k in V}
    for fn in sorted(glob.glob(f'{RES}/parts__{pat}.pkl')):
        ex, key = os.path.basename(fn)[7:-4].split('__')
        D = pickle.load(open(fn, 'rb')); E = base_errs(ex, key)
        S = variants(D['parts'], D['th0'], V)
        best = min(E, key=lambda k: rmse(E[k]))
        line = f'{ex:6s} {key:12s} best {best:12s} {rmse(E[best]):.4f} |'
        for k, e in S.items():
            pw = boot_win(e, E[best]); tag = 'W' if pw >= 0.95 else ('L' if pw <= 0.05 else ('w' if rmse(e) < rmse(E[best]) else 'l'))
            tally[k][0 if tag in 'Ww' else 1] += 1; tally[k][2] += tag == 'L'
            line += f' {k} {rmse(e):.4f} {tag}{pw:.2f} |'
        print(line, flush=True)
    print('tally [better, worse, significant-loss]:', tally)
