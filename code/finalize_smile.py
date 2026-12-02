"""Apply the final SMILE combination to the stored parts of every experiment and
write results/smile__{exp}__{key}.npz (errors, certificates, run time)."""
import numpy as np, glob, os, pickle, warnings
warnings.filterwarnings('ignore')
from paths import RES
from il import smile_combine
def w2e(w, th0): return np.rad2deg(np.arcsin(np.clip(np.asarray(w) / np.pi, -1, 1))) - th0
KAPPAS = [0.5, 0.75, 1.0, 1.5]
if __name__ == '__main__':
    for fn in sorted(glob.glob(f'{RES}/parts__*.pkl')):
        tag = os.path.basename(fn)[7:-4]
        D = pickle.load(open(fn, 'rb')); P = D['parts']
        out = [smile_combine(p) for p in P]
        e = w2e([o[0] for o in out], D['th0'])
        extra = {}
        if tag.startswith('main__'):
            for k in KAPPAS:
                extra[f'e_kappa{k}'] = w2e([smile_combine(p, kappa=k)[0] for p in P], D['th0'])
        np.savez(f'{RES}/smile__{tag}.npz', e=e, lbf0=np.array([p['lbf0'] for p in P]),
                 gamma=np.array([p['gamma'] for p in P]), coherent=np.array([o[1]['coherent'] for o in out], float),
                 P_attack=np.array([o[1]['P_attack'] for o in out]), lam=np.array([o[1]['lam'] for o in out]),
                 t=float(np.mean(D['t'])), **extra)
        print(tag, f'{np.sqrt(np.mean(e ** 2)):.4f}', flush=True)
