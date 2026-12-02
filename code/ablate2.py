"""Ablation of the final SMILE: each row removes or replaces one component.
Same trials for every variant (common random numbers)."""
import numpy as np, os, zlib, time, warnings
warnings.filterwarnings('ignore')
from multiprocessing import Pool
from core import simulate, scm, w2deg
from il import smile_parts, smile_combine
import exp, exp2
RES = exp.RES
PARTS = {'def': {}, 'nofb': {'fb': False}, 'map': {'mode': 'map'}, 'noc': {'constrain': False}, 'k2': {'kmax': 2}}
VAR = {'full': ('def', {}), 'no_FB': ('nofb', {}), 'no_coherence_test': ('def', {'coh_test': False}),
       'no_correlation': ('def', {'fusion': 'indep'}), 'no_fusion': ('def', {'fusion': 'none'}),
       'profile': ('map', {}), 'no_identif_prior': ('noc', {}), 'single_stage': ('k2', {}),
       'no_Bayes_factor': ('def', {'bma': False})}
SCN = {'clean': exp.SCEN['clean'], 'coh -30': exp.SCEN['coh -30'], 'coh -25': exp.SCEN['coh -25'], 'coh -6': exp.SCEN['coh -6'],
       'partial -6': exp.SCEN['partial -6'], 'two-ant -6': exp.SCEN['two-ant -6'], 'incoh -6': exp.SCEN['incoh -6'],
       'quad': exp2.att(16, -10, 0.5, np.pi / 2)}
NTR = 500
def job(nm):
    fn = f'{RES}/abl2__{nm}.npz'
    if os.path.exists(fn): return nm
    rng = np.random.default_rng(zlib.crc32(f'abl2/{nm}'.encode()))
    E = {k: np.zeros(NTR) for k in VAR}
    for i in range(NTR):
        X, _ = simulate(16, 200, exp.W0, 10.0, SCN[nm], rng); R = scm(X)
        P = {k: smile_parts(R, 200, **kw) for k, kw in PARTS.items()}
        for k, (pk, kw) in VAR.items(): E[k][i] = w2deg(smile_combine(P[pk], **kw)[0]) - exp.TH0
    np.savez(fn, **E); return nm
if __name__ == '__main__':
    with Pool(os.cpu_count() or 2) as p:
        for r in p.imap_unordered(job, list(SCN)):
            print(time.strftime('%H:%M:%S'), r, flush=True)
