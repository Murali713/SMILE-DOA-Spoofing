"""Run time per estimate, measured on an otherwise idle machine, one process, one core
(BLAS limited to one thread).  Same trials for every method (coherent spoofer, -6 dB, M = 16, N = 200).
Writes ../tex/numbers_time.tex.  Run with nothing else running."""
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v] = '1'
import numpy as np, time, zlib, warnings
warnings.filterwarnings('ignore')
from core import simulate, scm
from il import smile_estimate
from exp_new import METH as RECENT
from anm import anm_as
import exp
from paths import TEX

rng = np.random.default_rng(zlib.crc32(b'bench/time'))
XS = [simulate(exp.M, 200, exp.W0, 10.0, exp.SCEN['coh -6'], rng)[0] for _ in range(40)]
F = dict(exp.METHODS)
F.update({k: (lambda f: (lambda X, R, N: f(R, N)))(f) for k, f in RECENT.items()})
F['ANM-AS'] = lambda X, R, N: anm_as(X, 1.0)
F['SMILE'] = lambda X, R, N: smile_estimate(R, N)
T = {}
for m, f in F.items():
    f(XS[0], scm(XS[0]), 200)                               # warm-up (solver set-up, caches)
    t0 = time.perf_counter()
    for X in XS[1:]: f(X, scm(X), 200)
    T[m] = 1e3 * (time.perf_counter() - t0) / (len(XS) - 1)
    print(f'{m:13s} {T[m]:8.1f} ms', flush=True)
sub = ['MUSIC', 'root-MUSIC', 'ESPRIT', 'MDL-MUSIC', 'FBSS-AS', 'Pavel-FBSS', 'FTMR-AS']
mac = {'timeSmile': f"{T['SMILE']:.0f}", 'timeAnm': f"{T['ANM-AS']:.0f}", 'timeStruct': f"{T['StructCov-AS']:.0f}",
       'timeSub': f"{np.ceil(max(T[m] for m in sub)):.0f}"}
open(f'{TEX}/numbers_time.tex', 'w').write(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in mac.items()))
print(mac)
