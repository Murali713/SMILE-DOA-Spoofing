"""Resumable, chunked extension of existing Monte Carlo cells.

For a cell with n_old stored trials and a new target n_new, trials [n_old, n_new) are computed by
continuing the same seeded stream (seed = crc32('<exp>/<key>')), i.e. trial i uses exactly the data
that the released drivers (exp.py, exp2.py, exp_new.py, exp_anm.py, exp_smile.py) generate for
trial i.  Every method is the same function the drivers call.  Results go to chunk files that are
merged afterwards by merge_trials.py."""
import numpy as np, os, sys, zlib, time, pickle, warnings
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'code'))
from multiprocessing import Pool
import exp, exp2, exp_new
from core import simulate, scm, w2deg
from anm import anm_as
from il import smile_parts
CH = os.path.join(HERE, '..', 'results', 'chunks')
os.makedirs(CH, exist_ok=True)
TARGET = {'main': 1000, 'rho': 1000, 'adapt': 300}
OLD = {'main': 300, 'rho': 300, 'adapt': 100}          # trials already stored before the extension
CHUNK = 25


def cells():
    out = []
    for (e, k, att, N, snr, ntr) in exp.jobs():
        if e in TARGET: out.append((e, k, exp.M, att, N, snr, OLD[e], TARGET[e], exp.TH0, exp.W0))
    for (e, k, M, att, N, snr, ntr) in exp2.jobs():
        if e in TARGET: out.append((e, k, M, att, N, snr, OLD[e], TARGET[e], exp2.TH0, exp2.W0))
    return out


def tasks():
    T = []
    for c in cells():
        e, k, M, att, N, snr, n_old, n_new, th0, w0 = c
        for a in range(n_old, n_new, CHUNK):
            T.append((c, a, min(a + CHUNK, n_new)))
    return T


def run(task):
    (e, k, M, att, N, snr, n_old, n_new, th0, w0), a, b = task
    fn = f'{CH}/{e}__{k}__{a:05d}_{b:05d}.pkl'
    if os.path.exists(fn): return fn, 0.0
    t_start = time.time()
    rng = np.random.default_rng(zlib.crc32(f'{e}/{k}'.encode()))
    meth = dict(exp.METHODS)
    meth.update({nm: (lambda f: (lambda X, R, N_: f(R, N_)))(f) for nm, f in exp_new.METH.items()})
    meth['ANM-AS'] = lambda X, R, N_: anm_as(X, 1.0)
    E = {m: np.zeros(b - a) for m in meth}; T = {m: 0.0 for m in meth}; parts = []; ts = np.zeros(b - a)
    for i in range(b):
        X, _ = simulate(M, N, w0, snr, att, rng)
        if i < a: continue
        R = scm(X); j = i - a
        for m, f in meth.items():
            t0 = time.time(); E[m][j] = w2deg(f(X, R, N)) - th0; T[m] += time.time() - t0
        t0 = time.time(); parts.append(smile_parts(R, N)); ts[j] = time.time() - t0
    with open(fn + '.tmp', 'wb') as f:
        pickle.dump(dict(E=E, T=T, parts=parts, t_smile=ts, a=a, b=b), f)
    os.replace(fn + '.tmp', fn)
    return fn, time.time() - t_start


if __name__ == '__main__':
    T = tasks()
    todo = [t for t in T if not os.path.exists(f'{CH}/{t[0][0]}__{t[0][1]}__{t[1]:05d}_{t[2]:05d}.pkl')]
    print(time.strftime('%H:%M:%S'), f'{len(T)} chunks, {len(todo)} to do', flush=True)
    with Pool(int(os.environ.get('NPROC', os.cpu_count() or 2))) as p:
        for n, (fn, dt) in enumerate(p.imap_unordered(run, todo), 1):
            print(time.strftime('%H:%M:%S'), f'{n}/{len(todo)}', os.path.basename(fn), f'{dt:.0f}s', flush=True)
    print('DONE', flush=True)
