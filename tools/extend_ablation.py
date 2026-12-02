"""Extend the ablation (code/ablate2.py) from OLD to TARGET common trials per scenario.
Trial i of a scenario is the i-th draw of the scenario's seeded generator, so the extended
file is identical to a fresh run of ablate2.py with NTR = TARGET.  Resumable (chunk files)."""
import numpy as np, os, sys, zlib, time, pickle, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code'))
from multiprocessing import Pool
from core import simulate, scm, w2deg
from il import smile_parts, smile_combine
import exp, ablate2
OLD, TARGET, CHUNK = 150, 500, 25
CH = os.path.join(exp.RES, 'chunks_abl')
os.makedirs(CH, exist_ok=True)


def job(arg):
    nm, a, b = arg
    fn = f'{CH}/{nm}__{a:05d}_{b:05d}.pkl'
    if os.path.exists(fn): return fn, 0.0
    t0 = time.time()
    rng = np.random.default_rng(zlib.crc32(f'abl2/{nm}'.encode()))
    for _ in range(a): simulate(16, 200, exp.W0, 10.0, ablate2.SCN[nm], rng)
    E = {k: np.zeros(b - a) for k in ablate2.VAR}
    for i in range(b - a):
        X, _ = simulate(16, 200, exp.W0, 10.0, ablate2.SCN[nm], rng); R = scm(X)
        P = {k: smile_parts(R, 200, **kw) for k, kw in ablate2.PARTS.items()}
        for k, (pk, kw) in ablate2.VAR.items(): E[k][i] = w2deg(smile_combine(P[pk], **kw)[0]) - exp.TH0
    pickle.dump(dict(E=E, a=a, b=b), open(fn + '.tmp', 'wb')); os.replace(fn + '.tmp', fn)
    return fn, time.time() - t0


def merge():
    for nm in ablate2.SCN:
        fn = f'{exp.RES}/abl2__{nm}.npz'
        d = dict(np.load(fn)); n0 = len(d['full'])
        if n0 >= TARGET: continue
        assert n0 == OLD, (nm, n0)
        parts = [pickle.load(open(f'{CH}/{nm}__{a:05d}_{a + CHUNK:05d}.pkl', 'rb')) for a in range(OLD, TARGET, CHUNK)]
        out = {k: np.concatenate([d[k]] + [p['E'][k] for p in parts]) for k in ablate2.VAR}
        bk = f'{exp.RES}/../results_backup_short/abl2__{nm}.npz'
        os.makedirs(os.path.dirname(bk), exist_ok=True)
        if not os.path.exists(bk): np.savez(bk, **d)
        np.savez(fn, **out); print('merged', nm, len(out['full']))


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'merge':
        merge(); sys.exit()
    jobs = [(nm, a, a + CHUNK) for nm in ablate2.SCN for a in range(OLD, TARGET, CHUNK)]
    if len(sys.argv) > 1 and sys.argv[1] == 'check':     # recompute the last stored trials and compare
        nm = 'coh -30'; rng = np.random.default_rng(zlib.crc32(f'abl2/{nm}'.encode()))
        for _ in range(OLD - 2): simulate(16, 200, exp.W0, 10.0, ablate2.SCN[nm], rng)
        d = np.load(f'{exp.RES}/abl2__{nm}.npz')
        for i in range(OLD - 2, OLD):
            X, _ = simulate(16, 200, exp.W0, 10.0, ablate2.SCN[nm], rng); R = scm(X)
            e = w2deg(smile_combine(smile_parts(R, 200))[0]) - exp.TH0
            print(i, e, d['full'][i], abs(e - d['full'][i]))
        sys.exit()
    n = int(os.environ.get('NPROC', os.cpu_count() or 2))
    with Pool(n) as p:
        for k, (fn, dt) in enumerate(p.imap_unordered(job, jobs)):
            print(time.strftime('%H:%M:%S'), f'{k + 1}/{len(jobs)}', os.path.basename(fn), f'{dt:.0f}s', flush=True)
    print('DONE', flush=True)
