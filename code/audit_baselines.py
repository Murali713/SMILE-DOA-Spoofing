"""Audit of the baseline implementations.

  A  noise-free exactness: on exact covariances of 1-3 uncorrelated sources, every method
     returns the true directions and MDL the true order (formulas, signs, steering model)
  B  population consistency: every method on the exact covariance of a coherent
     replay (no estimation noise); methods built for coherent sources must return
     the source direction, one-source methods the bias of Theorems 1-2
  C  attack-free efficiency at N = 200 and N = 5000 (RMSE / CRB)
  D  solver accuracy: ANM-AS with SCS against the interior-point solver CLARABEL;
     StructCov-AS after 5 against 30 majorization-minimization steps
  E  tuning fairness: every baseline with its best setting chosen per cell with
     hindsight (oracle tuning), on the first trials of the main-table cells,
     against SMILE on the same trials (paired bootstrap)

Usage:  python3 audit_baselines.py A B C D E
Output: printed and written to ../results/baseline_verification.txt"""
import numpy as np, os, sys, zlib, time, json, warnings
warnings.filterwarnings('ignore')
from multiprocessing import Pool
from core import (simulate, scm, steer, music, root_music, esprit, mdl_order, mdl_music, fbss_cov, fbss_as,
                  tyler_cov, sbl, iaa, true_cov, crb_deg, w2deg, ls_powers, noise_level, SBL_GRID, IAA_GRID)
from baselines2 import fbss_pavel, ftmr_as, ftmr_cov, structcov_as, structcov_T, pavel_Ms
from anm import anm_as
from rio import rmse
from paths import RES
import exp

OUT = f'{RES}/baseline_verification.txt'
_FIRST = [True]
M, N0, TH0, W0 = exp.M, 200, exp.TH0, exp.W0


def log(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True)
    with open(OUT, 'w' if _FIRST[0] else 'a') as f: f.write(s + '\n')
    _FIRST[0] = False


def trials(key, n):
    """First n trials of a main-table cell, exactly as exp.py draws them."""
    rng = np.random.default_rng(zlib.crc32(f'main/{key}'.encode()))
    return [simulate(M, N0, W0, 10.0, exp.SCEN[key], rng)[0] for _ in range(n)]


# ----------------------------------------------------------------------------- A
def part_A(nrep=50):
    """Noise-free exactness: on the exact covariance of K uncorrelated sources (no estimation noise)
    every subspace or covariance-fitting method must return the true directions, and MDL the true order.
    This checks formulas, sign conventions and the steering model of every implementation."""
    rng = np.random.default_rng(11); bw = 2 * np.pi / M
    err = {k: [] for k in ['MUSIC', 'root-MUSIC', 'ESPRIT', 'FBSS (Ms=14)', 'Pavel FBSS (Ms=12)', 'FTMR', 'StructCov (Toeplitz SML)', 'ANM (noise-free data)']}
    order = []
    for rep in range(nrep):
        K = 1 + rep % 3
        while True:
            w = np.sort(rng.uniform(-2.2, 2.2, K))
            if K == 1 or np.min(np.diff(w)) > 1.2 * bw: break
        p = rng.uniform(0.3, 1.0, K)
        A = steer(M, w); R = (A * p) @ A.conj().T + 0.1 * np.eye(M)
        lam, U = np.linalg.eigh(R); X = np.sqrt(M) * (U * np.sqrt(lam)) @ U.conj().T
        d = lambda est: np.max(np.abs(np.sort(np.atleast_1d(est)) - w))
        err['MUSIC'].append(d(music(R, K))); err['root-MUSIC'].append(d(root_music(R, K))); err['ESPRIT'].append(d(esprit(R, K)))
        err['FBSS (Ms=14)'].append(d(music(fbss_cov(R, 14), K))); err['Pavel FBSS (Ms=12)'].append(d(music(fbss_cov(R, pavel_Ms(M)), K)))
        err['FTMR'].append(d(music(ftmr_cov(R), K)))
        T = structcov_T(R, 30); err['StructCov (Toeplitz SML)'].append(d(root_music(T, K)))
        import anm as A_
        R0 = (A * p) @ A.conj().T; l0, U0 = np.linalg.eigh(R0)          # noise-free data Y = R0^(1/2)
        prob, Yp, tau, Tv = A_._problem(M); Yp.value = (U0 * np.sqrt(np.maximum(l0, 0))) @ U0.conj().T; tau.value = 1e-3
        prob.solve(solver='CLARABEL'); err['ANM (noise-free data)'].append(d(root_music(Tv.value, K)))
        order.append(mdl_order(R + 0 * R, 10 ** 6) == K)
    log(f'A  noise-free exactness on {nrep} exact covariances with 1-3 uncorrelated sources (max |error| in rad of omega):')
    for k, v in err.items(): log(f'     {k:26s} {np.max(v):.1e}')
    log(f'     MDL order correct (N = 1e6): {np.mean(order) * 100:.0f}% of cases')


# ----------------------------------------------------------------------------- B
BASE = {'MUSIC': lambda X, R: music(R, 1)[0], 'root-MUSIC': lambda X, R: root_music(R, 1)[0],
        'ESPRIT': lambda X, R: esprit(R, 1)[0], 'MDL-MUSIC': lambda X, R: mdl_music(R, 10 ** 6),
        'Tyler-MUSIC': lambda X, R: music(tyler_cov(X), 1)[0], 'FBSS-AS': lambda X, R: fbss_as(R),
        'IAA-AS': lambda X, R: iaa(X), 'SBL-AS': lambda X, R: sbl(R, 10 ** 6)[0], 'ANM-AS': lambda X, R: anm_as(X, 1.0),
        'Pavel-FBSS': lambda X, R: fbss_pavel(R), 'FTMR-AS': lambda X, R: ftmr_as(R),
        'StructCov-AS': lambda X, R: structcov_as(R, iters=30, N=10 ** 6)}


def part_B():
    bw = 2 * np.pi / M
    log('B  population limit (exact covariance, SNR 10 dB): error of the source estimate in degrees')
    cases = [('uncorrelated, rho=-6 dB, 1.0 bw', exp2_att(-6, 1.0, None)), ('coherent real, rho=-6 dB, 1.0 bw', exp2_att(-6, 1.0, 0.0)),
             ('coherent real, rho=-6 dB, 0.66 bw', exp2_att(-6, 0.66, 0.0)), ('coherent quadrature, rho=-10 dB, 0.5 bw', exp2_att(-10, 0.5, np.pi / 2))]
    hdr = f"     {'method':13s} " + ' '.join(f'{c[0]:>38s}' for c in cases)
    log(hdr)
    res = {}
    for c, att in cases:
        R = true_cov(M, W0, 10.0, att)
        lam, U = np.linalg.eigh(R); X = np.sqrt(M) * (U * np.sqrt(np.maximum(lam, 0))) @ U.conj().T   # X X^H / M = R exactly
        for m, f in BASE.items():
            res[m, c] = w2deg(music(R, 1)[0] if m == 'Tyler-MUSIC' else f(X, R)) - TH0   # Tyler's population shape matrix is R
    for m in BASE:
        log(f'     {m:13s} ' + ' '.join(f'{res[m, c[0]]:38.4f}' for c in cases))
    log('     grid steps: SBL %.3f deg, IAA %.3f deg (in theta at 10 deg)' % tuple(
        np.rad2deg((g[1] - g[0]) / (np.pi * np.cos(np.deg2rad(TH0)))) for g in (SBL_GRID, IAA_GRID)))


def exp2_att(rho_db, d_bw, psi):
    import exp2
    a = exp2.att(M, rho_db, d_bw, 0.0 if psi is None else psi)
    if psi is None:                     # uncorrelated spoofer of the same power and offset
        a = dict(w=a['w'], alpha=np.array([0.]), q=np.array([10 ** (rho_db / 10)]))
    return a


# ----------------------------------------------------------------------------- C
def _clean_job(args):
    N, i0, n = args
    rng = np.random.default_rng(zlib.crc32(f'audit/clean/{N}/{i0}'.encode()))
    E = {m: [] for m in BASE}
    for _ in range(n):
        X, _ = simulate(M, N, W0, 10.0, exp.SCEN['clean'], rng); R = scm(X)
        for m, f in BASE.items():
            if m == 'MDL-MUSIC': e = mdl_music(R, N)
            elif m == 'SBL-AS': e = sbl(R, N)[0]
            elif m == 'StructCov-AS': e = structcov_as(R, N=N)
            else: e = f(X, R)
            E[m].append(w2deg(e) - TH0)
    return E


def part_C(ntr=200):
    log(f'C  attack-free efficiency, RMSE/CRB over {ntr} trials (SNR 10 dB)')
    out = {}
    for N in (200, 5000):
        jobs = [(N, i, ntr // 8) for i in range(8)]
        with Pool(int(os.environ.get('NPROC', 2))) as p: parts = p.map(_clean_job, jobs)
        crb = np.sqrt(crb_deg(M, N, TH0, 10.0, exp.SCEN['clean']))   # crb_deg returns a variance
        for m in BASE: out[m, N] = rmse(np.concatenate([q[m] for q in parts])) / crb
    for m in BASE: log(f'     {m:13s} N=200: {out[m, 200]:6.3f}   N=5000: {out[m, 5000]:6.3f}')


# ----------------------------------------------------------------------------- D
def part_D(n=12):
    import cvxpy as cp, anm as A_
    log(f'D  solver accuracy on {n} trials per cell (degrees)')
    for key in ['coh -6', 'two-ant -6', 'clean']:
        Xs = trials(key, n); dA, dS, ob = [], [], []
        for X in Xs:
            R = scm(X)
            w_scs = anm_as(X, 1.0)
            prob, Yp, tau, T = A_._problem(M)
            prob.solve(solver=cp.CLARABEL)
            Tv = T.value; ev = np.linalg.eigvalsh(Tv); r = max(1, min(int(np.sum(ev > 1e-3 * ev[-1])), M - 1))
            ws = np.atleast_1d(root_music(Tv, r)); Am = steer(M, ws); Ap = np.linalg.pinv(Am)
            w_ip = ws[int(np.argmax(np.real(np.diag(Ap @ Tv @ Ap.conj().T))))]
            dA.append(abs(w2deg(w_scs) - w2deg(w_ip)))
            T5, T30 = structcov_T(R, 5), structcov_T(R, 30)
            nll = lambda T: np.linalg.slogdet(T)[1] + np.real(np.trace(np.linalg.solve(T, R)))
            ob.append(nll(T5) - nll(T30))
            dS.append(abs(w2deg(structcov_as(R, iters=5)) - w2deg(structcov_as(R, iters=30))))
        log(f'     {key:11s} ANM-AS SCS vs CLARABEL: median {np.median(dA):.1e}, max {np.max(dA):.1e} | '
            f'StructCov-AS 5 vs 30 MM steps: median {np.median(dS):.1e}, max {np.max(dS):.1e}, objective gap median {np.median(ob):.1e}')


# ----------------------------------------------------------------------------- E
FB_MS = list(range(6, 16))


def ftmr2(R, rbar=3):
    """FTMR with both row offsets (uses all M rows): an enhanced variant, not the published one."""
    Mm = R.shape[0]; L = (Mm + 1) // 2              # same subarray size as the published FTMR; offsets c = L-1 .. M-L
    Rf = np.zeros((L, L), complex)
    for c in range(L - 1, Mm - L + 1):
        idx = c + np.arange(L)[:, None] - np.arange(L)[None, :]
        for i in range(Mm): T = R[idx, i]; Rf += T @ T.conj().T
    w = music(Rf, rbar); p, _ = ls_powers(R, w, noise_level(R, rbar)); return w[int(np.argmax(p))]


def root_as(R, K):
    w = np.atleast_1d(root_music(R, K)); p, _ = ls_powers(R, w, noise_level(R, K)); return w[int(np.argmax(p))]


FINE_SBL = np.linspace(SBL_GRID[0], SBL_GRID[-1], 4 * (len(SBL_GRID) - 1) + 1)
FINE_IAA = np.linspace(IAA_GRID[0], IAA_GRID[-1], 2 * (len(IAA_GRID) - 1) + 1)
TUNE = {'FBSS (any Ms)': {f'Ms={m}': (lambda m: lambda X, R: fbss_as(R, Ms=m))(m) for m in FB_MS},
        'FTMR-AS': {'published': lambda X, R: ftmr_as(R), 'all rows': lambda X, R: ftmr2(R)},
        'MDL-MUSIC': {f'rbar={r}': (lambda r: lambda X, R: mdl_music(R, N0, rbar=r))(r) for r in (2, 3, 4)},
        'root-MUSIC-AS': {f'K={k}': (lambda k: lambda X, R: root_as(R, k))(k) for k in (1, 2, 3)},
        'SBL-AS': {'paper grid': lambda X, R: sbl(R, N0)[0], '4x grid, 400 it': lambda X, R: sbl(R, N0, grid=FINE_SBL, iters=400)[0]},
        'IAA-AS': {'paper grid': lambda X, R: iaa(X), '2x grid, 40 it': lambda X, R: iaa(X, iters=40, grid=FINE_IAA)},
        'ANM-AS': {f'eta={e}': (lambda e: lambda X, R: anm_as(X, e))(e) for e in (0.25, 0.5, 1.0, 2.0, 4.0)},
        'StructCov-AS': {'5 steps': lambda X, R: structcov_as(R, iters=5, N=N0), '30 steps': lambda X, R: structcov_as(R, iters=30, N=N0)}}
CELLS = ['clean', 'coh -30', 'coh -25', 'coh -20', 'coh -15', 'coh -6', 'coh -2', 'side -6', 'incoh -6', 'partial -6', 'two-ant -6']


def _tune_job(args):
    key, a, b, fam = args
    fn = f'{RES}/audit_chunks/{key}__{fam}__{a:04d}.npz'.replace(' ', '_')
    if os.path.exists(fn): return fn
    Xs = trials(key, b)[a:]
    E = {s: np.array([w2deg(f(X, scm(X))) - TH0 for X in Xs]) for s, f in TUNE[fam].items()}
    np.savez(fn, **E); return fn


NSLOW = {'StructCov-AS': 50, 'SBL-AS': 100}
# scenarios where the gain of SMILE in Table III is small: more trials for every setting
NBIG = {'clean', 'coh -30', 'side -6', 'incoh -6'}
NSLOW_BIG = {'StructCov-AS': 200, 'SBL-AS': 300}


def ntrials(key, fam, n_fast=200):
    if key in NBIG: return NSLOW_BIG.get(fam, 1000)
    return NSLOW.get(fam, n_fast)


def part_E(n_fast=200):
    os.makedirs(f'{RES}/audit_chunks', exist_ok=True)
    jobs = [(k, a, a + 25, fam) for k in CELLS for fam in TUNE for a in range(0, ntrials(k, fam, n_fast), 25)]
    with Pool(int(os.environ.get('NPROC', 2))) as p:
        for i, fn in enumerate(p.imap_unordered(_tune_job, jobs)):
            if i % 40 == 0: print(time.strftime('%H:%M:%S'), i, len(jobs), flush=True)
    log(f'E  best baseline per cell over all methods and all settings, chosen with hindsight, against SMILE on common trials')
    log(f"     {'cell':11s} {'n':>4s} {'SMILE':>7s} {'best tuned baseline':>34s} {'RMSE':>7s} {'ratio':>6s}  95% interval   verdict")
    rng = np.random.default_rng(7); summ = []
    for key in CELLS:
        es_all = np.load(f'{RES}/smile__main__{key}.npz')['e']
        best = None
        for fam in TUNE:
            n = ntrials(key, fam, n_fast)
            E = {}
            for a in range(0, n, 25):
                d = np.load(f'{RES}/audit_chunks/{key}__{fam}__{a:04d}.npz'.replace(' ', '_'))
                for s in d.files: E.setdefault(s, []).append(d[s])
            for s, v in E.items():
                v = np.concatenate(v); es = es_all[:len(v)]
                r = rmse(v) / rmse(es)
                if best is None or r < best[0]: best = (r, f'{fam}, {s}', v, es)
        from rio import load
        Est = load('main', key)[0]                       # methods without a setting to tune, same trials
        for m in ('MUSIC', 'root-MUSIC', 'ESPRIT', 'Tyler-MUSIC'):
            nn = ntrials(key, 'fixed', n_fast); v = Est[m][:nn]; es = es_all[:nn]; r = rmse(v) / rmse(es)
            if r < best[0]: best = (r, f'{m} (no setting)', v, es)
        r, name, v, es = best; n = len(v)
        idx = rng.integers(0, n, (4000, n))
        rat = np.sqrt(np.mean(v[idx] ** 2, 1) / np.mean(es[idx] ** 2, 1)); lo, hi = np.percentile(rat, [2.5, 97.5])
        verdict = 'SMILE better' if lo > 1 else ('baseline better' if hi < 1 else 'tie')
        summ.append((key, verdict))
        log(f'     {key:11s} {n:4d} {rmse(es):7.4f} {name:>34s} {rmse(v):7.4f} {r:6.2f}  [{lo:.2f}, {hi:.2f}]  {verdict}')
    att = [v for k, v in summ if k != 'clean']
    mac = {'verWin': sum(v == 'SMILE better' for v in att), 'verTie': sum(v == 'tie' for v in att), 'verLoss': sum(v == 'baseline better' for v in att), 'verCells': len(att)}
    from paths import TEX
    open(f'{TEX}/numbers_verify.tex', 'w').write(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in mac.items()))
    log('     ' + str(mac))


if __name__ == '__main__':
    parts = sys.argv[1:] or ['A', 'B', 'C', 'D', 'E']
    log(f'\n=== baseline verification {time.strftime("%Y-%m-%d %H:%M")} parts {parts} ===')
    for p in parts: globals()[f'part_{p}']()
