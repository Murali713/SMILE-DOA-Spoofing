import numpy as np
from core import *

def _pair_V(R, a0, Ra0, r00, A1, RA1, r11, M, trR):
    """SML concentrated cost for pairs (a0[:,i], A1[:,i]) vectorised."""
    r01 = np.sum(a0.conj() * RA1, axis=0)
    F = np.real(np.sum(a0.conj() * A1, axis=0))
    detG = np.maximum(np.real(r00 * r11) - np.abs(r01) ** 2, 1e-300)
    detC = np.maximum(M * M - F ** 2, 1e-12)
    trCG = (M * np.real(r00) + M * np.real(r11) - 2 * F * np.real(r01)) / detC
    s2 = np.maximum((trR - trCG) / (M - 2), 1e-12)
    V = np.log(detG) - np.log(detC) + (M - 2) * np.log(s2)
    # LS powers: Pi = C^-1 (G - s2 C) C^-1
    G00 = np.real(r00) - s2 * M; G11 = np.real(r11) - s2 * M; G01 = r01 - s2 * F
    # C^-1 = [[M,-F],[-F,M]]/detC
    p0 = (M * M * G00 - 2 * M * F * np.real(G01) + F * F * G11) / detC ** 2
    p1 = (F * F * G00 - 2 * M * F * np.real(G01) + M * M * G11) / detC ** 2
    return V, p0, p1, s2

def V1(R, w):
    M = R.shape[0]; a = steer(M, np.atleast_1d(w))
    r = np.real(np.sum(a.conj() * (R @ a), axis=0)) / M
    s2 = np.maximum((np.real(np.trace(R)) - r) / (M - 1), 1e-12)
    return np.log(r) + (M - 1) * np.log(s2)

W1GRID = np.linspace(-np.pi * np.sin(np.deg2rad(85)), np.pi * np.sin(np.deg2rad(85)), 1601)

def il_estimate(R, N, w1hat, win=0.6, dmin=0.15, grid=W1GRID, it=36, return_all=False):
    """Integrated-likelihood (spoofer-marginalised) estimate of the legitimate DOA
    under the two-atom model; legit atom constrained to be the stronger one."""
    M = R.shape[0]; bw = 2 * np.pi / M; trR = np.real(np.trace(R))
    g = grid[np.abs(grid - w1hat) > dmin * bw]
    A1 = steer(M, g); RA1 = R @ A1; r11 = np.real(np.sum(A1.conj() * RA1, axis=0))
    def ev(w0v):
        a0 = steer(M, 0.0) * 0 + np.exp(1j * np.outer(idx(M), w0v))
        Ra0 = R @ a0; r00 = np.real(np.sum(a0.conj() * Ra0, axis=0))
        return _pair_V(R, a0, Ra0, r00, A1, RA1, r11, M, trR)
    lo = np.full(g.size, w1hat - win * bw); hi = np.full(g.size, w1hat + win * bw)
    gr = (np.sqrt(5) - 1) / 2
    x1 = hi - gr * (hi - lo); x2 = lo + gr * (hi - lo)
    f1 = ev(x1)[0]; f2 = ev(x2)[0]
    for _ in range(it):
        m = f1 < f2
        hi = np.where(m, x2, hi); lo = np.where(m, lo, x1)
        x2n = np.where(m, x1, lo + gr * (hi - lo)); x1n = np.where(m, hi - gr * (hi - lo), x2)
        x1, x2 = x1n, x2n
        f1 = ev(x1)[0]; f2 = ev(x2)[0]
    w0 = 0.5 * (lo + hi)
    V, p0, p1, s2 = ev(w0)
    ok = p0 >= p1
    logw = np.where(ok, -N * V, -np.inf)
    mx = logw.max()
    wts = np.exp(logw - mx); Z = wts.sum()
    est = float(np.sum(wts * w0) / Z)
    logZ2 = mx + np.log(Z) + np.log((g[1] - g[0]) / (2 * np.pi))
    if return_all:
        return est, dict(logZ2=logZ2, g=g, w0=w0, wts=wts / Z, V=V, p0=p0, p1=p1)
    return est, logZ2

def VK(R, W):
    """Vectorised SML cost for a batch of K-atom configurations.
    W: (B,K) spatial frequencies. Returns V (B,), Pi diag (B,K), s2 (B,)."""
    M = R.shape[0]; B, K = W.shape
    A = np.exp(1j * idx(M)[None, :, None] * W[:, None, :])        # B,M,K
    RA = np.einsum('mn,bnk->bmk', R, A)
    G = np.einsum('bmk,bml->bkl', A.conj(), RA)                     # B,K,K
    C = np.real(np.einsum('bmk,bml->bkl', A.conj(), A)) + 0j
    Ci = np.linalg.inv(C)
    trCG = np.real(np.einsum('bkl,blk->b', Ci, G))
    s2 = np.maximum((np.real(np.trace(R)) - trCG) / (M - K), 1e-12)
    _, ldG = np.linalg.slogdet(G); _, ldC = np.linalg.slogdet(C)
    V = ldG - ldC + (M - K) * np.log(s2)
    Pi = Ci @ (G - s2[:, None, None] * C) @ Ci
    return V, np.real(np.einsum('bkk->bk', Pi)), s2

def _golden_batch(f, lo, hi, it=28):
    gr = (np.sqrt(5) - 1) / 2
    x1 = hi - gr * (hi - lo); x2 = lo + gr * (hi - lo)
    f1 = f(x1); f2 = f(x2)
    for _ in range(it):
        m = f1 < f2
        hi = np.where(m, x2, hi); lo = np.where(m, lo, x1)
        x2n = np.where(m, x1, lo + gr * (hi - lo)); x1n = np.where(m, hi - gr * (hi - lo), x2)
        x1, x2 = x1n, x2n
        f1 = f(x1); f2 = f(x2)
    return 0.5 * (lo + hi)

def il_nested(R, N, base, win=0.3, dmin=0.15, grid=W1GRID, sweeps=2, it=28):
    """Marginalise one further spoofer atom on a grid while profiling the atoms in
    `base` (base[0] = legitimate-atom initial value). Returns posterior-mean
    legit DOA, log-evidence (up to const), and per-grid arrays."""
    M = R.shape[0]; bw = 2 * np.pi / M; K0 = len(base)
    g = grid.copy()
    for b in base:
        g = g[np.abs(g - b) > dmin * bw]
    Bn = g.size
    Wc = np.tile(np.asarray(base, float), (Bn, 1))
    for _ in range(sweeps):
        for j in range(K0):
            def f(x, j=j):
                Wt = Wc.copy(); Wt[:, j] = x
                return VK(R, np.column_stack([Wt, g]))[0]
            Wc[:, j] = _golden_batch(f, Wc[:, j] - win * bw, Wc[:, j] + win * bw, it)
    V, P, s2 = VK(R, np.column_stack([Wc, g]))
    ok = P[:, 0] >= P[:, 1:].max(axis=1)
    logw = np.where(ok, -N * V, -np.inf)
    mx = logw.max(); wts = np.exp(logw - mx); Z = wts.sum()
    est = float(np.sum(wts * Wc[:, 0]) / Z)
    logZ = mx + np.log(Z) + np.log((g[1] - g[0]) / (2 * np.pi))
    jmap = int(np.argmax(logw))
    return est, logZ, dict(g=g, W=Wc, wts=wts / Z, V=V, P=P, map=np.append(Wc[jmap], g[jmap]))

# ----------------------------------------------------------- fast versions
def _cost_from_cols(R, cols, RAs, trR):
    M = R.shape[0]; K = len(cols); B = cols[0].shape[1]
    G = np.empty((B, K, K), complex); C = np.empty((B, K, K), complex)
    for k in range(K):
        for l in range(k, K):
            G[:, k, l] = np.sum(cols[k].conj() * RAs[l], axis=0)
            C[:, k, l] = np.real(np.sum(cols[k].conj() * cols[l], axis=0))
            if l > k:
                G[:, l, k] = G[:, k, l].conj(); C[:, l, k] = C[:, k, l]
    off = np.abs(C - np.real(C) * np.eye(K)[None]) if False else None
    coh = np.max(np.abs(np.real(C)) / M - np.eye(K)[None], axis=(1, 2))   # max off-diag |F|/M
    bad = coh > 0.995                                                     # colliding atoms
    C = C + (1e-9 * M) * np.eye(K)[None]
    G = G + (1e-12 * max(trR, 1.0)) * np.eye(K)[None]
    Ci = np.linalg.inv(C)
    trCG = np.real(np.einsum('bkl,blk->b', Ci, G))
    s2 = np.maximum((trR - trCG) / (M - K), 1e-12)
    _, ldG = np.linalg.slogdet(G); _, ldC = np.linalg.slogdet(C)
    V = ldG - ldC + (M - K) * np.log(s2)
    V = np.where(bad, 1e6, V)
    Pd = np.real(np.einsum('bkk->bk', Ci @ (G - s2[:, None, None] * C) @ Ci))
    return V, Pd, s2

def il_fast(R, N, base, g, win=0.3, dmin=0.15, sweeps=2, it=18, constrain=True):
    """Fast integrated-likelihood stage: atoms in `base` profiled (golden,
    coordinate-wise), one extra spoofer atom marginalised on grid g."""
    M = R.shape[0]; bw = 2 * np.pi / M; K0 = len(base); trR = float(np.real(np.trace(R)))
    for b in base:
        g = g[np.abs(g - b) > dmin * bw]
    B = g.size; ii = idx(M)[:, None]
    Ag = np.exp(1j * ii * g[None, :]); RAg = R @ Ag
    Wc = np.tile(np.asarray(base, float), (B, 1))
    cols = [np.exp(1j * ii * Wc[:, j][None, :]) for j in range(K0)]
    RAs = [R @ c for c in cols]
    gr = (np.sqrt(5) - 1) / 2
    for _ in range(sweeps):
        for j in range(K0):
            def f(x):
                c = np.exp(1j * ii * x[None, :]); cc = cols.copy(); rr = RAs.copy()
                cc[j] = c; rr[j] = R @ c
                return _cost_from_cols(R, cc + [Ag], rr + [RAg], trR)[0]
            lo = Wc[:, j] - win * bw; hi = Wc[:, j] + win * bw
            x1 = hi - gr * (hi - lo); x2 = lo + gr * (hi - lo); f1 = f(x1); f2 = f(x2)
            for _ in range(it):
                m = f1 < f2
                hi = np.where(m, x2, hi); lo = np.where(m, lo, x1)
                xn = np.where(m, hi - gr * (hi - lo), lo + gr * (hi - lo)); fn = f(xn)
                x1, f1, x2, f2 = (np.where(m, xn, x2), np.where(m, fn, f2),
                                  np.where(m, x1, xn), np.where(m, f1, fn))
            Wc[:, j] = 0.5 * (lo + hi)
            cols[j] = np.exp(1j * ii * Wc[:, j][None, :]); RAs[j] = R @ cols[j]
    V, P, s2 = _cost_from_cols(R, cols + [Ag], RAs + [RAg], trR)
    ok = (P[:, 0] >= P[:, 1:].max(axis=1)) if constrain else np.ones(B, bool)
    logw = np.where(ok, -N * V, -np.inf)
    mx = logw.max(); wts = np.exp(logw - mx); Z = wts.sum()
    est = float(np.sum(wts * Wc[:, 0]) / Z)
    logZ = mx + np.log(Z) + np.log((g[1] - g[0]) / (2 * np.pi))
    jm = int(np.argmax(logw))
    return est, logZ, dict(g=g, W=Wc, wts=wts / Z, V=V, P=P, map=np.append(Wc[jm], g[jm]), Vmap=V[jm])

# ------------------------------------------------ SMILE: final proposed method
GRID1 = np.linspace(-np.pi * np.sin(np.deg2rad(85)), np.pi * np.sin(np.deg2rad(85)), 1601)
GRID2 = np.linspace(-np.pi * np.sin(np.deg2rad(85)), np.pi * np.sin(np.deg2rad(85)), 801)

def smile(R, N, kmax=3, bma=True, occam=None, return_all=False, constrain=True, mode='marg', baf=False):
    """Integrated-likelihood stages of SMILE (used by smile_parts; the complete
    estimator of the paper is smile_estimate).
    Stage 0: one-atom DML.  Stage k (k=2..kmax): absorb the MAP atoms of the
    previous stage (profiled) and marginalise one further spoofer atom on a grid,
    with the legitimate atom constrained to be the strongest (identifiability
    region). Order chosen by MDL at the MAP configurations; optional Bayes-factor
    averaging with the attack-free model."""
    M = R.shape[0]
    occam = 1.0 * np.log(N) if occam is None else occam   # coherent replay: one complex gain = 2 real params
    w1 = cyclic_dml(R, np.array([music(R, 1)[0]]))[0]
    logZ1 = -N * float(np.ravel(V1(R, w1))[0])
    stages = []
    base = [w1]
    for k in range(2, kmax + 1):
        g = GRID1 if k == 2 else GRID2
        est, logZ, inf = il_fast(R, N, base, g, win=0.6 if k == 2 else 0.3,
                                 sweeps=1 if k == 2 else 2, it=24 if k == 2 else 18, constrain=constrain)
        if mode == 'map':
            crit_, Pi_, _ = stoch_fit(R, inf['map'], N)
            est = inf['map'][int(np.argmax(np.real(np.diag(Pi_))))]
        crit, Pi, _ = stoch_fit(R, inf['map'], N)
        pvar = float(np.sum(inf['wts'] * (inf['W'][:, 0] - est) ** 2))
        stages.append(dict(k=k, est=est, logZ=logZ, crit=crit, map=inf['map'], p=np.real(np.diag(Pi)), pvar=pvar))
        if len(stages) > 1 and stages[-1]['crit'] >= stages[-2]['crit']:
            stages.pop(); break
        base = list(inf['map'])
    s = stages[-1]
    out = s['est']
    P2 = 1.0
    lam = 0.0
    if baf:
        # bias-aware fusion: predicted limit point of the attack-free estimate under the
        # fitted absorbed model (Theorem 2), and plug-in variances of both estimates
        wm = np.asarray(s['map'], float)
        _, Pim, s2m = stoch_fit(R, wm, N)
        Am = steer(M, wm); Rm = Am @ Pim @ Am.conj().T + s2m * np.eye(M)
        b1 = float(np.angle(np.exp(1j * (music(Rm, 1)[0] - wm[0]))))
        p0 = max(float(np.real(Pim[0, 0])), 1e-12)
        try:
            v1 = crb_plugin(np.array([wm[0]]), np.array([[p0]]), s2m, M, N, 0)
            v2 = crb_plugin(wm, Pim, s2m, M, N, 0)
            lam = float(v2 / (v2 + v1 + b1 ** 2))
        except np.linalg.LinAlgError:
            lam = 0.0
        out = lam * w1 + (1 - lam) * s['est']
    if bma:
        lbf = stages[0]['logZ'] - logZ1 - occam
        P2 = 1.0 / (1.0 + np.exp(-np.clip(lbf, -60, 60)))
        out = P2 * out + (1 - P2) * w1
    if return_all:
        ps = np.sort(np.maximum(s['p'], 0))[::-1]
        lbf0 = stages[0]['logZ'] - logZ1
        return out, dict(k=s['k'], P_attack=P2, gamma=ps[1] / ps[0], map=s['map'], p=s['p'], w1=w1,
                         est=s['est'], lbf0=lbf0, lam=lam, pvar=s['pvar'])
    return out


# ------------------------------------------------ forward-backward symmetrisation and the uncorrelated absorbed model
def fb_cov(R):
    """Forward-backward symmetrisation; with the centred steering vector it maps
    A P A^H + s2 I to A Re(P) A^H + s2 I (atoms and atom powers unchanged)."""
    J = np.eye(R.shape[0])[::-1]
    return 0.5 * (R + J @ R.conj() @ J)

def _unc_powers(R, A, iters=25):
    """ML powers of uncorrelated atoms (diagonal Pi) and noise, fixed-point iterations."""
    M, K = A.shape
    s2 = max(np.real(np.linalg.eigvalsh(R))[0], 1e-6)
    Ap = np.linalg.pinv(A)
    p = np.maximum(np.real(np.diag(Ap @ (R - s2 * np.eye(M)) @ Ap.conj().T)), 1e-6)
    for _ in range(iters):
        S = (A * p) @ A.conj().T + s2 * np.eye(M); Si = np.linalg.inv(S)
        SA = Si @ A
        num = np.real(np.sum(SA.conj() * (R @ SA), axis=0)); den = np.real(np.sum(A.conj() * SA, axis=0))
        p = np.maximum(p * num / np.maximum(den, 1e-12), 1e-9)
        s2 = max(s2 * np.real(np.trace(Si @ R @ Si)) / max(np.real(np.trace(Si)), 1e-12), 1e-9)
    S = (A * p) @ A.conj().T + s2 * np.eye(M)
    nll = np.linalg.slogdet(S)[1] + np.real(np.trace(np.linalg.solve(S, R)))
    return p, s2, nll

def unc_ml(R, w_init, iters=60):
    """Stochastic ML with uncorrelated atoms (diagonal Pi), local refinement of all
    directions from w_init; returns directions, powers, noise."""
    from scipy.optimize import minimize
    M = R.shape[0]
    f = lambda w: _unc_powers(R, steer(M, w), 15)[2]
    r = minimize(f, np.asarray(w_init, float), method='Nelder-Mead',
                 options=dict(xatol=1e-5, fatol=1e-7, maxiter=iters * len(w_init)))
    p, s2, _ = _unc_powers(R, steer(M, r.x), 40)
    return r.x, p, s2

def crb_diag(w, p, s2, M, N, j):
    """Stochastic CRB of w[j] for uncorrelated atoms: unknown w, p (diagonal) and s2."""
    A = steer(M, w); D = dsteer(M, w); K = len(w)
    R = (A * p) @ A.conj().T + s2 * np.eye(M); Ri = np.linalg.inv(R)
    dR = [p[i] * (np.outer(D[:, i], A[:, i].conj()) + np.outer(A[:, i], D[:, i].conj())) for i in range(K)]
    dR += [np.outer(A[:, i], A[:, i].conj()) for i in range(K)] + [np.eye(M, dtype=complex)]
    T = [Ri @ d for d in dR]; n = len(T)
    F = np.array([[N * np.real(np.sum(T[a] * T[b].T)) for b in range(n)] for a in range(n)])
    return float(np.linalg.inv(F)[j, j])

# ------------------------------------------------ SMILE, final form: parts + combination
def _fim(w, Pi, s2, M, N, diag=False):
    """Slepian-Bangs FIM of R = A(w) Pi A^H + s2 I.  Parameters: directions w,
    then the entries of Pi (diagonal powers only if diag, otherwise all real and
    imaginary parts of the Hermitian Pi), then s2.  Returns (F, dR, R)."""
    A = steer(M, w); D = dsteer(M, w); K = len(w)
    R = A @ Pi @ A.conj().T + s2 * np.eye(M)
    dR = []
    for i in range(K):
        Di = np.zeros_like(A); Di[:, i] = D[:, i]
        dR.append(Di @ Pi @ A.conj().T + A @ Pi @ Di.conj().T)
    for a in range(K):
        for b in range(a, K):
            if a == b:
                dR.append(np.outer(A[:, a], A[:, a].conj()))
            elif not diag:
                E = np.zeros((K, K), complex); E[a, b] = E[b, a] = 1.0
                dR.append(A @ E @ A.conj().T)
                E = np.zeros((K, K), complex); E[a, b] = 1j; E[b, a] = -1j
                dR.append(A @ E @ A.conj().T)
    dR.append(np.eye(M, dtype=complex))
    Ri = np.linalg.inv(R); T = [Ri @ d for d in dR]; n = len(T)
    F = np.empty((n, n))
    for a in range(n):
        for b in range(a, n):
            F[a, b] = F[b, a] = N * np.real(np.sum(T[a] * T[b].T))
    return F, dR, R

def _bartlett_peak(R, w, it=30):
    """Local maximiser of a(w)^H R a(w) (the one-atom ML limit point) from w."""
    M = R.shape[0]; n = idx(M)
    for _ in range(it):
        a = np.exp(1j * n * w); ad = 1j * n * a; add = -(n ** 2) * a
        f1 = 2 * np.real(ad.conj() @ R @ a)
        f2 = 2 * np.real(add.conj() @ R @ a + ad.conj() @ R @ ad)
        if f2 >= 0:
            break
        step = -f1 / f2
        step = float(np.clip(step, -0.02, 0.02)); w = w + step
        if abs(step) < 1e-10:
            break
    return float(w)

def fusion_weight(w1, wl, Pi, s2, M, N, j, Rhat, diag=False):
    """Influence-function (delta-method) fusion of the attack-free one-atom fit w1
    with the absorbed-model estimate of the legitimate direction wl[j].
    Both estimates are, to first order, linear functionals of the sample
    covariance:  dw1 = tr(H1 dR),  dtheta = F^{-1} s(dR),  s_k = N tr(A_k dR),
    A_k = Rm^{-1} D_k Rm^{-1}  (Rm: fitted absorbed model; FB-symmetric models
    give the same scores on the raw and on the FB-averaged covariance).
    Their (co)variances follow from Cov(tr(X dR), tr(Y dR)) = tr(X R Y R)/N with
    the raw sample covariance Rhat in place of R (sandwich form; robust to the
    imaginary coupling that FB removes from the model).
    g1 = one-atom limit point under Rm, b1 = g1 - wl[j].
    Returns the minimum-MSE weight of lam*w1 + (1-lam)*w_abs and its ingredients."""
    wl = np.asarray(wl, float)
    try:
        F, dR, Rm = _fim(wl, Pi, s2, M, N, diag)
        Fi = np.linalg.inv(F)
    except np.linalg.LinAlgError:
        return 0.0, {}
    n = idx(M)
    g1 = _bartlett_peak(Rm, float(w1))
    a = np.exp(1j * n * g1); ad = 1j * n * a; add = -(n ** 2) * a
    f2 = 2 * np.real(add.conj() @ Rm @ a + ad.conj() @ Rm @ ad)
    if not np.isfinite(f2) or f2 >= 0:
        return 0.0, {}
    G1 = -2.0 * np.outer(a, ad.conj()) / f2; H1 = 0.5 * (G1 + G1.conj().T)
    Rmi = np.linalg.inv(Rm); R = Rhat
    A = [Rmi @ d @ Rmi for d in dR]
    AR = [x @ R for x in A]; HR = H1 @ R
    S = np.array([[N * np.real(np.sum(AR[k] * AR[l].T)) for l in range(len(A))] for k in range(len(A))])
    C1 = np.array([np.real(np.sum(AR[k] * HR.T)) for k in range(len(A))])
    v1 = float(np.real(np.sum(HR * HR.T))) / N
    V = Fi @ S @ Fi
    va = float(V[j, j]); c = float(Fi[j] @ C1)
    b1 = float(np.angle(np.exp(1j * (g1 - wl[j]))))
    den = va + v1 + b1 ** 2 - 2 * c
    lam = float(np.clip((va - c) / den, 0.0, 1.0)) if den > 0 else 0.0
    return lam, dict(b1=b1, v1=v1, va=va, c=c, g1=g1)

def smile_parts(R0, N, fb=True, mode='marg', constrain=True, kmax=3):
    """Everything SMILE computes from the data (stored per trial so that the
    final combination can be reproduced exactly)."""
    R = fb_cov(R0) if fb else R0; M = R.shape[0]
    _, inf = smile(R, N, bma=False, baf=False, return_all=True, mode=mode,
                   constrain=constrain, kmax=kmax)
    wm = np.asarray(inf['map'], float); K = len(wm)
    _, Pim, s2m = stoch_fit(R, wm, N)
    Am = steer(M, wm); Rm = Am @ Pim @ Am.conj().T + s2m * np.eye(M)
    nll_coh = N * (np.linalg.slogdet(Rm)[1] + np.real(np.trace(np.linalg.solve(Rm, R))))
    wu, pu, su = unc_ml(R, wm)
    S = (steer(M, wu) * pu) @ steer(M, wu).conj().T + su * np.eye(M)
    nll_unc = N * (np.linalg.slogdet(S)[1] + np.real(np.trace(np.linalg.solve(S, R))))
    return dict(M=M, N=N, R0=np.array(R0), w1=float(inf['w1']), est=float(inf['est']), wm=wm, Pim=Pim,
                s2m=float(s2m), wu=np.asarray(wu, float), pu=np.asarray(pu, float), su=float(su),
                lr=float(nll_unc - nll_coh), lbf0=float(inf['lbf0']), gamma=float(inf['gamma']), k=int(inf['k']),
                pvar=float(inf['pvar']))

def smile_combine(P_, fusion='risk', coh_test=True, bma=True, kappa=1.0):
    """Final SMILE estimate from its parts: coherence test, attack probability and
    fusion.  fusion: 'risk' (final: posterior-risk influence-function weight, eq. (fusion)),
    'if' (influence-function weight under the attack hypothesis, then Bayes-factor
    averaging), 'indep' (weight that ignores the correlation c, then averaging),
    'none' (plain Bayes-factor averaging of the absorbed and attack-free fits)."""
    M, N = P_['M'], P_['N']; w1 = P_['w1']; K = len(P_['wm'])
    coherent = (P_['lr'] > 0.25 * K * (K - 1) * np.log(N)) if coh_test else True
    if coherent:
        wl, Pi, s2, j, diag, wabs = P_['wm'], P_['Pim'], P_['s2m'], 0, False, P_['est']
    else:
        j = int(np.argmax(P_['pu'])); wl, Pi, s2, diag = P_['wu'], np.diag(P_['pu']).astype(complex), P_['su'], True
        wabs = float(P_['wu'][j])
    lam = 0.0
    Pa = 1.0 / (1.0 + np.exp(-np.clip(P_['lbf0'] - kappa * np.log(N), -60, 60))) if bma else 1.0
    if fusion == 'risk':
        # posterior-risk weight: minimise P*MSE_attack(lam) + (1-P)*MSE_clean(lam)
        _, q = fusion_weight(w1, wl, Pi, s2, M, N, j, P_['R0'], diag)
        if q:
            ex = max(q['va'] - q['c'], 0.0); den = ex + Pa * (q['v1'] - q['c'] + q['b1'] ** 2)
            lam = float(np.clip(ex / den, 0, 1)) if den > 0 else 1.0
        est = lam * w1 + (1 - lam) * wabs
        return est, dict(P_attack=Pa, coherent=bool(coherent), lam=lam)
    if fusion == 'if':
        lam, _ = fusion_weight(w1, wl, Pi, s2, M, N, j, P_['R0'], diag)
    elif fusion == 'indep':
        A = steer(M, wl); Rm = A @ Pi @ A.conj().T + s2 * np.eye(M)
        b1 = float(np.angle(np.exp(1j * (music(Rm, 1)[0] - wl[j]))))
        try:
            v1 = crb_plugin(np.array([wl[j]]), np.array([[max(float(np.real(Pi[j, j])), 1e-12)]]), s2, M, N, 0)
            va = crb_diag(wl, np.real(np.diag(Pi)), s2, M, N, j) if diag else crb_plugin(wl, Pi, s2, M, N, j)
            lam = float(va / (va + v1 + b1 ** 2))
        except np.linalg.LinAlgError:
            lam = 0.0
    est = lam * w1 + (1 - lam) * wabs
    return Pa * est + (1 - Pa) * w1, dict(P_attack=Pa, coherent=bool(coherent), lam=lam)


def smile_estimate(R0, N, return_all=False):
    """SMILE as described in the paper (Algorithm 1).
    R0: raw sample covariance X X^H / N of a half-wavelength ULA (centred steering
    vector a(w) = exp(j w (m - (M-1)/2)), w = pi sin(theta)); N: number of snapshots.
    Returns the estimate of the legitimate spatial frequency w0 and, if requested,
    a dict with the certificates P_attack and gamma, the coherence decision and the
    fusion weight lam."""
    P_ = smile_parts(R0, N)
    w, info = smile_combine(P_)
    if return_all:
        return w, dict(info, gamma=P_['gamma'], lbf0=P_['lbf0'], k=P_['k'])
    return w
