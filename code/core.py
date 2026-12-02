"""Core array-processing library for the SMILE paper.

Used by the paper's pipeline: steering vectors, simulation, exact covariances,
MUSIC / root-MUSIC / ESPRIT, MDL, LS powers, FBSS, Tyler, SBL, IAA, the lifted
over-parameterised ESPRIT (ase, Theorem 5), cyclic DML, stochastic MDL fit,
and the Slepian--Bangs CRB under attack (crb_attack / crb_deg).
Functions named case_*, sas and ase_ml are earlier design iterations of the
proposed estimator; they are kept for transparency and are not used by the
paper's results.  The final estimator (SMILE) is in il.py.
"""
"""Core library: array model, spoofing attacks, baseline DOA estimators,
the proposed Absorb-and-Select Estimator (ASE), and the stochastic CRB.

Conventions
-----------
* Uniform linear array (ULA), M sensors, half-wavelength spacing.
* Centred phase reference: element index m - (M-1)/2, so that the array
  kernel a(w)^H a(w') is real (Dirichlet kernel).
* Spatial frequency w = pi*sin(theta) in rad; theta in degrees for reporting.
"""
import numpy as np
from numpy.linalg import eigh, pinv, lstsq, svd

# ----------------------------------------------------------------- model
def idx(M):
    return np.arange(M) - (M - 1) / 2.0


def steer(M, w):
    """Steering matrix, columns a(w_k). w scalar or 1-D array."""
    w = np.atleast_1d(np.asarray(w, dtype=float))
    return np.exp(1j * np.outer(idx(M), w))


def deg2w(theta_deg):
    return np.pi * np.sin(np.deg2rad(theta_deg))


def w2deg(w):
    return np.rad2deg(np.arcsin(np.clip(np.asarray(w) / np.pi, -1, 1)))


def cgauss(shape, rng, power=1.0):
    return np.sqrt(power / 2) * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))


def simulate(M, N, w0, snr_db, attack, rng):
    """Generate snapshots X (M x N).

    attack: dict with keys
        'w'     : array of attacker angles (spatial freq) (L,)
        'alpha' : complex coherent (replay) gains (L,)  -> j_l = alpha_l s + v_l
        'q'     : independent (non-coherent) powers relative to p (L,)
    Legitimate power p = 1, noise power sigma^2 = 10^(-snr/10).
    """
    sigma2 = 10 ** (-snr_db / 10)
    s = cgauss((1, N), rng)
    X = steer(M, w0) @ s
    if attack is not None and len(attack['w']) > 0:
        A1 = steer(M, attack['w'])
        L = A1.shape[1]
        alpha = np.asarray(attack.get('alpha', np.zeros(L)), dtype=complex).reshape(L, 1)
        q = np.asarray(attack.get('q', np.zeros(L)), dtype=float)
        J = alpha @ s
        if np.any(q > 0):
            J = J + np.sqrt(q).reshape(L, 1) * cgauss((L, N), rng)
        X = X + A1 @ J
    X = X + cgauss((M, N), rng, sigma2)
    return X, sigma2


def true_cov(M, w0, snr_db, attack):
    sigma2 = 10 ** (-snr_db / 10)
    a0 = steer(M, w0)[:, 0]
    if attack is None or len(attack['w']) == 0:
        return np.outer(a0, a0.conj()) + sigma2 * np.eye(M)
    A1 = steer(M, attack['w'])
    L = A1.shape[1]
    alpha = np.asarray(attack.get('alpha', np.zeros(L)), dtype=complex)
    q = np.asarray(attack.get('q', np.zeros(L)), dtype=float)
    b = a0 + A1 @ alpha
    return np.outer(b, b.conj()) + (A1 * q) @ A1.conj().T + sigma2 * np.eye(M)


def attack_power(attack):
    if attack is None:
        return 0.0
    return float(np.sum(np.abs(attack.get('alpha', 0)) ** 2) + np.sum(attack.get('q', 0)))


def scm(X):
    return X @ X.conj().T / X.shape[1]

# ------------------------------------------------------------- utilities
GRID = np.linspace(-np.pi * np.sin(np.deg2rad(80)), np.pi * np.sin(np.deg2rad(80)), 4001)


def _refine_peak(f, w_init, step):
    """Golden-section refinement of a maximum of f near w_init."""
    a, b = w_init - step, w_init + step
    g = (np.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(40):
        if fc > fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = f(d)
    return 0.5 * (a + b)


def find_peaks(spec, K):
    """Indices of the K largest local maxima of a 1-D spectrum."""
    s = spec
    loc = np.where((s[1:-1] > s[:-2]) & (s[1:-1] >= s[2:]))[0] + 1
    if len(loc) == 0:
        return np.array([int(np.argmax(s))])
    order = loc[np.argsort(s[loc])[::-1]]
    return order[:K]


def noise_subspace(R, K):
    lam, U = eigh(R)
    return U[:, : R.shape[0] - K], lam, U

# ------------------------------------------------------- baseline methods
def music(R, K=1, grid=GRID, refine=True, return_spec=False):
    M = R.shape[0]
    En, _, _ = noise_subspace(R, K)
    A = steer(M, grid)
    den = np.sum(np.abs(En.conj().T @ A) ** 2, axis=0)
    spec = 1.0 / np.maximum(den, 1e-14)
    pk = find_peaks(spec, K)
    w = grid[pk]
    if refine:
        f = lambda x: 1.0 / max(np.sum(np.abs(En.conj().T @ steer(M, x)[:, 0]) ** 2), 1e-14)
        dw = grid[1] - grid[0]
        w = np.array([_refine_peak(f, wi, dw) for wi in w])
    if return_spec:
        return w, spec
    return w


def root_music(R, K=1):
    M = R.shape[0]
    En, _, _ = noise_subspace(R, K)
    C = En @ En.conj().T
    coeff = np.array([np.trace(C, offset=k) for k in range(M - 1, -M, -1)])
    roots = np.roots(coeff)
    roots = roots[np.abs(roots) < 1.0 + 1e-12]
    if len(roots) == 0:
        roots = np.roots(coeff)
    roots = roots[np.argsort(np.abs(np.abs(roots) - 1.0))][:K]
    # sign: a^H C a polynomial in z = e^{jw}; root z -> w = angle(z)
    return np.angle(roots)


def esprit(R, K=1):
    M = R.shape[0]
    lam, U = eigh(R)
    Us = U[:, -K:]
    Psi = lstsq(Us[:-1], Us[1:], rcond=None)[0]
    z = np.linalg.eigvals(Psi)
    return np.angle(z)


def mdl_order(R, N, Kmax=None):
    M = R.shape[0]
    lam = np.sort(np.real(np.linalg.eigvalsh(R)))[::-1]
    lam = np.maximum(lam, 1e-15)
    Kmax = M - 1 if Kmax is None else Kmax
    best, kbest = np.inf, 0
    for k in range(Kmax + 1):
        tail = lam[k:]
        g = np.exp(np.mean(np.log(tail)))
        a = np.mean(tail)
        val = -N * (M - k) * np.log(g / a) + 0.5 * k * (2 * M - k) * np.log(N)
        if val < best:
            best, kbest = val, k
    return kbest


def ls_powers(R, w, sigma2):
    """Least-squares fit R - sigma2 I = A Pi A^H; return real diag(Pi)."""
    M = R.shape[0]
    A = steer(M, w)
    Ap = pinv(A)
    Pi = Ap @ (R - sigma2 * np.eye(M)) @ Ap.conj().T
    return np.real(np.diag(Pi)), Pi


def noise_level(R, r):
    lam = np.sort(np.real(np.linalg.eigvalsh(R)))
    return float(np.mean(lam[: R.shape[0] - r]))


def mdl_music(R, N, rbar=3):
    """Classical pipeline: MDL order, MUSIC with K-hat, strongest LS power."""
    K = max(1, min(mdl_order(R, N), rbar))
    w = music(R, K)
    if len(w) == 1:
        return w[0]
    s2 = noise_level(R, K)
    p, _ = ls_powers(R, w, s2)
    return w[int(np.argmax(p))]


def fbss_cov(R, Ms):
    M = R.shape[0]
    J = np.eye(Ms)[::-1]
    nsub = M - Ms + 1
    Rf = sum(R[i:i + Ms, i:i + Ms] for i in range(nsub)) / nsub
    return 0.5 * (Rf + J @ Rf.conj() @ J)


def fbss_as(R, rbar=3, Ms=None):
    """FBSS-MUSIC with over-parameterised order + strongest-power selection
    (strong baseline using our selection rule with classical decorrelation)."""
    M = R.shape[0]
    Ms = Ms if Ms is not None else M - rbar + 1 if M - rbar + 1 > rbar else (M + 1) // 2
    Rs = fbss_cov(R, Ms)
    w = music(Rs, rbar)
    s2 = noise_level(R, rbar)
    p, _ = ls_powers(R, w, s2)
    return w[int(np.argmax(p))]


def tyler_cov(X, iters=50):
    M, N = X.shape
    S = np.eye(M, dtype=complex)
    for _ in range(iters):
        Si = np.linalg.inv(S)
        d = np.real(np.sum(X.conj() * (Si @ X), axis=0))
        S_new = (M / N) * (X / d) @ X.conj().T
        S_new = S_new * M / np.real(np.trace(S_new))
        if np.linalg.norm(S_new - S) < 1e-9:
            S = S_new
            break
        S = S_new
    return S


SBL_GRID = np.linspace(-np.pi * np.sin(np.deg2rad(80)), np.pi * np.sin(np.deg2rad(80)), 721)


def sbl(R, N, sigma2=None, grid=SBL_GRID, iters=200, refine=True):
    """Covariance-domain multi-snapshot SBL (Wipf & Rao EM), strongest atom."""
    M = R.shape[0]
    A = steer(M, grid)
    s2 = noise_level(R, 3) if sigma2 is None else sigma2
    g = np.real(np.sum(np.abs(A.conj().T @ R) * np.abs(A.conj().T), axis=1)) / M ** 2
    g = np.maximum(np.real(np.einsum('mi,mn,ni->i', A.conj(), R, A)) / M ** 2, 1e-6)
    for _ in range(iters):
        Sy = (A * g) @ A.conj().T + s2 * np.eye(M)
        Si = np.linalg.inv(Sy)
        SiA = Si @ A
        # posterior mean second moment: g^2 a^H Si R Si a ; posterior var: g - g^2 a^H Si a
        t1 = np.real(np.einsum('mi,mn,ni->i', SiA.conj(), R, SiA))
        t2 = np.real(np.sum(A.conj() * SiA, axis=0))
        g_new = g ** 2 * t1 + g - g ** 2 * t2
        g_new = np.maximum(g_new, 1e-10)
        if np.max(np.abs(g_new - g)) < 1e-8:
            g = g_new
            break
        g = g_new
    k = int(np.argmax(g))
    w = grid[k]
    if refine and 0 < k < len(grid) - 1:
        y0, y1, y2 = g[k - 1], g[k], g[k + 1]
        den = y0 - 2 * y1 + y2
        if abs(den) > 1e-15:
            w = w + 0.5 * (y0 - y2) / den * (grid[1] - grid[0])
    return w, g

# --------------------------------------------------- proposed estimator
def hankel(u, Lh):
    M = len(u)
    return np.array([u[i:i + M - Lh + 1] for i in range(Lh)])


def ase(R, rbar=3, Lh=None, return_all=False, refine=False, N=None):
    """Absorb-and-Select Estimator.

    1) EVD; noise level from the M - rbar smallest eigenvalues.
    2) Strength-weighted Hankel lifting of the rbar principal eigenvectors.
    3) Over-parameterised LS-ESPRIT on the rbar dominant left singular vectors.
    4) Atom powers by LS covariance fitting; select the strongest atom.
    5) (optional) covariance-fitting refinement of all atoms (ASE-R).
    """
    M = R.shape[0]
    Lh = Lh if Lh is not None else int(np.floor(2 * M / 3)) + 1
    lam, U = eigh(R)
    lam, U = lam[::-1], U[:, ::-1]
    s2 = float(np.mean(lam[rbar:]))
    blocks = []
    for i in range(rbar):
        wgt = np.sqrt(max(lam[i] - s2, 0.0))
        blocks.append(wgt * hankel(U[:, i], Lh))
    G = np.hstack(blocks)
    Ug, sg, _ = svd(G, full_matrices=False)
    Us = Ug[:, :rbar]
    Psi = lstsq(Us[:-1], Us[1:], rcond=None)[0]
    z = np.linalg.eigvals(Psi)
    w = clean_atoms(z, M)
    p, Pi = ls_powers(R, w, s2)
    k = int(np.argmax(p))
    if refine:
        w, p = cov_fit_refine(R, w, s2)
        k = int(np.argmax(p))
    if return_all:
        return w[k], dict(w=w, p=p, s2=s2, sv=sg, z=z)
    return w[k]


def clean_atoms(z, M, zeta=0.3, dmin_frac=0.125):
    """Remove spurious ESPRIT poles of the over-parameterised model:
    (i) poles far from the unit circle (|log|z|| > zeta) are discarded,
    (ii) poles closer than dmin = dmin_frac * 2pi/M are merged (the pole
         nearest the unit circle is kept), which keeps A well conditioned."""
    z = np.asarray(z)
    dev = np.abs(np.log(np.abs(z) + 1e-300))
    keep = dev <= zeta
    if not np.any(keep):
        keep = dev == dev.min()
    z, dev = z[keep], dev[keep]
    order = np.argsort(dev)            # most reliable poles first
    dmin = dmin_frac * 2 * np.pi / M
    out = []
    for i in order:
        wi = np.angle(z[i])
        if all(abs(np.angle(np.exp(1j * (wi - wj)))) >= dmin for wj in out):
            out.append(wi)
    return np.array(out)


def _dedup(w, tol):
    out = []
    for x in w:
        if all(abs(np.angle(np.exp(1j * (x - y)))) > tol for y in out):
            out.append(x)
    return np.array(out)


def cov_fit_refine(R, w, s2, iters=30):
    """Gauss-Newton style refinement of atom frequencies by minimising
    || R - s2 I - A(w) Pi A(w)^H ||_F with Pi = A^+ (R - s2 I) A^+H (concentrated)."""
    M = R.shape[0]
    Rt = R - s2 * np.eye(M)

    def cost(wv):
        A = steer(M, wv)
        P = A @ pinv(A)
        return np.real(np.linalg.norm(Rt - P @ Rt @ P, 'fro') ** 2)

    w = np.array(w, dtype=float)
    h = 1e-5
    for _ in range(iters):
        c0 = cost(w)
        g = np.zeros_like(w)
        for i in range(len(w)):
            e = np.zeros_like(w); e[i] = h
            g[i] = (cost(w + e) - cost(w - e)) / (2 * h)
        step = 1e-2
        improved = False
        for _ in range(20):
            wn = w - step * g / (np.linalg.norm(g) + 1e-15)
            if cost(wn) < c0:
                w, improved = wn, True
                break
            step *= 0.5
        if not improved:
            break
    p, _ = ls_powers(R, w, s2)
    return w, p


def ase_certificate(info):
    """Self-certificate: ratio of the second-strongest to strongest atom
    power (gamma) and the absorbed attack-power share (eta)."""
    p = np.sort(np.maximum(info['p'], 0))[::-1]
    gamma = p[1] / p[0] if len(p) > 1 and p[0] > 0 else 0.0
    eta = np.sum(p[1:]) / p[0] if p[0] > 0 else np.inf
    return gamma, eta

# ------------------------------------------------------------------ CRB
def crb_attack(M, N, w0, snr_db, attack):
    """Stochastic (unconditional) CRB on w0 with all attack parameters and
    sigma^2 unknown (Gaussian model, Slepian-Bangs formula).
    Parameters: w0, p, sigma2, and per attacker antenna: w_l, Re a_l, Im a_l, q_l."""
    sigma2 = 10 ** (-snr_db / 10)
    L = 0 if attack is None else len(attack['w'])

    def Rfun(th):
        w0_, p_, s2_ = th[0], th[1], th[2]
        a0 = steer(M, w0_)[:, 0]
        if L == 0:
            return p_ * np.outer(a0, a0.conj()) + s2_ * np.eye(M)
        wl = th[3:3 + L]; ar = th[3 + L:3 + 2 * L]; ai = th[3 + 2 * L:3 + 3 * L]; ql = th[3 + 3 * L:3 + 4 * L]
        A1 = steer(M, wl)
        b = a0 + A1 @ (ar + 1j * ai)
        return p_ * np.outer(b, b.conj()) + p_ * (A1 * ql) @ A1.conj().T + s2_ * np.eye(M)

    if L == 0:
        th = np.array([w0, 1.0, sigma2])
    else:
        al = np.asarray(attack.get('alpha', np.zeros(L)), dtype=complex)
        ql = np.asarray(attack.get('q', np.zeros(L)), dtype=float)
        th = np.concatenate([[w0, 1.0, sigma2], attack['w'], al.real, al.imag, ql])
    # q_l enters as p*q (relative); fine since p known-ish; all unknown anyway
    R = Rfun(th)
    Ri = np.linalg.inv(R)
    n = len(th)
    dR = []
    for i in range(n):
        h = 1e-6 * max(1.0, abs(th[i]))
        e = np.zeros(n); e[i] = h
        dR.append((Rfun(th + e) - Rfun(th - e)) / (2 * h))
    F = np.zeros((n, n))
    for i in range(n):
        Ti = Ri @ dR[i]
        for j in range(i, n):
            F[i, j] = F[j, i] = N * np.real(np.trace(Ti @ Ri @ dR[j]))
    # drop parameters that are unidentifiable / at boundary (q_l = 0 -> keep, CRB local)
    try:
        C = np.linalg.inv(F)
    except np.linalg.LinAlgError:
        C = pinv(F)
    return float(C[0, 0])


def crb_deg(M, N, theta0_deg, snr_db, attack):
    """CRB on theta0 (degrees^2) via the Jacobian dw/dtheta = pi cos(theta)."""
    w0 = deg2w(theta0_deg)
    c = crb_attack(M, N, w0, snr_db, attack)
    dwdth = np.pi * np.cos(np.deg2rad(theta0_deg)) * np.pi / 180.0
    return c / dwdth ** 2


# ---------------------------------------------- DML refinement (ASE-ML)
from scipy.optimize import minimize


def dml_cost(R, w):
    M = R.shape[0]
    A = steer(M, w)
    P = A @ pinv(A)
    return float(np.real(np.trace(R) - np.trace(P @ R)))


def dml_refine(R, w_init, bounds_halfwidth=None):
    w_init = np.asarray(w_init, dtype=float)
    f = lambda w: dml_cost(R, w)
    res = minimize(f, w_init, method='Nelder-Mead',
                   options=dict(xatol=1e-7, fatol=1e-10, maxiter=400 * len(w_init)))
    return res.x


def ase_ml(R, rbar=3, p_floor=0.02, return_all=False):
    """ASE followed by deterministic-ML refinement of the absorbed atoms.
    Atoms whose LS power is below p_floor * (strongest) are discarded before refinement."""
    _, info = ase(R, rbar, return_all=True)
    w, p, s2 = info['w'], info['p'], info['s2']
    keep = p >= p_floor * np.max(p)
    w0 = w[keep]
    if len(w0) > 1:
        w0 = dml_refine(R, w0)
    p2, _ = ls_powers(R, w0, s2)
    k = int(np.argmax(p2))
    if return_all:
        return w0[k], dict(w=w0, p=p2, s2=s2)
    return w0[k]


# ------------------------------------------ absorbed-atom GLRT and CASE
from scipy.stats import gamma as _gamma

DET_GRID = np.linspace(-np.pi * np.sin(np.deg2rad(85)), np.pi * np.sin(np.deg2rad(85)), 2001)


def residual_atom_stat(R, w1, s2=None, grid=DET_GRID):
    """Self-normalised absorbed-atom statistic
        D = g(w*) / [ (tr(P1perp R) - g(w*)) / (M - 2) ],
        g(w) = a^H P1perp R P1perp a / (a^H P1perp a),   P1 = proj onto a(w1).
    g(w*) is the power a single additional atom absorbs beyond the one-atom
    fit; the denominator is the average residual power per remaining dimension.
    D is scale invariant (CFAR with respect to the noise level)."""
    M = R.shape[0]
    a1 = steer(M, w1)[:, 0]
    P1p = np.eye(M) - np.outer(a1, a1.conj()) / M
    A = steer(M, grid)
    B = P1p @ A
    num = np.real(np.sum(B.conj() * (R @ B), axis=0))
    den = np.real(np.sum(A.conj() * B, axis=0))
    g = num / np.maximum(den, 1e-12)
    g[den < 1e-2 * M] = 0.0
    k = int(np.argmax(g))
    tr = float(np.real(np.trace(P1p @ R)))
    rest = max(tr - g[k], 1e-12) / (M - 2)
    return float(g[k] / rest), grid[k]


def glrt_threshold(M, N, pfa, table=None):
    """CFAR threshold of D under H0. Default: union bound with the
    F-distribution approximation D ~ F(2N, 2N(M-2)) over (M-1) directions."""
    from scipy.stats import f as _f
    if table is not None and (M, N, pfa) in table:
        return table[(M, N, pfa)]
    return float(_f.ppf(1 - pfa / (M - 1), 2 * N, 2 * N * (M - 2)))


def case(R, N, rbar=3, pfa=0.01, tau=None, return_all=False):
    """Certified Absorb-and-Select Estimator (CASE).
    Stage 1: one-atom estimate (MUSIC) and absorbed-atom GLRT.
    Stage 2: if an extra atom is detected, absorb-and-select (ASE).
    Output also the self-certificate (gamma = 2nd/1st atom power)."""
    M = R.shape[0]
    w1 = music(R, 1)[0]
    s2 = noise_level(R, rbar)
    D, _ = residual_atom_stat(R, w1)
    tau = glrt_threshold(M, N, pfa) if tau is None else tau
    if D <= tau:
        out, info = w1, dict(w=np.array([w1]), p=np.array([1.0]), s2=s2)
        attacked = False
    else:
        out, info = ase(R, rbar, return_all=True)
        attacked = True
    if return_all:
        g, eta = ase_certificate(info) if attacked else (0.0, 0.0)
        return out, dict(D=D, tau=tau, attacked=attacked, gamma=g, eta=eta, **info)
    return out


# ------------------------------------- Sequential Absorb-and-Select (SAS)
def _proj_perp(A):
    M = A.shape[0]
    return np.eye(M) - A @ pinv(A)


def absorbed_stat(R, A, grid=DET_GRID):
    """Generalised self-normalised absorbed-atom statistic for a current atom
    set with steering matrix A (M x k). Returns (D, w*)."""
    M, k = A.shape
    Pp = _proj_perp(A)
    B = Pp @ steer(M, grid)
    num = np.real(np.sum(B.conj() * (R @ B), axis=0))
    den = np.real(np.sum(B.conj() * B, axis=0))
    g = num / np.maximum(den, 1e-12)
    g[den < 1e-2 * M] = 0.0
    j = int(np.argmax(g))
    tr = float(np.real(np.trace(Pp @ R)))
    rest = max(tr - g[j], 1e-12) / (M - k - 1)
    return float(g[j] / rest), grid[j]


def _golden_max(f, a, b, it=40):
    gr = (np.sqrt(5) - 1) / 2
    c, d = b - gr * (b - a), a + gr * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(it):
        if fc > fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a); fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a); fd = f(d)
    return 0.5 * (a + b)


def cyclic_dml(R, w, sweeps=6, half=None):
    """RELAX-type cyclic refinement: each atom is re-optimised by a 1-D
    search of the DML criterion tr(P_A R) with the other atoms fixed."""
    M = R.shape[0]
    w = list(np.atleast_1d(w).astype(float))
    half = half if half is not None else 0.75 * 2 * np.pi / M
    for _ in range(sweeps):
        w_old = np.array(w)
        for i in range(len(w)):
            def f(x, i=i):
                ww = np.array(w); ww[i] = x
                A = steer(M, ww)
                return float(np.real(np.trace(A @ pinv(A) @ R)))
            w[i] = _golden_max(f, w[i] - half, w[i] + half)
        if np.max(np.abs(np.array(w) - w_old)) < 1e-7:
            break
    return np.array(w)


def sas(R, N, tau, rmax=4, return_all=False):
    """Sequential Absorb-and-Select.
    Absorb atoms greedily (largest residual absorbed power), re-optimise all
    atoms cyclically (DML), stop when the absorbed-atom statistic falls below
    the CFAR threshold tau; select the atom with the largest LS power."""
    M = R.shape[0]
    w = np.array([music(R, 1)[0]])
    w = cyclic_dml(R, w)
    Ds = []
    while True:
        D, wn = absorbed_stat(R, steer(M, w))
        Ds.append(D)
        if D <= tau or len(w) >= rmax:
            break
        w = cyclic_dml(R, np.append(w, wn))
    k = len(w)
    lam = np.sort(np.real(np.linalg.eigvalsh(R)))
    s2 = float(np.mean(lam[: M - k]))
    p, Pi = ls_powers(R, w, s2)
    j = int(np.argmax(p))
    if return_all:
        return w[j], dict(w=w, p=p, s2=s2, D=Ds, k=k)
    return w[j]


def dml_fit(R, w):
    M = R.shape[0]
    A = steer(M, w)
    return float(np.real(np.trace(A @ pinv(A) @ R)))


def case_est(R, N, tau, rbar=3, rmax=4, return_all=False):
    """Certified Absorb-and-Select Estimator (final form).
    (1) greedy absorption with CFAR stopping -> model order k and atoms W_g;
    (2) algebraic absorption (lifted, over-parameterised ESPRIT) -> W_a;
    (3) both refined by cyclic DML at order k, keep the better fit;
    (4) LS atom powers, select the strongest; certificate gamma = pi_(2)/pi_(1)."""
    M = R.shape[0]
    wg_final, info_g = sas(R, N, tau, rmax=rmax, return_all=True)
    k = info_g['k']
    Wg = info_g['w']
    best_w, best_fit, src = Wg, dml_fit(R, Wg), 'greedy'
    if k >= 2:
        _, info_a = ase(R, max(rbar, k), return_all=True)
        wa, pa = info_a['w'], info_a['p']
        if len(wa) >= k:
            Wa = wa[np.argsort(pa)[::-1][:k]]
            Wa = cyclic_dml(R, Wa)
            fa = dml_fit(R, Wa)
            if fa > best_fit:
                best_w, best_fit, src = Wa, fa, 'algebraic'
    lam = np.sort(np.real(np.linalg.eigvalsh(R)))
    s2 = float(np.mean(lam[: M - k]))
    p, _ = ls_powers(R, best_w, s2)
    j = int(np.argmax(p))
    ps = np.sort(np.maximum(p, 0))[::-1]
    gam = ps[1] / ps[0] if len(ps) > 1 and ps[0] > 0 else 0.0
    if return_all:
        return best_w[j], dict(w=best_w, p=p, k=k, gamma=gam, src=src, D=info_g['D'])
    return best_w[j]


# ------------------------------- model-selected absorption (CASE v2)
def _psd(P):
    P = 0.5 * (P + P.conj().T)
    lam, V = np.linalg.eigh(P)
    return (V * np.maximum(lam, 0)) @ V.conj().T


def stoch_fit(R, w, N):
    """Concentrated stochastic-likelihood fit of R = A Pi A^H + s2 I.
    Returns (penalised criterion, Pi, s2). Lower is better (MDL form)."""
    M = R.shape[0]
    A = steer(M, w)
    k = A.shape[1]
    Pp = _proj_perp(A)
    s2 = max(float(np.real(np.trace(Pp @ R))) / (M - k), 1e-12)
    Ap = pinv(A)
    Pi = _psd(Ap @ (R - s2 * np.eye(M)) @ Ap.conj().T)
    Rm = A @ Pi @ A.conj().T + s2 * np.eye(M)
    sign, logdet = np.linalg.slogdet(Rm)
    nll = N * (logdet + float(np.real(np.trace(np.linalg.solve(Rm, R)))))
    npar = k + k * k + 1
    return nll + 0.5 * npar * np.log(N), Pi, s2


def case_v2(R, N, tau, rmax=4, return_all=False):
    """CASE v2: candidate atom sets from (i) the greedy absorption path at
    every order and (ii) algebraic (lifted-ESPRIT) absorption at every order,
    each refined by cyclic DML; the model is chosen by the MDL-penalised
    stochastic likelihood; the legitimate atom is the strongest one."""
    M = R.shape[0]
    cands = []
    # greedy path
    w = cyclic_dml(R, np.array([music(R, 1)[0]]))
    cands.append(w.copy())
    for k in range(2, rmax + 1):
        D, wn = absorbed_stat(R, steer(M, w))
        if D <= tau and k > 2:
            break
        w = cyclic_dml(R, np.append(w, wn))
        cands.append(w.copy())
    # algebraic path
    _, info_a = ase(R, rmax, return_all=True)
    wa, pa = info_a['w'], info_a['p']
    order = np.argsort(pa)[::-1]
    for k in range(2, min(rmax, len(wa)) + 1):
        cands.append(cyclic_dml(R, wa[order[:k]]))
    best = None
    for c in cands:
        crit, Pi, s2 = stoch_fit(R, c, N)
        if best is None or crit < best[0]:
            best = (crit, c, Pi, s2)
    _, wsel, Pi, s2 = best
    p = np.real(np.diag(Pi))
    j = int(np.argmax(p))
    ps = np.sort(np.maximum(p, 0))[::-1]
    gam = ps[1] / ps[0] if len(ps) > 1 and ps[0] > 0 else 0.0
    if return_all:
        return wsel[j], dict(w=wsel, p=p, k=len(wsel), gamma=gam)
    return wsel[j]


def _candidates(R, N, tau, rmax=4, split=True):
    M = R.shape[0]
    bw = 2 * np.pi / M
    cands = []
    w = cyclic_dml(R, np.array([music(R, 1)[0]]))
    cands.append(w.copy())
    for k in range(2, rmax + 1):
        D, wn = absorbed_stat(R, steer(M, w))
        if D <= tau and k > 2:
            break
        w = cyclic_dml(R, np.append(w, wn))
        cands.append(w.copy())
    _, info_a = ase(R, rmax, return_all=True)
    wa, pa = info_a['w'], info_a['p']
    order = np.argsort(pa)[::-1]
    for k in range(2, min(rmax, len(wa)) + 1):
        cands.append(cyclic_dml(R, wa[order[:k]]))
    if split:
        base = [c for c in cands if len(c) <= rmax - 1]
        extra = []
        for c in base:
            for i in range(len(c)):
                for s in (0.25 * bw, 0.5 * bw):
                    cs = np.concatenate([np.delete(c, i), [c[i] - s, c[i] + s]])
                    extra.append(cyclic_dml(R, cs, sweeps=4))
        cands += extra
    return cands


def case_v3(R, N, tau, rmax=4, split=True, average=True, return_all=False):
    """CASE v3: candidate generation (greedy path, algebraic path, atom
    splitting), DML refinement, MDL-weighted evaluation; legitimate DOA by
    strongest-atom selection, optionally averaged with MDL (posterior) weights."""
    cands = _candidates(R, N, tau, rmax, split)
    crits, legit, info = [], [], []
    for c in cands:
        crit, Pi, s2 = stoch_fit(R, c, N)
        p = np.real(np.diag(Pi))
        j = int(np.argmax(p))
        crits.append(crit); legit.append(c[j]); info.append((c, p))
    crits = np.array(crits); legit = np.array(legit)
    b = int(np.argmin(crits))
    if average:
        wts = np.exp(-(crits - crits[b]))
        wts /= wts.sum()
        # average on the circle around the best estimate
        est = legit[b] + np.sum(wts * np.angle(np.exp(1j * (legit - legit[b]))))
    else:
        est = legit[b]
    if return_all:
        c, p = info[b]
        ps = np.sort(np.maximum(p, 0))[::-1]
        gam = ps[1] / ps[0] if len(ps) > 1 and ps[0] > 0 else 0.0
        return est, dict(w=c, p=p, k=len(c), gamma=gam, ncand=len(cands))
    return est


def cyclic_dml_fast(R, w, sweeps=6, half=None):
    """Same criterion as cyclic_dml (maximise tr(P_A R)) using the
    rank-one projector update  tr(P_A R) = tr(P_B R) + a^H Q a / a^H P_B^perp a,
    Q = P_B^perp R P_B^perp, B = remaining atoms. O(M^2) per evaluation."""
    M = R.shape[0]
    w = np.atleast_1d(np.asarray(w, dtype=float)).copy()
    half = half if half is not None else 0.75 * 2 * np.pi / M
    n = idx(M)
    for _ in range(sweeps):
        w_old = w.copy()
        for i in range(len(w)):
            if len(w) > 1:
                B = steer(M, np.delete(w, i))
                Pp = np.eye(M) - B @ pinv(B)
            else:
                Pp = np.eye(M, dtype=complex)
            Q = Pp @ R @ Pp

            def f(x):
                a = np.exp(1j * n * x)
                return float(np.real(a.conj() @ Q @ a) / max(np.real(a.conj() @ Pp @ a), 1e-12))
            w[i] = _golden_max(f, w[i] - half, w[i] + half)
        if np.max(np.abs(w - w_old)) < 1e-7:
            break
    return w


cyclic_dml_slow = cyclic_dml
cyclic_dml = cyclic_dml_fast


# ------------------------------------------- CASE v4 (estimated-MSE gating)
def dsteer(M, w):
    w = np.atleast_1d(np.asarray(w, dtype=float))
    n = idx(M)
    return 1j * n[:, None] * np.exp(1j * np.outer(n, w))


def crb_plugin(w, Pi, s2, M, N, j):
    """Stochastic CRB of w[j] for the model R = A(w) Pi A^H + s2 I with all
    w, all entries of the Hermitian Pi and s2 unknown (Slepian-Bangs)."""
    k = len(w)
    A = steer(M, w); D = dsteer(M, w)
    R = A @ Pi @ A.conj().T + s2 * np.eye(M)
    Ri = np.linalg.inv(R)
    dR = []
    for i in range(k):
        Di = np.zeros_like(A); Di[:, i] = D[:, i]
        dR.append(Di @ Pi @ A.conj().T + A @ Pi @ Di.conj().T)
    for a in range(k):
        for b in range(a, k):
            E = np.zeros((k, k), dtype=complex)
            if a == b:
                E[a, a] = 1.0
                dR.append(A @ E @ A.conj().T)
            else:
                E[a, b] = 1.0; E[b, a] = 1.0
                dR.append(A @ E @ A.conj().T)
                E2 = np.zeros((k, k), dtype=complex); E2[a, b] = 1j; E2[b, a] = -1j
                dR.append(A @ E2 @ A.conj().T)
    dR.append(np.eye(M, dtype=complex))
    T = [Ri @ d for d in dR]
    n = len(dR)
    F = np.empty((n, n))
    for a in range(n):
        for b in range(a, n):
            F[a, b] = F[b, a] = N * np.real(np.sum(T[a] * T[b].T))
    try:
        C = np.linalg.inv(F)
        v = C[j, j]
    except np.linalg.LinAlgError:
        v = np.inf
    return float(v) if np.isfinite(v) and v > 0 else np.inf


def _one_atom_population_estimate(Rm):
    """One-atom (MUSIC/DML-1) estimate on a model covariance: beamformer peak."""
    return music(Rm, 1)[0]


def case_v4(R, N, tau, rmax=4, split=True, return_all=False):
    M = R.shape[0]
    bw = 2 * np.pi / M
    # (1) greedy absorption with CFAR stopping -> admissible order khat
    w = cyclic_dml(R, np.array([music(R, 1)[0]]))
    path = [w.copy()]
    while len(w) < rmax:
        D, wn = absorbed_stat(R, steer(M, w))
        if D <= tau:
            break
        w = cyclic_dml(R, np.append(w, wn))
        path.append(w.copy())
    khat = len(path[-1])
    w1 = path[0][0]
    if khat == 1:
        if return_all:
            return w1, dict(k=1, gamma=0.0, w=path[0], p=np.array([1.0]), gated='one-atom')
        return w1
    cands = list(path[1:])
    _, info_a = ase(R, max(rmax, 3), return_all=True)
    wa, pa = info_a['w'], info_a['p']
    order = np.argsort(pa)[::-1]
    for k in range(2, min(khat, len(wa)) + 1):
        cands.append(cyclic_dml(R, wa[order[:k]]))
    if split:
        for c in [c for c in [path[0]] + cands if len(c) <= khat - 1]:
            for i in range(len(c)):
                for s in (0.25 * bw, 0.5 * bw):
                    cs = np.concatenate([np.delete(c, i), [c[i] - s, c[i] + s]])
                    cands.append(cyclic_dml(R, cs, sweeps=4))
    best = None
    for c in cands:
        crit, Pi, s2 = stoch_fit(R, c, N)
        if best is None or crit < best[0]:
            best = (crit, c, Pi, s2)
    _, wk, Pi, s2 = best
    p = np.real(np.diag(Pi))
    j = int(np.argmax(p))
    wk_legit = wk[j]
    # (2) estimated-MSE gating between the one-atom and the absorbed model
    A = steer(M, wk)
    Rm = A @ Pi @ A.conj().T + s2 * np.eye(M)
    bias1 = np.angle(np.exp(1j * (_one_atom_population_estimate(Rm) - wk_legit)))
    p1 = max(float(np.real(Pi[j, j])), 1e-12)
    mse1 = bias1 ** 2 + crb_plugin(np.array([w1]), np.array([[p1]]), s2, M, N, 0)
    msek = crb_plugin(wk, Pi, s2, M, N, j)
    out = wk_legit if msek < mse1 else w1
    if return_all:
        ps = np.sort(np.maximum(p, 0))[::-1]
        gam = ps[1] / ps[0] if len(ps) > 1 and ps[0] > 0 else 0.0
        return out, dict(k=len(wk), gamma=gam, w=wk, p=p, gated='absorbed' if msek < mse1 else 'one-atom',
                         mse1=mse1, msek=msek)
    return out


# --------------------------------------------- CASE v5 (merged final form)
def case_v5(R, N, tau, rmax=4, mse_gate=True, return_all=False):
    """Final CASE:
    (A) absorbed-atom GLRT on the one-atom DML fit; if no extra atom is
        detected the one-atom estimate is returned (no price in clean data);
    (B) multi-path absorption (greedy path, lifted-ESPRIT path, atom splitting),
        each candidate refined by cyclic DML;
    (C) MDL-weighted averaging of the strongest-atom estimates;
    (D) optional estimated-MSE gate against the one-atom estimate."""
    M = R.shape[0]
    w1 = cyclic_dml(R, np.array([music(R, 1)[0]]))
    D1, _ = absorbed_stat(R, steer(M, w1))
    if D1 <= tau:
        if return_all:
            return w1[0], dict(stage='one-atom', k=1, gamma=0.0, D=D1, w=w1, p=np.array([1.0]))
        return w1[0]
    cands = _candidates(R, N, tau, rmax, split=True)
    cands = [c for c in cands if len(c) >= 2] or cands
    crits, legit, fits = [], [], []
    for c in cands:
        crit, Pi, s2 = stoch_fit(R, c, N)
        p = np.real(np.diag(Pi)); j = int(np.argmax(p))
        crits.append(crit); legit.append(c[j]); fits.append((c, Pi, s2, j))
    crits = np.array(crits); legit = np.array(legit)
    b = int(np.argmin(crits))
    wts = np.exp(-(crits - crits[b])); wts /= wts.sum()
    wA = legit[b] + np.sum(wts * np.angle(np.exp(1j * (legit - legit[b]))))
    c, Pi, s2, j = fits[b]
    out, stage = wA, 'absorbed'
    if mse_gate:
        A = steer(M, c)
        Rm = A @ Pi @ A.conj().T + s2 * np.eye(M)
        bias1 = np.angle(np.exp(1j * (music(Rm, 1)[0] - c[j])))
        p1 = max(float(np.real(Pi[j, j])), 1e-12)
        mse1 = bias1 ** 2 + crb_plugin(np.array([w1[0]]), np.array([[p1]]), s2, M, N, 0)
        mseA = crb_plugin(c, Pi, s2, M, N, j)
        if mse1 < mseA:
            out, stage = w1[0], 'one-atom (gated)'
    if return_all:
        p = np.real(np.diag(Pi))
        ps = np.sort(np.maximum(p, 0))[::-1]
        gam = ps[1] / ps[0] if len(ps) > 1 and ps[0] > 0 else 0.0
        return out, dict(stage=stage, k=len(c), gamma=gam, D=D1, w=c, p=p)
    return out


# ------------------------------------------------ IAA baseline (Yardibi et al., TAES 2010)
IAA_GRID = np.linspace(-np.pi * np.sin(np.deg2rad(85)), np.pi * np.sin(np.deg2rad(85)), 2401)
def iaa(X, iters=15, grid=IAA_GRID, return_spec=False):
    """Multi-snapshot IAA-APES; legitimate DOA = strongest peak (same selection
    rule as the proposed method), refined by parabolic interpolation."""
    M, N = X.shape
    A = steer(M, grid)
    Rh = X @ X.conj().T / N
    P = np.real(np.sum(A.conj() * (Rh @ A), axis=0)) / M ** 2     # beamformer init
    for _ in range(iters):
        Rm = (A * P) @ A.conj().T + 1e-9 * np.trace(Rh).real / M * np.eye(M)
        Ri = np.linalg.inv(Rm)
        RiA = Ri @ A
        den = np.real(np.sum(A.conj() * RiA, axis=0))
        num = np.mean(np.abs(RiA.conj().T @ X) ** 2, axis=1)
        P = num / den ** 2
    k = int(np.argmax(P))
    if 0 < k < len(grid) - 1:
        y0, y1, y2 = np.log(P[k - 1:k + 2] + 1e-30)
        d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) if (y0 - 2 * y1 + y2) != 0 else 0.0
        w = grid[k] + np.clip(d, -1, 1) * (grid[1] - grid[0])
    else:
        w = grid[k]
    return (w, P) if return_spec else w
