"""Recent coherent-source baselines, implemented on the same protocol as SMILE.
All use the converse-optimal 'strongest atom' selection (AS) on top of the
published decorrelation / estimation step."""
import numpy as np, cvxpy as cp, warnings
from core import music, root_music, steer, ls_powers, noise_level, fbss_cov, mdl_order

# ---------------------------------------------------------------- Pavel, Zhang, Sun (2026)
def pavel_Ms(M):
    """1-D reduction of the FBSS design of Pavel et al.: maximize the number of
    resolvable coherent sources min(Ms-1, 2L), L = M-Ms+1."""
    best = max(range(2, M), key=lambda m: (min(m - 1, 2 * (M - m + 1)), m))
    return best

def fbss_pavel(R, rbar=3):
    M = R.shape[0]; Ms = pavel_Ms(M)
    Rs = fbss_cov(R, Ms)
    w = music(Rs, rbar)
    p, _ = ls_powers(R, w, noise_level(R, rbar))
    return w[int(np.argmax(p))]

# ---------------------------------------------------------------- Hoang & Lee (2022): FTMR
def ftmr_cov(R):
    """Full-row Toeplitz matrices reconstruction: a Toeplitz matrix T_i is built
    from each column/row i of R and R_FTMR = (1/M) sum_i T_i T_i^H."""
    M = R.shape[0]; L = (M + 1) // 2; c = L - 1
    idx = c + np.arange(L)[:, None] - np.arange(L)[None, :]
    Rf = np.zeros((L, L), complex)
    for i in range(M):
        T = R[idx, i]
        Rf += T @ T.conj().T
    return Rf / M

def ftmr_as(R, rbar=3):
    Rf = ftmr_cov(R)
    w = music(Rf, rbar)
    p, _ = ls_powers(R, w, noise_level(R, rbar))
    return w[int(np.argmax(p))]

# ---------------------------------------------------------------- Pote & Rao (2023): StructCovMLE
_SC = {}
def _sc_problem(M):
    if M in _SC: return _SC[M]
    W = cp.Parameter((M, M), hermitian=True)
    S = cp.Parameter((M, M), complex=True)          # R^{1/2}
    T = cp.Variable((M, M), hermitian=True)
    X = cp.Variable((M, M), hermitian=True)
    cons = [cp.bmat([[X, S.H], [S, T]]) >> 0]
    cons += [T[i, j] == T[i + 1, j + 1] for i in range(M - 1) for j in range(M - 1)]
    prob = cp.Problem(cp.Minimize(cp.real(cp.trace(W @ T)) + cp.real(cp.trace(X))), cons)
    _SC[M] = (prob, W, S, T); return _SC[M]

def structcov_T(R, iters=5):
    """Majorization-minimization for min log det T + tr(T^{-1} R) over PSD
    Toeplitz T (stochastic ML with structured covariance); each step is the SDP
    min tr(T_k^{-1} T) + tr(R^{1/2} T^{-1} R^{1/2})."""
    M = R.shape[0]
    lam, U = np.linalg.eigh(R)
    Sh = U @ np.diag(np.sqrt(np.maximum(lam, 0))) @ U.conj().T
    prob, W, S, T = _sc_problem(M)
    S.value = Sh
    Tk = np.eye(M) * np.real(np.trace(R)) / M
    for _ in range(iters):
        Wk = np.linalg.inv(Tk); W.value = (Wk + Wk.conj().T) / 2
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            prob.solve(solver=cp.SCS, eps=1e-5, max_iters=5000, warm_start=True)
        Tk = (T.value + T.value.conj().T) / 2 + 1e-9 * np.eye(M)
    return Tk

def structcov_as(R, iters=5, N=200):
    M = R.shape[0]
    T = structcov_T(R, iters)
    ev = np.linalg.eigvalsh(T)
    Ts = T - ev[0] * np.eye(M)
    r = max(1, min(mdl_order(T, N), 3))        # MDL order on the structured estimate, at most 3 atoms
    ws = np.atleast_1d(root_music(T, r))
    A = steer(M, ws); Ap = np.linalg.pinv(A)
    P = np.real(np.diag(Ap @ Ts @ Ap.conj().T))
    return ws[int(np.argmax(P))]
