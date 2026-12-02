import numpy as np, cvxpy as cp
from core import steer, root_music

_CACHE = {}
def _problem(M):
    if M in _CACHE:
        return _CACHE[M]
    Yp = cp.Parameter((M, M), complex=True)
    tau = cp.Parameter(nonneg=True)
    T = cp.Variable((M, M), hermitian=True)
    W = cp.Variable((M, M), hermitian=True)
    Z = cp.Variable((M, M), complex=True)
    cons = [cp.bmat([[W, Z.H], [Z, T]]) >> 0]
    cons += [T[i, j] == T[i + 1, j + 1] for i in range(M - 1) for j in range(M - 1)]
    obj = 0.5 * cp.sum_squares(Yp - Z) + tau * 0.5 * (cp.real(cp.trace(W)) + cp.real(cp.trace(T)) / M)
    prob = cp.Problem(cp.Minimize(obj), cons)
    _CACHE[M] = (prob, Yp, tau, T)
    return _CACHE[M]

def anm_as(X, eta=1.0, return_all=False):
    """Gridless MMV atomic-norm denoising (Yang & Xie, 2016) on the
    dimension-reduced data Y = R^{1/2}; frequencies by Vandermonde
    decomposition of the Toeplitz matrix T(u); strongest atom selected."""
    M, N = X.shape
    R = X @ X.conj().T / N
    lam, U = np.linalg.eigh(R)
    s2 = float(np.mean(lam[:M // 2]))
    prob, Yp, tau, T = _problem(M)
    Yp.value = U @ np.diag(np.sqrt(np.maximum(lam, 0))) @ U.conj().T
    tau.value = eta * np.sqrt(s2) * np.sqrt(M * np.log(M))
    prob.solve(solver=cp.SCS, eps=1e-5, max_iters=4000, warm_start=True)
    Tv = T.value
    ev = np.linalg.eigvalsh(Tv)
    r = int(np.sum(ev > 1e-3 * ev[-1])); r = max(1, min(r, M - 1))
    ws = np.atleast_1d(root_music(Tv, r))
    A = steer(M, ws); Ap = np.linalg.pinv(A)
    P = np.real(np.diag(Ap @ Tv @ Ap.conj().T))
    w = ws[int(np.argmax(P))]
    return (w, dict(w=ws, p=P, r=r)) if return_all else w
