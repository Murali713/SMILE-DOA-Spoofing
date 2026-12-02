"""Two-point (Le Cam) minimax lower bound for an unresolvable coherent spoofer.
Scenario A: source w0, spoofer w0+d, gain a.  Scenario B: source w0+D, spoofer
w0+D+d2, gain a2 (searched to make B nearly indistinguishable from A).
For any estimator: max_i E|w_hat - w_i|^2 >= (D/2)^2 (1 - TV)/2, TV <= sqrt(N KL/2)."""
import numpy as np
from scipy.optimize import minimize
from core import true_cov, deg2w, w2deg
M, N, snr, th0 = 16, 200, 10.0, 10.0
w0 = deg2w(th0); bw = 2 * np.pi / M
def kl(RA, RB):
    S = np.linalg.solve(RB, RA)
    return float(np.real(np.trace(S)) - M - np.linalg.slogdet(S)[1])
def att(w, a): return dict(w=np.array([w]), alpha=np.array([a]), q=np.array([0.]))
def bound(r_bw, db, psi=0.0):
    a = 10 ** (db / 20) * np.exp(1j * psi); d = r_bw * bw
    RA = true_cov(M, w0, snr, att(w0 + d, a))
    best = (0.0, None)
    for D in np.linspace(0.002, 3 * abs(a) * d, 60):
        def f(z):
            a2 = z[0] + 1j * z[1]; d2 = z[2]
            if abs(a2) >= 1: return 1e6
            RB = true_cov(M, w0 + D, snr, att(w0 + D + d2, a2))
            return N * kl(RA, RB)
        z0 = [np.real(a), np.imag(a), -d]
        r = minimize(f, z0, method='Nelder-Mead', options=dict(xatol=1e-6, fatol=1e-6, maxiter=800))
        tv = min(1.0, np.sqrt(r.fun / 2))
        # convert the separation to degrees (theta) around th0
        Ddeg = abs(w2deg(w0 + D) - th0)
        b = (Ddeg / 2) * np.sqrt(max(0.0, (1 - tv) / 2))
        if b > best[0]: best = (b, (Ddeg, r.fun, r.x))
    return best
if __name__ == '__main__':
    import json, sys
    from paths import RES
    if len(sys.argv) > 1 and sys.argv[1] == 'adapt':
        b, info = bound(0.25, -10, 0.0)
        json.dump(dict(r_bw=0.25, rho_db=-10, psi=0.0, bound_deg=b, separation_deg=info[0], NKL=info[1]),
                  open(f'{RES}/lecam.json', 'w'), indent=1)
        print(f'Le Cam RMSE bound (0.25 bw, -10 dB, psi=0): {b:.3f} deg'); sys.exit()
    for (r, db, psi) in [(0.25, -10, 0.0), (0.25, -10, np.pi / 4), (0.15, -6, 0.0), (0.25, -6, 0.0)]:
        b, info = bound(r, db, psi)
        print(f'offset {r} bw, rho {db} dB, psi {psi:.2f}: Le Cam RMSE bound >= {b:.3f} deg  (separation {info[0]:.3f} deg, N*KL {info[1]:.3f})', flush=True)
