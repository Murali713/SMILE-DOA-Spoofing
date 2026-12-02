"""Attack phase diagram over (offset delta, spoofer-to-signal ratio rho), coherent replay
psi = 0, M = 16, N = 200, SNR = 10 dB, theta0 = 10 deg (exact covariances, no Monte Carlo).
  harm   = |MUSIC bias| / sqrt(CRB_clean)           (any clean-efficient estimator, Thm. 3)
  detect = N * min_w KL(R || best one-source fit)   (expected log-likelihood ratio, BIC boundary ln N)
  dist   = sqrt(CRB_att / CRB_clean)                (price of distrust, Prop. 2)
Writes results/phase.npz."""
import numpy as np
from core import true_cov, music, crb_deg, deg2w, w2deg, steer
from paths import RES
M, N, SNR, TH0 = 16, 200, 10.0, 10.0
w0 = deg2w(TH0); bw = 2 * np.pi / M
D = np.linspace(0.08, 3.0, 74); RDB = np.linspace(-45, 5, 51)
G = np.linspace(-np.pi * 0.98, np.pi * 0.98, 4096); A = steer(M, G)
def kl_min(R):
    f = np.real(np.sum(A.conj() * (R @ A), 0))            # a^H R a,  |a|^2 = M
    s2 = (np.real(np.trace(R)) - f / M) / (M - 1)
    V = (M - 1) * np.log(np.maximum(s2, 1e-12)) + np.log(f / M)
    return float(V.min() - np.linalg.slogdet(R)[1])
c0 = np.sqrt(crb_deg(M, N, TH0, SNR, None))
H = np.zeros((len(RDB), len(D))); KL = np.zeros_like(H); DI = np.zeros_like(H)
for i, r in enumerate(RDB):
    for j, d in enumerate(D):
        att = dict(w=np.array([w0 + d * bw]), alpha=np.array([10 ** (r / 20)]), q=np.array([0.]))
        R = true_cov(M, w0, SNR, att)
        H[i, j] = abs(w2deg(music(R, 1)[0]) - TH0) / c0
        KL[i, j] = N * kl_min(R)
        try: DI[i, j] = np.sqrt(crb_deg(M, N, TH0, SNR, att)) / c0
        except Exception: DI[i, j] = np.nan
    print(f'rho {r:.0f} dB done', flush=True)
np.savez(f'{RES}/phase.npz', D=D, RDB=RDB, H=H, KL=KL, DI=DI, c0=c0, N=N)
