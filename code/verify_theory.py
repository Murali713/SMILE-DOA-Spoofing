"""Numerical verification of every analytical result in the paper.
Run:  python3 verify_theory.py      (about one minute; prints PASS/FAIL per check)"""
import numpy as np
from core import steer, deg2w, true_cov, music, esprit, ase, crb_deg
from il import V1, VK

M = 16
w0 = deg2w(10.0)
bw = 2 * np.pi / M
ok_all = True


def F(x, m):                     # Dirichlet kernel D_M(x) of the paper
    x = np.asarray(x, float); s = np.sin(x / 2)
    return np.where(np.abs(s) < 1e-14, m, np.sin(m * x / 2) / np.where(np.abs(s) < 1e-14, 1, s))


def dF(x, m, h=1e-7):
    return (F(x + h, m) - F(x - h, m)) / (2 * h)


def report(name, ok, detail):
    global ok_all
    ok_all &= bool(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def coh(d, a):
    return dict(w=np.array([w0 + d]), alpha=np.array([a]), q=np.array([0.]))


# Theorem 1: ESPRIT exact bias, any complex replay gain, any offset
err = 0.0
for a in [0.05, 0.3, 0.3j, 0.4 + 0.6j, -0.7]:
    for d in [0.1, 0.3, 0.6, 1.5, 2.7]:
        num = esprit(true_cov(M, w0, 10.0, coh(d, a)), 1)[0] - w0
        th = np.angle((M - 1) * (1 + abs(a) ** 2 * np.exp(1j * d)) + 2 * np.real(a) * np.exp(1j * d / 2) * F(d, M - 1))
        err = max(err, abs(np.angle(np.exp(1j * (num - th)))))
report('Theorem 1 (ESPRIT exact)', err < 1e-10, f'max |numeric - closed form| = {err:.1e} rad')

# Theorem 2: MUSIC first-order bias; relative error must vanish linearly as alpha -> 0
rel = []
for a in [1e-1, 1e-2, 1e-3]:
    e = []
    for d in [0.2, 4.163 / M, 0.5, 1.2]:
        num = music(true_cov(M, w0, 10.0, coh(d, a)), 1)[0] - w0
        th = -12 * a * dF(d, M) / (M * (M ** 2 - 1))
        e.append(abs(num - th) / abs(th))
    rel.append(max(e))
report('Theorem 2 (MUSIC first order)', rel[-1] < 1e-2 and rel[-1] < rel[0],
       'max relative error at |alpha| = 1e-1, 1e-2, 1e-3: ' + ', '.join(f'{r:.1e}' for r in rel))

# Corollary 1: worst-case constant beta_M and its limit 2.617
x = np.linspace(1e-4, 1.5 * 2 * np.pi / M, 200001)
cM = 12 * np.max(np.abs(dF(x, M))) / (M ** 2 - 1)
xL = np.linspace(1e-5, 1.5 * 2 * np.pi / 1024, 200001)
cL = 12 * np.max(np.abs(dF(xL, 1024))) / (1024 ** 2 - 1)
report('Corollary 1 (beta_M)', abs(cM - 2.628) < 2e-3 and abs(cL - 2.617) < 2e-3, f'beta_16 = {cM:.4f}, beta_1024 = {cL:.4f}')

# Proposition 1: incoherent spoofer, bias linear in rho (log-log slope 1) versus 1/2 for coherent
rr = 10 ** (np.arange(-40, -19, 5) / 10)
bi = [abs(music(true_cov(M, w0, 10.0, dict(w=np.array([w0 + 0.3]), alpha=np.array([0.]), q=np.array([r]))), 1)[0] - w0) for r in rr]
bc = [abs(music(true_cov(M, w0, 10.0, coh(0.3, np.sqrt(r))), 1)[0] - w0) for r in rr]
si = np.polyfit(np.log(rr), np.log(bi), 1)[0]; sc = np.polyfit(np.log(rr), np.log(bc), 1)[0]
report('Proposition 1 (incoherent slope)', abs(si - 1) < 0.02 and abs(sc - 0.5) < 0.02, f'slope incoherent = {si:.3f}, coherent = {sc:.3f}')

# Proposition 1: worst-case incoherent constant max_delta 12 M |D_M D_M'| / (M^2 (M^2 - 1)): 1.625 (M = 16), 1.62 (large M)
xi = np.linspace(1e-4, 3 * 2 * np.pi / M, 200001)
kM = np.max(12 * M * np.abs(F(xi, M) * dF(xi, M))) / (M ** 2 * (M ** 2 - 1))
xiL = np.linspace(1e-5, 3 * 2 * np.pi / 1024, 200001)
kL = np.max(12 * 1024 * np.abs(F(xiL, 1024) * dF(xiL, 1024))) / (1024 ** 2 * (1024 ** 2 - 1))
report('Proposition 1 (incoherent constant)', abs(kM - 1.625) < 2e-3 and abs(kL - 1.62) < 2e-3, f'k_16 = {kM:.4f}, k_1024 = {kL:.4f}')

# Theorem 3: swap converse -- the swapped scenario gives the identical covariance
rng = np.random.default_rng(0)
p, s2 = 1.0, 0.1
a1, a2 = 1.1 * np.exp(0.7j), 0.4j
Q = np.array([[0.3, 0.05 + 0.02j], [0.05 - 0.02j, 0.2]])
A = steer(M, np.array([w0, w0 + 0.3, w0 - 0.5]))
alpha = np.array([a1, a2])
P = p * np.block([[np.ones((1, 1)), alpha.conj()[None, :]], [alpha[:, None], np.outer(alpha, alpha.conj()) + Q]])
RA = A @ P @ A.conj().T + s2 * np.eye(M)
# swapped: legitimate = atom 1, power p' = P11; others re-expressed through the joint covariance
order = [1, 0, 2]
PB = P[np.ix_(order, order)]
RB = A[:, order] @ PB @ A[:, order].conj().T + s2 * np.eye(M)
pB = PB[0, 0].real; alphaB = PB[1:, 0] / pB; QB = (PB[1:, 1:] - pB * np.outer(alphaB, alphaB.conj())) / pB
psd = np.linalg.eigvalsh((QB + QB.conj().T) / 2).min() > -1e-12
report('Theorem 3 (swap converse)', np.linalg.norm(RA - RB) < 1e-12 and psd,
       f'||R_A - R_B|| = {np.linalg.norm(RA - RB):.1e}; swapped Q is PSD: {psd}; ratios after swap = {np.round(np.real(np.diag(PB))[1:] / pB, 3)}')

# Theorem 4: lifted ESPRIT recovers the atoms exactly; legitimate = strongest atom
errs = []
for att in [coh(0.1, 0.9), dict(w=np.array([w0 + 0.3, w0 - 0.25]), alpha=np.array([0.6, 0.5j]), q=np.array([0.1, 0.0]))]:
    R = true_cov(M, w0, 10.0, att)
    _, info = ase(R, rbar=len(att['w']) + 1, return_all=True)
    errs.append(abs(info['w'][int(np.argmax(info['p']))] - w0))
report('Theorem 4 (identifiability, exact recovery)', max(errs) < 1e-9, f'errors = {[f"{e:.1e}" for e in errs]} rad')

# Lemma 2: concentrated SML equals the minimized negative log-likelihood
X = (rng.standard_normal((M, 400)) + 1j * rng.standard_normal((M, 400))) / np.sqrt(2)
Rh = X @ X.conj().T / 400 + true_cov(M, w0, 10.0, coh(0.4, 0.5))
W = np.array([[w0, w0 + 0.4]])
Vv = VK(Rh, W)[0][0]
A2 = steer(M, W[0]); s2h = np.real(np.trace(Rh - A2 @ np.linalg.pinv(A2) @ Rh)) / (M - 2)
Pih = np.linalg.pinv(A2) @ (Rh - s2h * np.eye(M)) @ np.linalg.pinv(A2).conj().T
Rm = A2 @ Pih @ A2.conj().T + s2h * np.eye(M)
nll = np.linalg.slogdet(Rm)[1] + np.real(np.trace(np.linalg.solve(Rm, Rh)))
report('Lemma 2 (concentrated SML)', abs(nll - (Vv + M)) < 1e-9, f'|NLL - (V + M)| = {abs(nll - (Vv + M)):.1e}')

# Proposition 2: price of distrust independent of rho
c0 = np.sqrt(crb_deg(M, 200, 10.0, 10.0, None))
ratios = [np.sqrt(crb_deg(M, 200, 10.0, 10.0, coh(4.163 / M, 10 ** (db / 20)))) / c0 for db in (-40, -20, -3)]
report('Proposition 2 (price of distrust)', max(ratios) - min(ratios) < 0.01 * min(ratios),
       f'CRB_att/CRB_clean at rho = -40, -20, -3 dB: {np.round(ratios, 3)}')

# Lemma 3: forward-backward invariance with the centred steering vector
Jx = np.eye(M)[::-1]
w = np.array([w0, w0 + 0.3, w0 - 0.5])
Af = steer(M, w)
Pc = np.array([[1.0, 0.3 - 0.4j, 0.1j], [0.3 + 0.4j, 0.6, 0.05], [-0.1j, 0.05, 0.3]])
Rc = Af @ Pc @ Af.conj().T + 0.1 * np.eye(M)
Rfb = 0.5 * (Rc + Jx @ Rc.conj() @ Jx)
Rre = Af @ np.real(Pc) @ Af.conj().T + 0.1 * np.eye(M)
report('Lemma 3 (forward-backward invariance)', np.linalg.norm(Rfb - Rre) < 1e-12 and np.linalg.norm(Jx @ Af.conj() - Af) < 1e-12,
       f'||R_fb - A Re(P) A^H - s2 I|| = {np.linalg.norm(Rfb - Rre):.1e}')

# Eq. (vc): influence-function (sandwich) variances and correlation used by the fusion weight.
# Quadrature replay at 1 beamwidth, -10 dB: after FB the coupling looks uncorrelated, so the
# raw-covariance sandwich is required.  Predicted vs Monte Carlo over 300 trials.
from il import fb_cov, unc_ml, fusion_weight, _bartlett_peak
from core import simulate, scm
rng = np.random.default_rng(7); Mv, Nv = 16, 200; wv = np.pi * np.sin(np.deg2rad(10.0))
atv = dict(w=np.array([wv + 2 * np.pi / Mv]), alpha=np.array([10 ** (-0.5) * 1j]), q=np.array([0.0]))
E1, EA, PR = [], [], []
for t in range(300):
    X, _ = simulate(Mv, Nv, wv, 10.0, atv, rng); R0 = scm(X); Rf = fb_cov(R0)
    w1 = _bartlett_peak(Rf, wv)
    wu, pu, su = unc_ml(Rf, np.array([w1, wv + 2 * np.pi / Mv]))
    j = int(np.argmax(pu)); lam, q = fusion_weight(w1, wu, np.diag(pu).astype(complex), su, Mv, Nv, j, R0, diag=True)
    E1.append(w1 - wv); EA.append(wu[j] - wv); PR.append([q['v1'], q['va'], q['c']])
E1, EA, PR = np.array(E1), np.array(EA), np.array(PR)
sd1p, sdap = np.sqrt(PR[:, 0].mean()), np.sqrt(PR[:, 1].mean()); corp = np.mean(PR[:, 2] / np.sqrt(PR[:, 0] * PR[:, 1]))
sd1e, sdae, core_ = E1.std(), EA.std(), np.corrcoef(E1, EA)[0, 1]
okv = abs(sd1p / sd1e - 1) < 0.1 and abs(sdap / sdae - 1) < 0.1 and abs(corp - core_) < 0.1
report('Eq. (vc) (influence-function fusion statistics)', okv,
       f'sd(w1) pred/MC {sd1p:.2e}/{sd1e:.2e}, sd(w_abs) {sdap:.2e}/{sdae:.2e}, corr {corp:.2f}/{core_:.2f}')

print('\nALL CHECKS PASSED' if ok_all else '\nSOME CHECKS FAILED')
