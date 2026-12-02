"""Fig.: attack phase diagram (two-column, 1 x 2) over the (offset, power) plane.
(a) where a spoofer is harmless, stealthy (harmful but undetectable), detectable, or
    unidentifiable; markers: SMILE's empirical detection rate on the experiment grid.
(b) trust versus distrust: oracle log-ratio of the MSE of the trusting (one-source,
    efficient) estimate, bias^2 + CRB_clean, to that of the distrusting one, CRB_att;
    markers: SMILE's empirical mean fusion weight lambda (1 = trust, 0 = distrust)."""
import numpy as np
from matplotlib.colors import ListedColormap, TwoSlopeNorm, Normalize
from matplotlib.patches import Patch
from figstyle import *
from paths import RES, FIGS
z = np.load(f'{RES}/phase.npz'); D, RDB, H, KL, DI, N = z['D'], z['RDB'], z['H'], z['KL'], z['DI'], int(z['N'])
lnN = np.log(N); DS = 4.163 / 16 / (2 * np.pi / 16)
def emp(ex, key):
    s = np.load(f'{RES}/smile__{ex}__{key}.npz'); return float(np.mean(s['P_attack'] > 0.5)), float(np.mean(s['lam']))
pts = []   # (delta_bw, rho_dB, detection rate, mean lambda)
for r in ['-40', '-35', '-30', '-25', '-20', '-15', '-10', '-6', '-3', '-1']:
    pts.append((DS, float(r)) + emp('rho', r))
for d in ['0.15', '0.25', '0.35', '0.5', '0.8', '1.0', '1.25', '1.5', '2.0', '2.5', '3.0']:
    pts.append((float(d), -6.0) + emp('delta', d))
for d in ['0.25', '0.5', '1.0', '1.5', '2.5']:
    pts.append((float(d), -10.0) + emp('adapt', f'{d}_0.000'))
pts = np.array(pts)
fig, ax = plt.subplots(1, 2, figsize=(W2, 2.7), layout="constrained")
# ------------------------------------------------------------------ (a) phase diagram
a = ax[0]
reg = np.where(RDB[:, None] >= 0, 3, np.where(H < 1, 0, np.where(KL < lnN, 1, 2)))
cm = ListedColormap(['#c5e5b8', '#f4b6ab', '#c9bdf2', '#b9dcf5'])
a.pcolormesh(D, RDB, reg, cmap=cm, vmin=-0.5, vmax=3.5, shading='nearest', rasterized=True)
cs = a.contour(D, RDB, H, levels=[3, 10, 30, 100], colors='#3b2a86', linewidths=1.1, linestyles=':')
a.contour(D, RDB, KL, levels=[lnN], colors='k', linewidths=2.2, linestyles='--')
a.contour(D, RDB, H, levels=[1], colors='#1b5e20', linewidths=2.2)
a.axhline(0, color='k', lw=2.0)
from matplotlib.colors import LinearSegmentedColormap
detcm = LinearSegmentedColormap.from_list('det', ['#fffde7', '#fbc02d', '#e65100', '#4a0000'])
sc = a.scatter(pts[:, 0], pts[:, 1], c=pts[:, 2], cmap=detcm, vmin=0, vmax=1, s=40, edgecolors='k', linewidths=1.2, zorder=5)
a.text(2.95, 2.3, 'unidentifiable ($\\rho\\geq1$)', ha='right', va='center')
a.text(2.95, -20, 'detectable,\nharmful', ha='right', va='center', color='#1a0b52')
a.text(0.42, -43.3, 'stealthy', ha='center', va='center', color='#9b1c1c')
a.text(2.95, -43.2, 'harmless', ha='right', va='center', color='#1b5e20')
a.set_xlim(D[0], D[-1]); a.set_ylim(RDB[0], RDB[-1])
a.set_xlabel(r'spoofer offset $\delta$ / beamwidth'); a.set_ylabel(r'spoofer-to-signal ratio $\rho$ (dB)')
a.set_title(r'(a) attack phases, $M=16$, $N=200$')
cb = fig.colorbar(sc, ax=a, location='right', pad=0.01, aspect=25, shrink=0.85); cb.set_label('SMILE detection rate'); cb.set_ticks([0, 0.5, 1])
# ------------------------------------------------------------------ (b) trust versus distrust
b = ax[1]
T = np.log10((H ** 2 + 1) / DI ** 2)            # > 0: distrusting (absorbing) estimate has lower MSE
T = np.where(RDB[:, None] >= 0, np.nan, T)
nm = TwoSlopeNorm(vmin=-1.5, vcenter=0, vmax=2.5); cmap = plt.get_cmap('PuOr_r')
im = b.pcolormesh(D, RDB, np.clip(T, -1.5, 2.5), cmap=cmap, norm=nm, shading='nearest', rasterized=True)
b.contour(D, RDB, np.nan_to_num(T, nan=-9), levels=[0], colors='k', linewidths=2.2)
b.contour(D, RDB, KL, levels=[lnN], colors='k', linewidths=2.2, linestyles='--')
b.axhline(0, color='k', lw=2.0); b.fill_between([D[0], D[-1]], 0, RDB[-1], color='#b9dcf5', zorder=1)
# markers: SMILE's mean fusion weight, drawn on the same colour scale (lambda=1 trust end, 0 distrust end)
mc = cmap(nm(-1.5 + (1 - pts[:, 3]) * 4.0))
b.scatter(pts[:, 0], pts[:, 1], c=mc, s=40, edgecolors='k', linewidths=1.2, zorder=5)
b.text(0.33, -38, 'trust', ha='center', va='center', color='white', rotation=90)
b.text(2.0, -24, 'distrust\n(absorb)', ha='center', va='center', color='black')
b.set_xlim(D[0], D[-1]); b.set_ylim(RDB[0], RDB[-1])
b.set_xlabel(r'spoofer offset $\delta$ / beamwidth'); b.set_ylabel(r'$\rho$ (dB)')
b.set_title('(b) oracle: trust or distrust')
cb = fig.colorbar(im, ax=b, location='right', pad=0.01, aspect=25, shrink=0.85)
cb.set_label('log10 (MSE trust / MSE absorb)'); cb.set_ticks([-1, 0, 1, 2])
save(fig, f'{FIGS}/fig_phase')
j = np.argmin(abs(D - DS)); i = np.where(KL[:, j] >= lnN)[0][0]
print('BIC detectability boundary at delta*:', RDB[i], 'dB;  trust/distrust boundary at delta*:', RDB[np.where(T[:, j] > 0)[0][0]], 'dB')
