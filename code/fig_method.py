"""Fig. 1: SMILE on one real trial (two-column).  Every block shows the actual quantity that
SMILE computes for this trial (coherent spoofer, rho = -6 dB, delta = delta*, M = 16, N = 200),
grouped into (a) threat and data, (b) absorption and integration, (c) tests, fusion and output,
(d) where the trial sits in the attack phase diagram and how SMILE scales."""
import numpy as np, warnings
warnings.filterwarnings('ignore')
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap
from figstyle import *
from paths import RES, FIGS
from core import *
from il import il_fast, GRID1, GRID2, fb_cov, smile_parts, smile_combine, fusion_weight
from baselines2 import ftmr_as
from rio import load
# ------------------------------------------------------------------ the trial
M = 16; N = 200; th0 = 10.; w0 = deg2w(th0); dstar = 4.163 / M
att = dict(w=np.array([w0 + dstar]), alpha=np.array([10 ** (-6 / 20)]), q=np.array([0.]))
rng = np.random.default_rng(11); X, _ = simulate(M, N, w0, 10., att, rng); R = scm(X); Rf = fb_cov(R)
th_s = w2deg(att['w'][0])
w1 = cyclic_dml(R, np.array([music(R, 1)[0]]))[0]
_, spec = music(R, 1, return_spec=True); spec = np.asarray(spec)
c1, _, _ = stoch_fit(Rf, np.array([w1]), N)
e2, _, i2 = il_fast(Rf, N, [w1], GRID1, win=0.6, sweeps=1, it=24); c2, _, _ = stoch_fit(Rf, i2['map'], N)
e3, _, i3 = il_fast(Rf, N, list(i2['map']), GRID2, win=0.3, sweeps=2, it=18); c3, _, _ = stoch_fit(Rf, i3['map'], N)
P_ = smile_parts(R, N); out, info = smile_combine(P_); K = len(P_['wm'])
_, q = fusion_weight(P_['w1'], P_['wm'], P_['Pim'], P_['s2m'], M, N, 0, P_['R0'], False)
xt = q['b1'] / np.sqrt(q['va'] - q['c']); r1 = (q['v1'] - q['c']) / (q['va'] - q['c'])
err = {'MUSIC': w2deg(music(R, 1)[0]) - th0, 'FTMR-AS': w2deg(ftmr_as(R)) - th0, 'SMILE': w2deg(out) - th0}
crb_att = np.sqrt(crb_deg(M, N, th0, 10., att))
# ------------------------------------------------------------------ canvas (inches)
FW, FH = W2, 4.8
fig = plt.figure(figsize=(FW, FH))
def AX(x, y, w, h): return fig.add_axes([x / FW, y / FH, w / FW, h / FH])
def region(x0, y0, x1, y1, fc, label, right=False):
    fig.add_artist(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle='round,pad=0,rounding_size=0.08',
                                  transform=fig.dpi_scale_trans, fc=fc, ec='#0b1a33', lw=1.6, ls=(0, (4, 2.5)), zorder=0))
    fig.text((x1 - 0.1) / FW if right else (x0 + 0.1) / FW, (y1 - 0.2) / FH, label, fontweight='bold',
             ha='right' if right else 'left', va='center')
def arrow(pts, lw=1.6, color='#111111'):
    for (xa, ya), (xb, yb) in zip(pts[:-2], pts[1:-1]):
        fig.add_artist(Line2D([xa / FW, xb / FW], [ya / FH, yb / FH], transform=fig.transFigure, color=color, lw=lw))
    (xa, ya), (xb, yb) = pts[-2], pts[-1]
    fig.add_artist(FancyArrowPatch((xa, ya), (xb, yb), transform=fig.dpi_scale_trans, arrowstyle='-|>,head_length=7,head_width=4.5',
                                   color=color, lw=lw, shrinkA=0, shrinkB=0))
R1y0, R1y1, R2y0, R2y1 = 2.53, 4.77, 0.03, 2.27
region(0.03, R1y0, 1.58, R1y1, '#e8f1fb', '(a) Threat and data')
region(1.66, R1y0, 7.11, R1y1, '#f1ecfb', '(b) SMILE: absorb the spoofer, integrate it out')
region(0.03, R2y0, 4.33, R2y1, '#fdf0e6', '(c) Test, fuse and certify', right=True)
region(4.41, R2y0, 7.11, R2y1, '#eaf5e6', '(d) Where it stands')
# ------------------------------------------------------------------ (a) schematic + covariance
a = AX(0.1, 3.45, 1.42, 0.95); a.set_xlim(0, 1); a.set_ylim(0, 1); a.axis('off')
a.plot(0.15, 0.78, 'o', ms=17, mfc='#c5d3f5', mec=SRC, mew=1.5); a.text(0.15, 0.78, '$s$', ha='center', va='center', color=SRC)
a.plot(0.85, 0.78, 'o', ms=17, mfc='#f6c9c9', mec=SPF, mew=1.5); a.text(0.85, 0.78, '$j$', ha='center', va='center', color=SPF)
a.annotate('', xy=(0.72, 0.78), xytext=(0.28, 0.78), arrowprops=dict(arrowstyle='-|>', ls='--', color='k', lw=1.3))
a.text(0.5, 0.9, r'$\alpha$', ha='center', va='center')
for x in np.linspace(0.22, 0.78, 6): a.plot(x, 0.12, '^', ms=7.5, mfc='#00918a', mec='k', mew=0.9)
a.plot([0.18, 0.82], [0.075, 0.075], color='k', lw=1.4)
a.annotate('', xy=(0.38, 0.22), xytext=(0.2, 0.64), arrowprops=dict(arrowstyle='-|>', color=SRC, lw=1.6))
a.annotate('', xy=(0.62, 0.22), xytext=(0.8, 0.64), arrowprops=dict(arrowstyle='-|>', color=SPF, lw=1.6))
a.text(0.18, 0.4, r'$\theta_0$', color=SRC, ha='right', va='center'); a.text(0.82, 0.4, r'$\theta_\ell$', color=SPF, ha='left', va='center')
h = AX(0.8, 2.64, 0.68, 0.68); h.imshow(np.abs(Rf), cmap='Blues', interpolation='nearest'); h.set_xticks([]); h.set_yticks([]); h.grid(False)
fig.text(0.12 / FW, 2.98 / FH, r'$|\hat{\mathbf{R}}_{\rm fb}|$', va='center')
# ------------------------------------------------------------------ (b) four blocks
bx = [1.92, 3.27, 4.62, 5.97]; bw_, by, bh = 1.07, 2.99, 1.2
b1 = AX(bx[0], by, bw_, bh); g = w2deg(GRID)
b1.plot(g, 10 * np.log10(spec / spec.max()), color=COL['MUSIC'], lw=2.0)
b1.axvline(th0, color='k', lw=1.5); b1.axvline(th_s, color=SPF, lw=1.6, ls='--')
pk = th0 + err['MUSIC']; b1.plot(pk, 0, 'o', color=COL['MUSIC'], ms=5)
b1.annotate('', xy=(pk + 0.3, 6), xytext=(th0, 6), arrowprops=dict(arrowstyle='-|>', color='k', lw=1.2, shrinkA=0, shrinkB=0))
b1.text(th0 - 0.6, 6, f'{err["MUSIC"]:+.1f}' + r'$^\circ$', ha='right', va='center')
b1.set_xlim(2, 21); b1.set_ylim(-28, 10); b1.set_yticks([]); b1.set_xticks([5, 10, 15, 20]); b1.set_xlabel(r'$\theta$ (deg)')
b1.set_title(r'$H_1$: one source')
b2 = AX(bx[1], by, bw_, bh); gg = w2deg(i2['g'])
b2.plot(gg, w2deg(i2['W'][:, 0]) - th0, color='#0d3c9e', lw=2.0); b2.axhline(0, color='k', lw=1.2)
b2.axvline(th_s, color=SPF, lw=1.6, ls='--')
b2.set_xlim(0, 25); b2.set_ylim(-3, 7); b2.set_yticks([0, 5]); b2.set_xticks([0, 10, 20]); b2.set_xlabel(r'$\phi$ (deg)')
b2.set_title(r'profile $\hat\theta_0(\phi)$')
b3 = AX(bx[2], by, bw_, bh); wt = i2['wts'] / i2['wts'].max()
b3.fill_between(gg, 0, wt, color=COL['SMILE'], alpha=0.45, lw=0); b3.plot(gg, wt, color=COL['SMILE'], lw=2.0)
b3.axvline(th_s, color=SPF, lw=1.6, ls='--')
b3.set_xlim(0, 25); b3.set_ylim(0, 1.12); b3.set_yticks([]); b3.set_xticks([0, 10, 20]); b3.set_xlabel(r'$\phi$ (deg)')
b3.set_title(r'posterior of $\phi$')
b4 = AX(bx[3], by, bw_, bh); dc = np.array([c1, c2, c3]) - min(c1, c2, c3); kk = np.array([1, 2, 3])
for k, v in zip(kk, dc):
    if v > 0: b4.bar(k, v, color='#e0480c', edgecolor='k', lw=0.9, width=0.6); b4.text(k, v * 1.25, f'{v:.0f}', ha='center', va='bottom')
    else: b4.plot(k, 1.6, '*', color=COL['SMILE'], ms=13, mec='k', mew=0.6); b4.text(k, 4.2, r'$\hat k$', ha='center', va='bottom', color=COL['SMILE'])
b4.set_yscale('log'); b4.set_ylim(1, 8e4); b4.set_yticks([]); b4.minorticks_off()
b4.set_xticks(kk); b4.set_xlim(0.4, 3.6); b4.set_xlabel('stage $k$'); b4.set_title(r'$\Delta$MDL')
for x in bx[:-1]: arrow([(x + bw_ + 0.02, by + bh / 2), (x + 1.35 - 0.02, by + bh / 2)])
arrow([(1.5, by + bh / 2), (bx[0] - 0.04, by + bh / 2)])
# ------------------------------------------------------------------ (c) tests, fusion, output
cy, ch = 0.48, 1.2
c1a = AX(0.84, cy, 0.6, ch)
ratios = [P_['lr'] / (0.25 * K * (K - 1) * np.log(N)), P_['lbf0'] / np.log(N)]
c1a.barh([1, 0], ratios, color=[COL['SMILE'], '#6d4c41'], height=0.55)
c1a.axvline(1, color='k', lw=1.2, ls='--'); c1a.set_xscale('log'); c1a.set_xlim(0.3, 3e3); c1a.set_xticks([1, 100]); c1a.set_xticklabels(['1', '100'])
c1a.set_yticks([1, 0]); c1a.set_yticklabels(['coherence', 'attack']); c1a.set_ylim(-0.6, 1.6); c1a.minorticks_off()
c1a.set_xlabel('statistic / threshold'); c1a.set_title('tests')
c2a = AX(1.77, cy, 1.1, ch)
xs_ = np.linspace(0, 20, 200); ps_ = np.linspace(0, 1, 120); XX, PP = np.meshgrid(xs_, ps_)
LAM = 1 / (1 + PP * (r1 + XX ** 2))
c2a.contourf(XX, PP, LAM, levels=np.linspace(0, 1, 11), cmap='Purples_r')
cs = c2a.contour(XX, PP, LAM, levels=[0.1, 0.5], colors='k', linewidths=1.5)
c2a.plot(xt, info['P_attack'], '*', color='#ffeb3b', ms=14, mec='k', mew=0.8, clip_on=False, zorder=5)
c2a.text(11, 0.4, r'$\lambda\approx0$', color='white', ha='center')
c2a.set_xlim(0, 20); c2a.set_ylim(0, 1); c2a.set_xticks([0, 10, 20]); c2a.set_yticks([0, 1]); c2a.grid(False)
c2a.set_xlabel(r'$\hat b_1/\sqrt{v_{\rm a}-c}$'); c2a.set_title(r'weight $\lambda$', pad=9)
c2a.set_ylabel(r'$P_{\rm att}$', rotation=0, ha='right', va='center', labelpad=1); c2a.yaxis.set_label_coords(-0.04, 0.78)
c3a = AX(3.13, cy, 1.12, ch)
c3a.axvspan(-crb_att, crb_att, color='#9fd8d3', alpha=1.0, lw=0); c3a.axvline(0, color='k', lw=1.5)
for yy, k in [(2, 'MUSIC'), (1, 'FTMR-AS'), (0, 'SMILE')]:
    c3a.plot(err[k], yy, MK[k], color=COL[k], ms=12 if k == 'SMILE' else 8, mec='k', mew=1.0)
for yy, (k, nm) in zip([2, 1, 0], [('MUSIC', 'MUSIC'), ('FTMR-AS', 'FTMR'), ('SMILE', 'SMILE')]):
    c3a.text(-2.3, yy, nm, ha='left', va='center', color=COL[k], fontweight='bold')
c3a.set_xlim(-2.4, 1.75); c3a.set_ylim(-0.6, 2.6); c3a.set_yticks([]); c3a.set_xticks([-1, 0, 1]); c3a.grid(False)
c3a.set_xlabel('error (deg)'); c3a.set_title(rf'$\gamma={P_["gamma"]:.2f}$, $P_{{\rm att}}=1$')
arrow([(1.42, cy + ch / 2), (1.73, cy + ch / 2)]); arrow([(2.9, cy + ch / 2), (3.13, cy + ch / 2)])
# flow from (b) down into (c)
arrow([(bx[3] + bw_ / 2, R1y0), (bx[3] + bw_ / 2, 2.4), (0.98, 2.4), (0.98, cy + ch + 0.27)])
# ------------------------------------------------------------------ (d) phase position and scaling
z = np.load(f'{RES}/phase.npz'); Dg, Rg, Hg, KLg = z['D'], z['RDB'], z['H'], z['KL']
reg = np.where(Rg[:, None] >= 0, 3, np.where(Hg < 1, 0, np.where(KLg < np.log(N), 1, 2)))
d1 = AX(4.85, cy, 0.95, ch)
d1.pcolormesh(Dg, Rg, reg, cmap=ListedColormap(['#c5e5b8', '#f4b6ab', '#c9bdf2', '#b9dcf5']), vmin=-0.5, vmax=3.5, shading='nearest', rasterized=True)
d1.contour(Dg, Rg, KLg, levels=[np.log(N)], colors='k', linewidths=1.8, linestyles='--'); d1.axhline(0, color='k', lw=1.6)
d1.plot(dstar / (2 * np.pi / M), -6, '*', color='#ffeb3b', ms=14, mec='k', mew=0.8, zorder=5)
d1.set_xlim(Dg[0], 3); d1.set_ylim(-45, 5); d1.set_xticks([1, 2, 3]); d1.set_yticks([-40, -20, 0]); d1.grid(False)
d1.set_xlabel(r'$\delta$ / beamwidth'); d1.set_title(r'phase ($\rho$ dB)')
d2 = AX(6.15, cy, 0.78, ch)
Ns = ['25', '50', '100', '200', '500', '1000']; nv = np.array([float(n) for n in Ns])
rs = {k: [] for k in ['MUSIC', 'SMILE']}
for n in Ns:
    E, c, _, _ = load('N', n)
    for k in rs: rs[k].append(np.sqrt(np.mean(E[k] ** 2)) / c)
for k in rs: d2.plot(nv, rs[k], MK[k] + '-', color=COL[k], ms=8 if k == 'SMILE' else 5.5, lw=2.6 if k == 'SMILE' else 1.9)
d2.axhline(1, color='k', ls='--', lw=1.5)
d2.set_xscale('log'); d2.set_yscale('log'); d2.set_xticks([25, 1000]); d2.set_xticklabels(['25', '1000'])
d2.set_yticks([1, 10]); d2.set_yticklabels(['1', '10']); d2.minorticks_off(); d2.set_ylim(0.6, 40)
d2.text(130, 3.6, 'MUSIC', color=COL['MUSIC'], ha='center'); d2.text(130, 1.55, 'SMILE', color=COL['SMILE'], fontweight='bold', ha='center')
d2.set_xlabel('$N$'); d2.set_title('RMSE/CRB')
save(fig, f'{FIGS}/fig_method')
print('trial: MUSIC', err['MUSIC'], 'SMILE', err['SMILE'], 'FTMR', err['FTMR-AS'], 'gamma', P_['gamma'], 'lambda', info['lam'])
