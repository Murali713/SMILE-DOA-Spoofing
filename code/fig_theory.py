"""Fig. 3: theory at a glance (two-column, 1 x 3).
(a) bias versus spoofer offset (Theorems 1-2), (b) square-root vulnerability law (Corollary 1,
Proposition 1), (c) price of distrust (Proposition 2).  Exact covariances, no Monte Carlo."""
import numpy as np
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from core import *
from figstyle import *
from paths import FIGS
M = 16; th0 = 10.0; w0 = deg2w(th0); bw = 2 * np.pi / M; snr = 10.0; N = 200
def F(x, M): x = np.asarray(x, float); s = np.sin(x / 2); return np.where(np.abs(s) < 1e-12, M, np.sin(M * x / 2) / np.where(np.abs(s) < 1e-12, 1, s))
def dF(x, M, h=1e-6): return (F(x + h, M) - F(x - h, M)) / (2 * h)
def att(d, rho, coherent=True):
    return dict(w=np.array([w0 + d]), alpha=np.array([np.sqrt(rho) if coherent else 0.]), q=np.array([0. if coherent else rho]))
toDeg = lambda w: np.rad2deg(w / (np.pi * np.cos(np.deg2rad(th0))))
fig, ax = plt.subplots(1, 3, figsize=(W2, 2.82), layout='constrained')
# ---------------- (a) normalised bias versus offset
rho = 10 ** (-20 / 10)
dg = np.linspace(0.02, 4.0, 400) * bw
mus_th = -12 * np.sqrt(rho) * dF(dg, M) / (M * (M ** 2 - 1))
esp_1 = 2 * np.sqrt(rho) * np.sin((M - 1) * dg / 2) / (M - 1)
esp_ex = np.angle((M - 1) * (1 + rho * np.exp(1j * dg)) + 2 * np.sqrt(rho) * np.exp(1j * dg / 2) * F(dg, M - 1))
dn = np.linspace(0.05, 4.0, 40) * bw
mus_num = np.array([music(true_cov(M, w0, snr, att(d, rho)), 1)[0] - w0 for d in dn])
esp_num = np.array([esprit(true_cov(M, w0, snr, att(d, rho)), 1)[0] - w0 for d in dn])
sc = M / np.sqrt(rho); a = ax[0]
l1, = a.plot(dg / bw, mus_th * sc, color=COL['MUSIC'], lw=2.0); m1, = a.plot(dn / bw, mus_num * sc, 'o', color=COL['MUSIC'], mfc='none', ms=5, mew=1.4)
l2, = a.plot(dg / bw, esp_ex * sc, color=COL['ESPRIT'], lw=2.0); m2, = a.plot(dn / bw, esp_num * sc, 's', color=COL['ESPRIT'], mfc='none', ms=5, mew=1.4)
l3, = a.plot(dg / bw, esp_1 * sc, ':', color='#7f1d00', lw=2.0)
a.axhline(2.617, color='k', lw=1.3, ls='--'); a.axhline(-2.617, color='k', lw=1.3, ls='--')
a.set_xlim(0, 4); a.set_ylim(-3.3, 4.1); a.set_yticks([-2.617, 0, 2.617]); a.set_yticklabels(['$-2.62$', '0', '2.62'])
a.set_xlabel(r'offset $\delta$ / beamwidth'); a.set_ylabel(r'$M\,b(\delta)/\sqrt{\rho}$')
a.set_title(r'(a) normalized bias, $\rho=-20$ dB')
a.legend([(l1, m1), (l2, m2), l3], ['MUSIC: theory / exact', 'ESPRIT: theory / exact', 'ESPRIT: first order'],
         handler_map={tuple: HandlerTuple(ndivide=None)}, loc='upper center', bbox_to_anchor=(0.5, -0.3), ncol=1, frameon=False)
# ---------------- (b) worst-case bias versus rho
rdb = np.arange(-40, 0.1, 2.5); rr = 10 ** (rdb / 10)
dd = np.linspace(0.05, 3.5, 140) * bw
def worst(fn, rho, coherent=True):
    return np.max(np.abs([fn(true_cov(M, w0, snr, att(d, rho, coherent)), 1)[0] - w0 for d in dd]))
mw = np.array([worst(music, r) for r in rr]); ew = np.array([worst(esprit, r) for r in rr]); iw = np.array([worst(music, r, False) for r in rr])
inc_th = np.max(np.abs(12 * F(dd, M) * dF(dd, M) / (M ** 2 * (M ** 2 - 1))))
b = ax[1]
l1, = b.loglog(rr, toDeg(2.617 * np.sqrt(rr) / M), color=COL['MUSIC'], lw=2.0); m1, = b.loglog(rr, toDeg(mw), 'o', color=COL['MUSIC'], mfc='none', ms=5, mew=1.4)
l2, = b.loglog(rr, toDeg(2 * np.sqrt(rr) / (M - 1)), color=COL['ESPRIT'], lw=2.0); m2, = b.loglog(rr, toDeg(ew), 's', color=COL['ESPRIT'], mfc='none', ms=5, mew=1.4)
l3, = b.loglog(rr, toDeg(inc_th * rr), color='#1b7a2a', ls='-.', lw=2.0); m3, = b.loglog(rr, toDeg(iw), 'x', color='#1b7a2a', ms=5.5, mew=1.6)
c0 = np.sqrt(crb_deg(M, N, th0, snr, None))
b.axhline(c0, color=COL['CRB'], ls='--', lw=1.6); b.text(0.9, c0 * 0.6, 'clean CRB', color=COL['CRB'], va='top', ha='right')
b.set_xlabel(r'spoofer-to-signal ratio $\rho$'); b.set_ylabel('worst-case bias (deg)')
b.set_xticks([1e-4, 1e-2, 1]); b.set_xticklabels(['0.0001', '0.01', '1']); b.set_yticks([1e-3, 1e-2, 1e-1, 1, 10]); b.set_yticklabels(['0.001', '0.01', '0.1', '1', '10']); b.minorticks_off(); b.set_title(r'(b) square-root law, $M=16$')
b.legend([(l1, m1), (l2, m2), (l3, m3)], [r'MUSIC: $2.62\sqrt{\rho}/M$', r'ESPRIT: $2\sqrt{\rho}/(M\!-\!1)$', r'incoherent: $\propto\rho$'],
         handler_map={tuple: HandlerTuple(ndivide=None)}, loc='upper center', bbox_to_anchor=(0.5, -0.3), ncol=1, frameon=False)
# ---------------- (c) price of distrust
r_ = np.array([0.15, 0.2, 0.25, 0.35, 0.5, 0.66, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0])
c = ax[2]; hs = []
for db, mk in [(-40, 'o'), (-20, 's'), (-3, '^')]:
    for psi, col in [(0.0, COL['MUSIC']), (np.pi / 2, COL['ESPRIT'])]:
        y = [np.sqrt(crb_deg(M, N, th0, snr, dict(w=np.array([w0 + r * bw]), alpha=np.array([10 ** (db / 20) * np.exp(1j * psi)]), q=np.array([0.])))) / c0 for r in r_]
        h, = c.plot(r_, y, color=col, marker=mk, mfc='none', ms=5 if psi == 0 else 7.5, mew=1.4 if psi == 0 else 1.8,
                    lw=2.0 if psi == 0 else 3.4, ls='-' if db == -40 else 'none', zorder=2 if psi else 3)
        if db == -40: hs.append(h)
    y = [np.sqrt(crb_deg(M, N, th0, snr, dict(w=np.array([w0 + r * bw]), alpha=np.array([0.]), q=np.array([10 ** (db / 10)])))) / c0 for r in r_]
    h, = c.plot(r_, y, color='#1b7a2a', marker=mk, mfc='none', ms=5, mew=1.4, lw=2.0, ls='--' if db == -40 else 'none')
    if db == -40: hs.append(h)
c.set_yscale('log'); c.axhline(1, color='k', lw=1.3); c.set_yticks([1, 10, 100]); c.set_yticklabels(['1', '10', '100']); c.minorticks_off()
c.set_xlabel(r'offset $\delta$ / beamwidth'); c.set_ylabel(r'CRB$_{\rm att}$/CRB$_{\rm clean}$')
c.set_title('(c) price of distrust')
mk_h = [Line2D([], [], color='k', marker=m, mfc='none', ls='none', ms=5, mew=1.4) for m in 'os^']
c.legend(hs + [tuple(mk_h)], [r'coherent, $\psi=0$', r'coherent, $\psi=\pi/2$', 'incoherent', r'$\rho=-40$, $-20$, $-3$ dB'],
         handler_map={tuple: HandlerTuple(ndivide=None)}, loc='upper center', bbox_to_anchor=(0.5, -0.3), ncol=1, frameon=False)
save(fig, f'{FIGS}/fig_theory3')
print('max |MUSIC num - thm2| (normalised):', np.max(np.abs(mus_num * sc - np.interp(dn, dg, mus_th) * sc)))
print('worst-case ratio MUSIC num/theory at -40,-20,0 dB:', mw[[0, 8, -1]] / (2.617 * np.sqrt(rr[[0, 8, -1]]) / M))
