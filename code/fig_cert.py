"""Fig.: how far SMILE's own outputs can be trusted (two-column, 1 x 3).
(a) ROC of the attack test P_att (attack-free trials vs coherent spoofer at delta*);
(b) SMILE's predicted RMSE (posterior risk of the fusion rule, first order) vs the actual
    RMSE in every experiment cell; open markers: cells near a phase boundary;
(c) margin certificate gamma vs absolute error approaching and crossing rho = 1."""
import numpy as np
from figstyle import *
from paths import RES, FIGS
def S(t): return np.load(f'{RES}/smile__{t}.npz')
fig, ax = plt.subplots(1, 3, figsize=(W2, 2.4), layout='constrained')
# ------------------------------------------------------------- (a) ROC
a = ax[0]; neg = S('main__clean')['P_attack']
cols = ['#e0480c', '#1f4fbf', '#5b21b6']
for (r, c) in zip(['-35', '-30', '-25'], cols):
    pos = S(f'rho__{r}')['P_attack']; th = np.r_[np.inf, np.sort(np.r_[neg, pos])[::-1], -np.inf]
    tpr = [np.mean(pos >= t) for t in th]; fpr = [np.mean(neg >= t) for t in th]
    auc = np.trapezoid(tpr, fpr)
    a.plot(fpr, tpr, color=c, lw=2.4, label=f'${r}$ dB ({auc:.2f})')
    a.plot(np.mean(neg > 0.5), np.mean(pos > 0.5), 'o', color=c, mec='k', mew=1.2, ms=7, zorder=5, clip_on=False)
a.plot([0, 1], [0, 1], color='k', lw=1.3, ls='--')
a.set_xlim(-0.02, 1); a.set_ylim(0, 1.02); a.set_xticks([0, 0.5, 1]); a.set_yticks([0, 0.5, 1])
a.set_xlabel('false-alarm rate'); a.set_ylabel('detection rate')
a.legend(loc='lower right', title=r'$\rho$ (AUC)', handlelength=1.0)
a.set_title('(a) attack test')
# ------------------------------------------------------------- (b) self-assessed accuracy
z = np.load(f'{RES}/selfcheck.npz'); tags, pr, ac = z['tags'], z['pred'], z['act']
def boundary(t):
    ex, k = t.split('__')
    if ex == 'beyond': return None
    if ex == 'rho': return float(k) <= -25 or float(k) >= -1
    if ex == 'main': return k in ('coh -30', 'coh -25')
    if ex == 'delta': return float(k) <= 0.35
    if ex in ('snr',): return float(k) <= 0
    if ex == 'adapt': return k.startswith('0.25')
    return False
B = [boundary(t) for t in tags]; keep = np.array([b is not None for b in B]); Bm = np.array([bool(b) for b in B])
b = ax[1]; lim = [8e-3, 1.5]
b.fill_between(lim, [l / 1.2 for l in lim], [l * 1.2 for l in lim], color=COL['SMILE'], alpha=0.22, lw=0)
b.plot(lim, lim, color='k', lw=1.5)
r = keep & ~Bm; o = keep & Bm
b.plot(ac[r], pr[r], 'o', color=COL['SMILE'], ms=6, mec='k', mew=0.9, label=f'regular ({r.sum()})')
b.plot(ac[o], pr[o], 'o', mfc='white', mec='#c62828', ms=6.5, mew=1.8, label=f'near boundary ({o.sum()})')
b.set_xscale('log'); b.set_yscale('log'); b.set_xlim(*lim); b.set_ylim(*lim)
b.set_xticks([1e-2, 1e-1, 1]); b.set_xticklabels(['0.01', '0.1', '1']); b.set_yticks([1e-2, 1e-1, 1]); b.set_yticklabels(['0.01', '0.1', '1']); b.minorticks_off()
b.set_xlabel('actual RMSE (deg)'); b.set_ylabel('predicted RMSE (deg)')
b.legend(loc='upper left', handlelength=0.8)
b.text(1.3, 1.25e-2, r'$\pm20\%$', ha='right', color='#3b2a86')
b.set_title('(b) self-assessed accuracy')
rr = np.abs(pr[r] / ac[r] - 1); print('regular cells:', r.sum(), 'median |pred/act-1| =', np.median(rr), 'within 20%:', np.mean(rr <= 0.2))
# ------------------------------------------------------------- (c) margin certificate
c = ax[2]
# one point per spoofer power: median margin and median |error|, bars span the 10th-90th percentiles
PTS = [('rho__-10', '$-10$'), ('rho__-6', '$-6$'), ('rho__-3', '$-3$'), ('rho__-1', '$-1$'),
       ('beyond__0', '$0$'), ('beyond__3', '$+3$')]
G, Ev, Gl, Gh, El, Eh = [], [], [], [], [], []
for t, _ in PTS:
    s_ = S(t); g = s_['gamma']; e = np.abs(s_['e'])
    G.append(np.median(g)); Ev.append(np.median(e)); Gl.append(np.percentile(g, 10)); Gh.append(np.percentile(g, 90))
    El.append(np.percentile(e, 10)); Eh.append(np.percentile(e, 90))
G, Ev, Gl, Gh, El, Eh = map(np.array, (G, Ev, Gl, Gh, El, Eh))
ok = np.arange(4); bad = np.arange(4, 6)
c.axvline(1, color='k', lw=1.4, zorder=1)
c.plot(G[:5], Ev[:5], '-', color=COL['SMILE'], lw=2.2, zorder=2)
c.plot(G[4:], Ev[4:], '--', color='#b71c1c', lw=1.8, zorder=2)
for idx, col in [(ok, COL['SMILE']), (bad, '#b71c1c')]:
    c.errorbar(G[idx], Ev[idx], xerr=[G[idx] - Gl[idx], Gh[idx] - G[idx]], yerr=[Ev[idx] - El[idx], Eh[idx] - Ev[idx]],
               fmt='o', color=col, ms=7, mec='k', mew=1.0, elinewidth=1.6, capsize=3, capthick=1.4, zorder=4)
LP = [(0.10, 0.34, 'center'), (0.25, 0.34, 'center'), (0.50, 0.34, 'center'), (0.72, 0.5, 'right'), (0.965, 0.75, 'center'), (0.49, 14, 'center')]
for (t, lab), (x, y, ha) in zip(PTS, LP):
    c.text(x, y, lab + (': swap' if t == 'beyond__3' else ''), ha=ha, va='center', color='#b71c1c' if t.startswith('beyond') else 'black', zorder=5)
c.text(0.03, 0.0035, r'labels: $\rho$ in dB', ha='left', va='center')
c.set_yscale('log'); c.set_xlim(0, 1.05); c.set_ylim(2e-3, 40)
c.set_xticks([0, 0.5, 1]); c.set_yticks([0.01, 0.1, 1, 10]); c.set_yticklabels(['0.01', '0.1', '1', '10']); c.minorticks_off()
c.set_xlabel(r'margin $\gamma=\hat\Pi_{(2)}/\hat\Pi_{(1)}$'); c.set_ylabel(r'$|$error$|$ (deg)')
c.set_title(r'(c) margin certificate')
save(fig, f'{FIGS}/fig_cert')
for t in ['rho__-35', 'rho__-30', 'rho__-25']:
    pos = S(t)['P_attack']; print(t, 'P_D(0.5)=', np.mean(pos > 0.5))
print('P_FA(0.5) =', np.mean(neg > 0.5))
