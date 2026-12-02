"""Results figures (two-column):
  fig_dash   5 x 4 dashboard: sweeps of rho, delta, SNR, N, M (rows) versus RMSE, |bias|,
             standard deviation and SMILE's own decision variables (columns);
  fig_adapt  RMSE/CRB maps of every method over the adaptive attacker's 6 x 3 grid,
             plus SMILE's gain over the best baseline in each cell;
  fig_ecdf   empirical distribution of the absolute error in eight scenarios."""
import numpy as np, os
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import LogNorm, ListedColormap, BoundaryNorm
from matplotlib.lines import Line2D
from figstyle import *
from paths import RES, FIGS
from rio import load, boot_win, rmse, BASE, PLOT
def load2(ex, key):
    """exp2-type files (adaptive grid, M sweep): baselines + recent baselines + final SMILE."""
    d = dict(np.load(f'{RES}/{ex}__{key}.npz'))
    E = {k[2:]: d[k] for k in d if k.startswith('e_') and k[2:] in BASE}
    n = f'{RES}/new__{ex}__{key}.npz'
    if os.path.exists(n): E.update({k[2:]: v for k, v in np.load(n).items() if k.startswith('e_')})
    s = np.load(f'{RES}/smile__{ex}__{key}.npz'); E['SMILE'] = s['e']
    return E, float(d['crb']), s
def smile_aux(ex, key):
    s = np.load(f'{RES}/smile__{ex}__{key}.npz')
    return float(np.mean(s['P_attack'] > 0.5)), float(np.mean(s['lam'])), float(np.mean(s['coherent']))
STATS = {'rmse': lambda e: rmse(e), 'bias': lambda e: max(abs(float(np.mean(e))), 1e-4), 'std': lambda e: float(np.std(e))}
def sweep(ex, keys, M_sweep=False):
    out = {k: {s: [] for s in STATS} for k in PLOT}; crb = []; aux = []
    for key in keys:
        if M_sweep:
            if key == '16': E, c, _, _ = load('rho', '-10'); a = smile_aux('rho', '-10')
            else: E, c, _ = load2('M', key); a = smile_aux('M', key)
        else:
            E, c, _, _ = load(ex, key); a = smile_aux(ex, key)
        crb.append(c); aux.append(a)
        for k in PLOT:
            for s, f in STATS.items(): out[k][s].append(f(E[k]) if k in E else np.nan)
    return out, np.array(crb), np.array(aux)
ROWS = [
    ('rho', ['-40', '-35', '-30', '-25', '-20', '-15', '-10', '-6', '-3', '-1'], r'$\rho$ (dB)', [-40, -30, -20, -10, 0], False, False),
    ('delta', ['0.15', '0.25', '0.35', '0.5', '0.66', '0.8', '1.0', '1.25', '1.5', '2.0', '2.5', '3.0'], r'$\delta$ / beamwidth', [0, 1, 2, 3], False, False),
    ('snr', ['-5', '0', '5', '10', '15', '20'], 'SNR (dB)', [-5, 5, 15], False, False),
    ('N', ['25', '50', '100', '200', '500', '1000'], r'snapshots $N$', [25, 100, 1000], True, False),
    ('M', ['8', '12', '16', '24', '32'], r'sensors $M$', [8, 16, 32], True, True)]
ROWLAB = [r'$\rho$ sweep', r'$\delta$ sweep', 'SNR sweep', r'$N$ sweep', r'$M$ sweep']
# ======================================================================= dashboard
fig, ax = plt.subplots(5, 4, figsize=(W2, 7.3), layout='constrained', gridspec_kw=dict(width_ratios=[1, 1, 1, 0.92]))
for r, (ex, keys, xl, xt, logx, Msw) in enumerate(ROWS):
    xs = np.array([float(k) for k in keys]); out, crb, aux = sweep(ex, keys, Msw)
    for c, st in enumerate(['rmse', 'bias', 'std']):
        a = ax[r, c]
        for k in PLOT:
            y = np.array(out[k][st]); sty = style(k); sty.pop('markersize', None); sty.update(ms=4.5 if k != 'SMILE' else 7, lw=1.1 if k != 'SMILE' else 2.0)
            a.plot(xs, y, **sty)
        if st in ('rmse', 'std'): a.plot(xs, crb, **style('CRB'))
        a.set_yscale('log')
        if logx: a.set_xscale('log', base=2 if Msw else 10)
        a.set_xticks(xt); a.set_xticklabels([str(v) for v in xt]); a.minorticks_off() if logx else None
        a.set_xlabel(xl)
    lo = np.nanmin([np.nanmin(out[k]['std']) for k in PLOT] + [crb.min()]) * 0.7
    hi = np.nanmax([np.nanmax(out[k]['rmse']) for k in PLOT]) * 1.5
    for c in range(3):
        ax[r, c].set_ylim(max(lo, 1e-4) if c else lo, hi)
    ax[r, 1].set_ylim(1e-4, hi)
    ax[r, 0].set_ylabel(ROWLAB[r] + '\n(deg)')
    # SMILE decision variables
    a = ax[r, 3]
    a.plot(xs, aux[:, 0], color=COL['SMILE'], lw=1.8, marker='o', ms=4, label=r'$P(P_{\rm att}>0.5)$')
    a.plot(xs, aux[:, 1], color='#444', lw=1.4, ls='--', marker='s', ms=4, mfc='none', label=r'mean $\lambda$')
    a.set_ylim(-0.05, 1.05); a.set_yticks([0, 0.5, 1]); a.yaxis.tick_right()
    if logx: a.set_xscale('log', base=2 if Msw else 10)
    a.set_xticks(xt); a.set_xticklabels([str(v) for v in xt])
    if logx: a.minorticks_off()
    a.set_xlabel(xl)
for c, t in enumerate(['RMSE', r'$|$bias$|$', 'standard deviation', 'SMILE decisions']):
    ax[0, c].set_title(t)
ax[1, 3].legend(loc='center right', fontsize=FS, handlelength=1.4)
h = [Line2D([], [], **{k: v for k, v in style(k).items()}) for k in PLOT] + [Line2D([], [], **style('CRB'))]
fig.legend(handles=h, loc='outside upper center', ncol=4, frameon=False, columnspacing=1.2)
save(fig, f'{FIGS}/fig_dash')
# ======================================================================= adaptive attacker maps
RS = ['0.25', '0.5', '0.66', '1.0', '1.5', '2.5']; PS = ['0.000', '0.785', '1.571']
R = {k: np.zeros((3, 6)) for k in PLOT}; G = np.zeros((3, 6)); S = np.zeros((3, 6))
for j, rr in enumerate(RS):
    for i, pp in enumerate(PS):
        E, c, _ = load2('adapt', f'{rr}_{pp}')
        for k in PLOT: R[k][i, j] = rmse(E[k]) / c
        bk = min(BASE, key=lambda k: rmse(E[k])); G[i, j] = rmse(E[bk]) / rmse(E['SMILE'])
        pw = boot_win(E['SMILE'], E[bk]); S[i, j] = 1 if pw >= 0.95 else (-1 if pw <= 0.05 else 0)
fig, ax = plt.subplots(2, 4, figsize=(W2, 2.85), layout="constrained")
# magma_r truncated before its darkest end, so the worst cells stay medium-toned and every number stays readable
from matplotlib.colors import LinearSegmentedColormap
cmap = LinearSegmentedColormap.from_list('magma_light', plt.get_cmap('magma_r')(np.linspace(0.0, 0.55, 256)))
norm = LogNorm(1, 100)
def ink(v):
    r, g, b, _ = cmap(norm(np.clip(v, 1, 100))); return 'white' if 0.299 * r + 0.587 * g + 0.114 * b < 0.45 else 'black'
for n, k in enumerate(PLOT):
    a = ax.flat[n]; Z = R[k]
    im = a.imshow(Z, cmap=cmap, norm=norm, aspect='auto', origin='lower')
    for i in range(3):
        for j in range(6):
            v = Z[i, j]; a.text(j, i, f'{v:.1f}' if v < 9.95 else f'{v:.0f}', ha='center', va='center', color=ink(v), fontsize=FS)
    a.set_title(f'{SHORT[k]}: max {np.max(Z):.1f}' if k != 'SMILE' else f'SMILE: max {np.max(Z):.1f}', fontweight='bold')
gcm = ListedColormap(['#f4a99a', '#a8e6df', '#b9a8f2']); gn = BoundaryNorm([-1.5, -0.5, 0.5, 1.5], 3)
a = ax.flat[7]; a.imshow(S, cmap=gcm, norm=gn, aspect='auto', origin='lower')
for i in range(3):
    for j in range(6):
        a.text(j, i, f'{G[i, j]:.1f}' if G[i, j] < 9.95 else f'{G[i, j]:.0f}', ha='center', va='center', fontsize=FS)
a.set_title('gain of SMILE')
for a in ax.flat:
    a.set_xticks(range(6)); a.set_yticks(range(3)); a.grid(False)
    a.set_xticklabels(['.25', '.5', '.66', '1', '1.5', '2.5']); a.set_yticklabels(['0', r'$\pi/4$', r'$\pi/2$'])
    a.tick_params(length=0)
for a in ax[1]: a.set_xlabel(r'offset $\delta$ / beamwidth')
for a in ax[:, 0]: a.set_ylabel(r'phase $\psi$')
cb = fig.colorbar(im, ax=ax, location='right', shrink=0.9, pad=0.01, aspect=30)
cb.set_label('RMSE / CRB'); cb.set_ticks([1, 3, 10, 30, 100]); cb.set_ticklabels(['1', '3', '10', '30', '100'])
save(fig, f'{FIGS}/fig_adapt')
# ======================================================================= ECDF of the absolute error
SCN = [('clean', 'attack-free'), ('coh -30', r'coherent, $-30$ dB'), ('coh -15', r'coherent, $-15$ dB'), ('coh -6', r'coherent, $-6$ dB'),
       ('coh -2', r'coherent, $-2$ dB'), ('side -6', 'sidelobe, $-6$ dB'), ('partial -6', 'partial, $-6$ dB'), ('two-ant -6', 'two spoofers, $-6$ dB')]
fig, ax = plt.subplots(2, 4, figsize=(W2, 3.9), layout='constrained', sharey=True)
for n, (key, lab) in enumerate(SCN):
    a = ax.flat[n]; E, c, _, _ = load('main', key)
    for k in PLOT:
        if k not in E: continue
        x = np.sort(np.abs(E[k])); y = np.arange(1, len(x) + 1) / len(x)
        a.step(x, y, where='post', color=COL[k], lw=2.0 if k == 'SMILE' else 1.1, zorder=10 if k == 'SMILE' else 2)
    a.axvline(c, **{kk: v for kk, v in style('CRB').items() if kk != 'label'})
    a.set_xscale('log'); a.set_xlim(1e-3, 10); a.set_xticks([1e-3, 1e-1, 10]); a.set_ylim(0, 1.02); a.set_yticks([0, 0.5, 1])
    a.minorticks_off(); a.set_title(lab)
for a in ax[1]: a.set_xlabel(r'$|$error$|$ (deg)')
for a in ax[:, 0]: a.set_ylabel('fraction of trials')
h = [Line2D([], [], color=COL[k], lw=2.0 if k == 'SMILE' else 1.3, label=style(k)['label']) for k in PLOT] + [Line2D([], [], **style('CRB'))]
fig.legend(handles=h, loc='outside upper center', ncol=4, frameon=False, columnspacing=1.2)
save(fig, f'{FIGS}/fig_ecdf')
