"""Fig. 5: error distributions under attack (two-column, 2 x 3).
One lane per method.  Within a lane, each curve is the distribution of the signed error divided by
the CRB standard deviation under attack for one value of the swept parameter (Gaussian kernel
density over the trials, peak-normalized); curves go from light (first value) to dark (last value)
in the method's colour.  Panel (f) pools the attacked scenarios of the main table.
A shift away from zero is bias; the width is the standard deviation.
The error axis uses x -> asinh(x), linear near zero and logarithmic for large errors."""
import numpy as np
from scipy.stats import gaussian_kde
from matplotlib.colors import to_rgb
from figstyle import *
from paths import FIGS
from rio import load
from fig_results_io import load2

LANES = ['SMILE', 'FTMR-AS', 'Pavel-FBSS', 'MUSIC']            # bottom to top
NAME = {'SMILE': 'SMILE', 'FTMR-AS': 'FTMR-AS', 'Pavel-FBSS': 'Pavel-FBSS', 'MUSIC': 'MUSIC'}
SW = [('rho', ['-40', '-30', '-20', '-10', '-6', '-3'], r'(a) power $\rho$: $-40\to-3$ dB'),
      ('delta', ['0.25', '0.5', '0.66', '1.0', '1.5', '2.5'], r'(b) offset: $0.25\to2.5$ beamwidths'),
      ('snr', ['-5', '0', '5', '10', '15', '20'], r'(c) SNR: $-5\to20$ dB'),
      ('N', ['25', '50', '100', '200', '500', '1000'], r'(d) snapshots $N$: $25\to1000$'),
      ('M', ['8', '12', '16', '24', '32'], r'(e) sensors $M$: $8\to32$'),
      ('main', ['coh -30', 'coh -25', 'coh -20', 'coh -15', 'coh -6', 'coh -2', 'side -6', 'incoh -6', 'partial -6', 'two-ant -6'],
       '(f) all attack types, pooled')]
T = np.arcsinh
GRID = np.linspace(T(-45.0), T(320.0), 700)
H = 0.86


def errors(ex, key):
    if ex == 'M':
        if key == '16': E, c, _, _ = load('rho', '-10')
        else: E, c, _ = load2('M', key)
    else: E, c, _, _ = load(ex, key)
    return {k: E[k] / c for k in LANES}


def ridge(z):
    d = gaussian_kde(T(np.clip(z, -44, 319)), bw_method=0.45)(GRID)
    return d / d.max()


def shade(col, f):
    """f = 0: light tint, f = 1: full colour."""
    r = np.array(to_rgb(col)); return tuple(1 - (0.45 + 0.55 * f) * (1 - r))


fig, ax = plt.subplots(2, 3, figsize=(W2, 3.45), layout="constrained", sharey=True)
for n, (ex, keys, title) in enumerate(SW):
    a = ax.flat[n]
    a.axvspan(T(-2), T(2), color=COL['SMILE'], alpha=0.14, lw=0, zorder=0)
    a.axvline(0, color='k', lw=1.2, ls='--', zorder=1)
    Zs = [errors(ex, k) for k in keys]
    for y0, m in enumerate(LANES):
        a.axhline(y0, color='k', lw=0.8, zorder=2)
        if ex == 'main':
            curves = [(np.concatenate([Z[m] for Z in Zs]), 1.0)]
        else:
            curves = [(Z[m], i / (len(Zs) - 1)) for i, Z in enumerate(Zs)]
        for z, f in curves:
            d = ridge(z); s = d > 0.04; col = shade(COL[m], f)
            if m == 'SMILE':
                a.fill_between(GRID[s], y0, y0 + H * d[s], color=COL['SMILE'], alpha=0.10, lw=0, zorder=3)
            a.plot(GRID[s], y0 + H * d[s], color=col, lw=2.0 if m == 'SMILE' else 1.6, zorder=4 + f)
    a.set_yticks(range(len(LANES))); a.set_yticklabels([NAME[m] for m in LANES])
    for t, m in zip(a.get_yticklabels(), LANES): t.set_color(COL[m])
    a.set_ylim(-0.12, len(LANES) - 1 + H + 0.1)
    a.set_xticks(T(np.array([-10, 0, 10, 100], float))); a.set_xticklabels([r'$-10$', '0', '10', '100'])
    a.set_xlim(GRID[0], GRID[-1]); a.tick_params(axis='y', length=0); a.minorticks_off()
    a.set_title(title)
for a in ax[1]: a.set_xlabel(r'error / $\sigma_{\rm CRB}$')
save(fig, f'{FIGS}/fig_errdist')
