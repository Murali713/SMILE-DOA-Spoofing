import numpy as np, glob, os, json
from figstyle import *
from paths import RES, TEX
from rio import *
MAC = {}
def _nm(name):
    return ''.join('ABCDEFGHIJ'[int(c)] if c.isdigit() else c for c in name if c.isalnum())
def mac(name, val, fmt='{:.3f}'):
    MAC[_nm(name)] = fmt.format(val) if not isinstance(val, str) else val
# ------------------------------------------------------------ Table II (main)
SC = ['clean', 'coh -30', 'coh -25', 'coh -20', 'coh -15', 'coh -6', 'coh -2', 'side -6', 'incoh -6', 'partial -6', 'two-ant -6']
LAB = {'clean': 'no attack', 'coh -30': 'coherent $-30$', 'coh -25': 'coherent $-25$', 'coh -20': 'coherent $-20$',
       'coh -15': 'coherent $-15$', 'coh -6': 'coherent $-6$', 'coh -2': 'coherent $-2$', 'side -6': 'sidelobe $-6$',
       'incoh -6': 'incoherent $-6$', 'partial -6': 'partial $-6$', 'two-ant -6': 'two spoofers $-6$'}
have_new = all(os.path.exists(f'{RES}/new__main__{s}.npz') for s in SC)
cols = [b for b in BASE if have_new or b not in ('Pavel-FBSS', 'FTMR-AS', 'StructCov-AS')]
rows = []; summary = {}
def md(x):
    """millidegrees: one decimal below 100, integer above"""
    v = 1000 * x
    return f'{v:.1f}' if v < 99.95 else f'{v:.0f}'
for s in SC:
    E, crb, d, T = load('main', s)
    r = {k: rmse(E[k]) for k in cols + ['SMILE']}
    bb = min(cols, key=lambda k: r[k])
    win = boot_win(E['SMILE'], E[bb])
    summary[s] = dict(r=r, crb=crb, best=bb, win=win)
    cells = []
    best_all = min(r.values())
    for k in cols + ['SMILE']:
        v = md(r[k])
        if r[k] <= best_all + 1e-12: v = r'\textbf{' + v + '}'
        cells.append(v)
    gain = r[bb] / r['SMILE']
    sig = '' if win >= 0.95 else r'$^\dagger$'
    rows.append(f"{LAB[s]} & {md(crb)} & " + ' & '.join(cells) + f" & {gain:.2f}{sig} \\\\")
head = ' & '.join([c.replace('-MUSIC', '-\\\\MUSIC').replace('MUSIC', 'MUSIC') for c in cols])
hdr = r'case ($\rho$, dB) & CRB & ' + ' & '.join([r'\rotatebox{90}{' + c + '}' for c in cols]) + r' & \rotatebox{90}{\textbf{SMILE}} & \rotatebox{90}{gain} \\'
wr = {k: max(summary[sc]['r'][k] / summary[sc]['crb'] for sc in SC) for k in cols + ['SMILE']}
bw_ = min(wr.values())
fw = lambda x: '%.2f' % x if x < 9.995 else '%.1f' % x
wcells = [(r'\textbf{%s}' % fw(wr[k])) if wr[k] <= bw_ + 1e-12 else fw(wr[k]) for k in cols + ['SMILE']]
bb_w = min(cols, key=lambda k: wr[k])
rows.append(r'\midrule')
rows.append(r'worst/CRB & -- & ' + ' & '.join(wcells) + f" & {wr[bb_w] / wr['SMILE']:.1f} \\\\")
mac('worstratioSmile', wr['SMILE'], '{:.2f}'); mac('worstratioBest', wr[bb_w], '{:.2f}'); mac('worstratioBestName', bb_w)
mac('worstratioGain', wr[bb_w] / wr['SMILE'], '{:.0f}')
mac('worstratioPct', max(1, round(100 * (wr['SMILE'] - 1))), '{:d}')
with open(f'{TEX}/tab_main.tex', 'w') as f:
    f.write(r'\begin{tabular}{l c ' + 'c' * len(cols) + r' c c}' + '\n\\toprule\n' + hdr + '\n\\midrule\n' + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n')
for s, v in summary.items():
    key = s.replace(' ', '').replace('-', 'm')
    mac(f'smile{key}', v['r']['SMILE']); mac(f'music{key}', v['r']['MUSIC']); mac(f'best{key}', v['r'][v['best']])
    mac(f'bestname{key}', v['best']); mac(f'crb{key}', v['crb']); mac(f'gain{key}', v['r'][v['best']] / v['r']['SMILE'], '{:.1f}')
    mac(f'esprit{key}', v['r']['ESPRIT'])
json.dump({s: dict(r=v['r'], crb=v['crb'], best=v['best'], win=v['win']) for s, v in summary.items()}, open(f'{RES}/summary_main.json', 'w'), indent=1)
# runtime
Tm = {}
for s in SC:
    _, _, _, T = load('main', s)
    for k, v in T.items(): Tm.setdefault(k, []).append(v)
with open(f'{TEX}/tab_time.tex', 'w') as f:
    ks = [k for k in cols + ['SMILE'] if k in Tm]
    ORD = {'ANM-AS': 'adaptive', 'Pavel-FBSS': '3 (fixed)', 'FTMR-AS': '3 (fixed)', 'StructCov-AS': 'MDL, $\\le3$', 'SMILE': 'MDL, $\\le3$'}
    f.write(r'\begin{tabular}{l' + 'c' * 2 + '}\n\\toprule\nmethod & time (ms) & order assumed \\\\\n\\midrule\n')
    for k in ks:
        f.write(f"{k if k!='SMILE' else r'\textbf{SMILE}'} & {1000*np.mean(Tm[k]):.1f} & {ORD.get(k, '1')} \\\\\n")
    f.write('\\bottomrule\n\\end{tabular}\n')
    mac('timesmile', 1000 * np.mean(Tm['SMILE']), '{:.0f}')
# ------------------------------------------------------------ sweeps
def sweep(exp, keys):
    out = {k: [] for k in PLOT}; crb = []; xs = []
    for key in keys:
        if not os.path.exists(f'{RES}/{exp}__{key}.npz'): continue
        E, c, d, _ = load(exp, key); xs.append(float(key)); crb.append(c)
        for k in PLOT: out[k].append(rmse(E[k]) if k in E else np.nan)
    return np.array(xs), {k: np.array(v) for k, v in out.items()}, np.array(crb)
def plot_sweep(ax, xs, out, crb, logx=False):
    for k in PLOT:
        if np.all(np.isnan(out[k])): continue
        ax.plot(xs, out[k], **style(k))
    ax.plot(xs, crb, **style('CRB'))
    ax.set_yscale('log')
    if logx: ax.set_xscale('log')
def legend_below(fig, ax, ncol=3, off=-0.2):
    h, l = ax.get_legend_handles_labels()
    ax.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, off), ncol=ncol, fontsize=6.2)
figs = {}
xs, out, crb = sweep('rho', ['-40', '-35', '-30', '-25', '-20', '-15', '-10', '-6', '-3', '-1'])
if len(xs):
    fig, ax = plt.subplots(figsize=(W1, 2.9)); plot_sweep(ax, xs, out, crb)
    ax.set_xlabel(r'spoofer-to-signal ratio $\rho$ (dB)'); ax.set_ylabel('RMSE (deg)')
    legend_below(fig, ax); fig.savefig(f'{TEX}/figs/fig_rho.pdf'); fig.savefig(f'{TEX}/figs/fig_rho.png', dpi=170)
    for i, x in enumerate(xs): MAC[f'rhoSmile{int(-x)}'] = f"{out['SMILE'][i]:.3f}"
xs, out, crb = sweep('delta', ['0.15', '0.25', '0.35', '0.5', '0.66', '0.8', '1.0', '1.25', '1.5', '2.0', '2.5', '3.0'])
if len(xs):
    fig, ax = plt.subplots(figsize=(W1, 2.9)); plot_sweep(ax, xs, out, crb)
    ax.set_xlabel(r'spoofer offset $\delta$ / beamwidth'); ax.set_ylabel('RMSE (deg)')
    legend_below(fig, ax); fig.savefig(f'{TEX}/figs/fig_delta.pdf'); fig.savefig(f'{TEX}/figs/fig_delta.png', dpi=170)
    worst = {k: np.nanmax(out[k]) for k in PLOT if not np.all(np.isnan(out[k]))}
    for k, v in worst.items(): MAC['worstdelta' + k.replace('-', '').replace(' ', '')] = f'{v:.3f}'
xs, out, crb = sweep('snr', ['-5', '0', '5', '10', '15', '20'])
xs2, out2, crb2 = sweep('snrclean', ['-5', '0', '5', '10', '15', '20'])
if len(xs) and len(xs2):
    fig, axs = plt.subplots(2, 1, figsize=(W1, 3.75), sharex=True)
    plot_sweep(axs[0], xs, out, crb); axs[0].set_ylabel('RMSE (deg)'); axs[0].set_title(r'(a) coherent spoofer, $\rho=-6$ dB', fontsize=7.5)
    plot_sweep(axs[1], xs2, out2, crb2); axs[1].set_ylabel('RMSE (deg)'); axs[1].set_title('(b) attack-free', fontsize=7.5)
    axs[1].set_xlabel('SNR (dB)'); _h, _l = axs[0].get_legend_handles_labels()
    axs[1].legend(_h, _l, loc='upper center', bbox_to_anchor=(0.5, -0.36), ncol=3, fontsize=6.2)
    fig.tight_layout(h_pad=0.6); fig.savefig(f'{TEX}/figs/fig_snr.pdf'); fig.savefig(f'{TEX}/figs/fig_snr.png', dpi=170)
xs, out, crb = sweep('N', ['25', '50', '100', '200', '500', '1000'])
if len(xs):
    fig, ax = plt.subplots(figsize=(W1, 2.9)); plot_sweep(ax, xs, out, crb, logx=True)
    ax.set_xlabel('snapshots $N$'); ax.set_ylabel('RMSE (deg)')
    legend_below(fig, ax); fig.savefig(f'{TEX}/figs/fig_N.pdf'); fig.savefig(f'{TEX}/figs/fig_N.png', dpi=170)
    MAC['NsmileThousand'] = f"{out['SMILE'][-1]:.3f}"; MAC['NmusicThousand'] = f"{out['MUSIC'][-1]:.3f}"; MAC['NcrbThousand'] = f'{crb[-1]:.3f}'
# ------------------------------------------------------------ combined sweep figures (paper)
def _combo(fn, specs):
    fig, axs = plt.subplots(2, 1, figsize=(W1, 3.95))
    for ax, (title, xs_, out_, crb_, logx, xlabel) in zip(axs, specs):
        plot_sweep(ax, xs_, out_, crb_, logx=logx); ax.set_ylabel('RMSE (deg)')
        ax.set_title(title, fontsize=7.5); ax.set_xlabel(xlabel, fontsize=7.5, labelpad=1)
    legend_below(fig, axs[1], off=-0.42)
    fig.tight_layout(h_pad=0.5); fig.savefig(f'{TEX}/figs/{fn}.pdf'); fig.savefig(f'{TEX}/figs/{fn}.png', dpi=170)
_r = sweep('rho', ['-40', '-35', '-30', '-25', '-20', '-15', '-10', '-6', '-3', '-1'])
_d = sweep('delta', ['0.15', '0.25', '0.35', '0.5', '0.66', '0.8', '1.0', '1.25', '1.5', '2.0', '2.5', '3.0'])
if len(_r[0]) and len(_d[0]):
    _combo('fig_rho_delta', [(r'(a) coherent spoofer at $\delta^\star$', *_r, False, r'spoofer-to-signal ratio $\rho$ (dB)'),
                             (r'(b) coherent spoofer at $\rho=-6$ dB', *_d, False, r'spoofer offset $\delta$ / beamwidth')])
_n = sweep('N', ['25', '50', '100', '200', '500', '1000'])
# ------------------------------------------------------------ detection
if os.path.exists(f'{RES}/main__clean.npz'):
    _s0 = f'{RES}/smile__main__clean.npz'
    l0 = np.load(_s0)['lbf0'] if os.path.exists(_s0) else np.load(f'{RES}/main__clean.npz')['x_lbf0']
    for pfa in (0.01, 0.1): MAC[f'thr{int(pfa*100)}'] = f'{np.quantile(l0, 1 - pfa):.2f}'
    keys = ['-40', '-35', '-30', '-25', '-20', '-15', '-10', '-6', '-3', '-1']
    rs, pd1, pd10, pa = [], [], [], []
    for k in keys:
        fn = f'{RES}/rho__{k}.npz'
        if not os.path.exists(fn): continue
        _s = f'{RES}/smile__rho__{k}.npz'
        l = np.load(_s)['lbf0'] if os.path.exists(_s) else np.load(fn)['x_lbf0']; rs.append(float(k))
        pd1.append(np.mean(l > np.quantile(l0, 0.99))); pd10.append(np.mean(l > np.quantile(l0, 0.90)))
        pa.append(np.mean(1 / (1 + np.exp(-np.clip(l - KAPPA * np.log(200), -60, 60)))))
    if rs:
        fig, (ax, ax2) = plt.subplots(2, 1, figsize=(W1, 3.45), sharex=False)
        ax.plot(rs, pd1, color=COL['SMILE'], marker='o', label=r'$P_D$ at $P_{FA}=1\%$')
        ax.plot(rs, pd10, color=COL['SMILE'], marker='s', ls='--', mfc='white', label=r'$P_D$ at $P_{FA}=10\%$')
        ax.plot(rs, pa, color='#555', marker='^', ls=':', label=r'mean $P_{\rm att}$ (no threshold)')
        ax.set_xlabel(r'spoofer-to-signal ratio $\rho$ (dB)'); ax.set_ylabel('probability'); ax.set_ylim(-0.03, 1.03)
        ax.legend(loc='upper left', fontsize=6.2)
        ax.set_title('(a) detection by the Bayes factor', fontsize=7.5)
        gx, gm, gs = [], [], []
        for k in keys:
            fn = f'{RES}/rho__{k}.npz'
            if os.path.exists(fn):
                _s = f'{RES}/smile__rho__{k}.npz'
                g = np.load(_s)['gamma'] if os.path.exists(_s) else np.load(fn)['x_gamma']
                gx.append(float(k)); gm.append(np.median(g)); gs.append(np.quantile(g, [0.1, 0.9]))
        for k in ['0', '3']:
            fn = f'{RES}/beyond__{k}.npz'
            if os.path.exists(fn):
                _s = f'{RES}/smile__beyond__{k}.npz'
                g = np.load(_s)['gamma'] if os.path.exists(_s) else np.load(fn)['gamma']; gx.append(float(k)); gm.append(np.median(g)); gs.append(np.quantile(g, [0.1, 0.9]))
        gs = np.array(gs)
        ax2.fill_between(gx, gs[:, 0], gs[:, 1], color=COL['SMILE'], alpha=0.2, lw=0, label='10--90% range')
        ax2.plot(gx, gm, color=COL['SMILE'], marker='o', label=r'median $\gamma$')
        ax2.plot(gx, [10 ** (x / 10) if x < 0 else 1 / 10 ** (x / 10) for x in gx], color='#555', ls='--', lw=0.9, label=r'$\min(\rho,1/\rho)$')
        ax2.axhline(1, color='#c62828', lw=0.8); ax2.text(-39, 0.33, r'boundary $\gamma=1$', fontsize=6.5, color='#c62828')
        ax2.set_yscale('log'); ax2.set_ylim(1e-4, 2)
        ax2.set_xlabel(r'spoofer-to-signal ratio $\rho$ (dB)'); ax2.set_ylabel(r'margin $\gamma$'); ax2.legend(loc='lower right', fontsize=6.2)
        ax2.set_title(r'(b) certificate $\gamma$ (atom-power ratio)', fontsize=7.5)
        ax.set_xlabel('')
        fig.tight_layout(h_pad=0.6)
        fig.savefig(f'{TEX}/figs/fig_detect.pdf'); fig.savefig(f'{TEX}/figs/fig_detect.png', dpi=170)
        MAC['pdTwenty'] = f'{pd1[rs.index(-20.0)]:.2f}' if -20.0 in rs else 'NA'
        MAC['pdFifteen'] = f'{pd1[rs.index(-15.0)]:.2f}' if -15.0 in rs else 'NA'
        MAC['pfaEmp'] = f"{np.mean(1/(1+np.exp(-np.clip(l0-KAPPA*np.log(200),-60,60))) > 0.5):.3f}"
        MAC['pdThirty'] = f'{pd1[rs.index(-30.0)]:.2f}' if -30.0 in rs else 'NA'
        MAC['pdTwentyfive'] = f'{pd1[rs.index(-25.0)]:.2f}' if -25.0 in rs else 'NA'
# ------------------------------------------------------------ adaptive attacker / M sweep / beyond
AD = sorted(glob.glob(f'{RES}/adapt__*.npz'))
if AD:
    ME = ['MUSIC', 'root-MUSIC', 'ESPRIT', 'MDL-MUSIC', 'FBSS-AS', 'Tyler-MUSIC', 'SBL-AS', 'IAA-AS', 'ANM-AS', 'SMILE']
    worst = {k: (0, '') for k in ME}; mean = {k: [] for k in ME}
    ME = [k for k in BASE + ['SMILE']]
    worst = {k: (0, '') for k in ME}; mean = {k: [] for k in ME}
    for fn in AD:
        d = dict(np.load(fn)); key = os.path.basename(fn)[7:-4]
        nfn = f'{RES}/new__adapt__{key}.npz'
        if os.path.exists(nfn): d.update({k: v for k, v in np.load(nfn).items()})
        sfn = f'{RES}/smile__adapt__{key}.npz'
        if os.path.exists(sfn): d['e_SMILE'] = np.load(sfn)['e']
        for k in ME:
            if 'e_' + k not in d: continue
            r = rmse(d['e_' + k]); mean[k].append(r)
            if r > worst[k][0]: worst[k] = (r, key)
    ME = [k for k in ME if mean[k]]
    with open(f'{TEX}/tab_adapt.tex', 'w') as f:
        f.write('\\begin{tabular}{lccc}\n\\toprule\nmethod & worst RMSE & attacker choice $(\\delta/\\text{bw},\\psi)$ & mean RMSE \\\\\n\\midrule\n')
        best = min(worst[k][0] for k in ME)
        for k in ME:
            r, key = worst[k]; dd, ps = key.split('_'); psd = {'0.000': '$0$', '0.785': '$\\pi/4$', '1.571': '$\\pi/2$'}.get(ps, ps)
            v = f'{r:.3f}'; v = '\\textbf{' + v + '}' if r <= best + 1e-12 else v
            f.write(f"{k if k != 'SMILE' else '\\textbf{SMILE}'} & {v} & $({dd},\\,${psd}$)$ & {np.mean(mean[k]):.3f} \\\\\n")
        f.write('\\bottomrule\n\\end{tabular}\n')
    mac('adaptSmile', worst['SMILE'][0]); mac('adaptMusic', worst['MUSIC'][0])
    bb = min([k for k in ME if k != 'SMILE'], key=lambda k: worst[k][0]); mac('adaptBestName', bb); mac('adaptBest', worst[bb][0])
    mac('adaptGain', worst[bb][0] / worst['SMILE'][0], '{:.1f}')
    bm = min([k for k in ME if k != 'SMILE'], key=lambda k: np.mean(mean[k]))
    mac('adaptMeanSmile', np.mean(mean['SMILE'])); mac('adaptMeanBest', np.mean(mean[bm])); mac('adaptMeanBestName', bm)
    # cell-by-cell significance against the best baseline of each cell (paired bootstrap)
    nW = nT = nL = 0
    for fn in AD:
        key = os.path.basename(fn)[7:-4]; d = dict(np.load(fn))
        nfn = f'{RES}/new__adapt__{key}.npz'
        if os.path.exists(nfn): d.update({k: v for k, v in np.load(nfn).items()})
        afn = f'{RES}/anm__adapt__{key}.npz'
        if os.path.exists(afn): d['e_ANM-AS'] = np.load(afn)['e']
        es = np.load(f'{RES}/smile__adapt__{key}.npz')['e']
        bk = min([k for k in BASE if 'e_' + k in d], key=lambda k: rmse(d['e_' + k]))
        pw = boot_win(es, d['e_' + bk]); nW += pw >= 0.95; nL += pw <= 0.05; nT += 0.05 < pw < 0.95
    mac('adaptWins', str(nW)); mac('adaptTies', str(nT)); mac('adaptLosses', str(nL))
if os.path.exists(f'{RES}/lecam.json'):
    mac('lecamBound', json.load(open(f'{RES}/lecam.json'))['bound_deg'], '{:.2f}')
MS = [m for m in [8, 12, 16, 24, 32]]
pts = {}
for m in MS:
    fn = f'{RES}/M__{m}.npz' if m != 16 else f'{RES}/rho__-10.npz'
    if os.path.exists(fn): pts[m] = fn
if len(pts) >= 3:
    fig, ax = plt.subplots(figsize=(W1, 2.9)); xs = sorted(pts)
    for k in PLOT:
        ys = []
        for m in xs:
            d = dict(np.load(pts[m]))
            if m == 16:
                E, c, _, _ = load('rho', '-10'); ys.append(rmse(E[k]) if k in E else np.nan)
            else:
                nfn = f'{RES}/new__M__{m}.npz'
                if os.path.exists(nfn): d.update({kk: v for kk, v in np.load(nfn).items()})
                sfn = f'{RES}/smile__M__{m}.npz'
                if os.path.exists(sfn): d['e_SMILE'] = np.load(sfn)['e']
                ys.append(rmse(d['e_' + k]) if 'e_' + k in d else np.nan)
        ax.plot(xs, ys, **style(k))
    cr = []
    for m in xs:
        cr.append(float(np.load(pts[m])['crb']))
    ax.plot(xs, cr, **style('CRB'))
    ax.set_xscale('log', base=2); ax.set_yscale('log'); ax.set_xticks(xs); ax.set_xticklabels([str(x) for x in xs])
    ax.set_xlabel('number of sensors $M$'); ax.set_ylabel('RMSE (deg)')
    legend_below(fig, ax); fig.savefig(f'{TEX}/figs/fig_M.pdf'); fig.savefig(f'{TEX}/figs/fig_M.png', dpi=170)
    _m = {k: [] for k in PLOT}
    for k in PLOT:
        for m in xs:
            d = dict(np.load(pts[m]))
            if m == 16:
                E, c, _, _ = load('rho', '-10'); _m[k].append(rmse(E[k]) if k in E else np.nan)
            else:
                nfn = f'{RES}/new__M__{m}.npz'
                if os.path.exists(nfn): d.update({kk: v for kk, v in np.load(nfn).items()})
                sfn = f'{RES}/smile__M__{m}.npz'
                if os.path.exists(sfn): d['e_SMILE'] = np.load(sfn)['e']
                _m[k].append(rmse(d['e_' + k]) if 'e_' + k in d else np.nan)
    _m = {k: np.array(v) for k, v in _m.items()}
    fig, axs = plt.subplots(2, 1, figsize=(W1, 3.95))
    plot_sweep(axs[0], *_n, logx=True); axs[0].set_title(r'(a) snapshots, $\rho=-6$ dB', fontsize=7.5)
    axs[0].set_xlabel('snapshots $N$', fontsize=7.5, labelpad=1); axs[0].set_ylabel('RMSE (deg)')
    plot_sweep(axs[1], np.array(xs, float), _m, np.array(cr)); axs[1].set_xscale('log', base=2)
    axs[1].set_xticks(xs); axs[1].set_xticklabels([str(x) for x in xs]); axs[1].minorticks_off()
    axs[1].set_title(r'(b) sensors, $\rho=-10$ dB, $\delta=0.66$ beamwidth', fontsize=7.5)
    axs[1].set_xlabel('number of sensors $M$', fontsize=7.5, labelpad=1); axs[1].set_ylabel('RMSE (deg)')
    legend_below(fig, axs[1], off=-0.42)
    fig.tight_layout(h_pad=0.5); fig.savefig(f'{TEX}/figs/fig_N_M.pdf'); fig.savefig(f'{TEX}/figs/fig_N_M.png', dpi=170)
for k in ['0', '3']:
    fn = f'{RES}/beyond__{k}.npz'
    if os.path.exists(fn):
        d = dict(np.load(fn)); sfn = f'{RES}/smile__beyond__{k}.npz'
        if os.path.exists(sfn): d['e_SMILE'] = np.load(sfn)['e']; d['gamma'] = np.load(sfn)['gamma']
        mac('beyondGamma' + k, float(np.median(d['gamma'])), '{:.2f}')
        mac('beyondSmile' + k, rmse(d['e_SMILE']), '{:.2f}'); mac('beyondMusic' + k, rmse(d['e_MUSIC']), '{:.2f}')

# kappa sensitivity on the main trials (same parts, only the Occam constant changes)
KAPS = [(0.5, '0.5'), (0.75, '0.75'), (1.0, '1 (BIC)'), (1.5, '1.5')]
KC = [('clean', 'attack-free'), ('coh -30', '$-30$ dB'), ('coh -25', '$-25$ dB'), ('coh -6', '$-6$ dB')]
if all(os.path.exists(f'{RES}/smile__main__{o}.npz') for o, _ in KC):
    SK = {o: np.load(f'{RES}/smile__main__{o}.npz') for o, _ in KC}
    with open(f'{TEX}/tab_kappa.tex', 'w') as f:
        f.write('\\begin{tabular}{c' + 'c' * len(KC) + '}\n\\toprule\n$\\kappa$ & ' + ' & '.join(l for _, l in KC) + ' \\\\\n\\midrule\n')
        for k, lab in KAPS:
            f.write(lab + ' & ' + ' & '.join(f"{rmse(SK[o]['e_kappa' + str(k)]):.4f}" for o, _ in KC) + ' \\\\\n')
        f.write('\\bottomrule\n\\end{tabular}\n')
    for k, _ in KAPS:
        mac(f'kapClean{k}', rmse(SK['clean'][f'e_kappa{k}']), '{:.4f}'); mac(f'kapThirty{k}', rmse(SK['coh -30'][f'e_kappa{k}']), '{:.4f}')

AB2 = sorted(glob.glob(f'{RES}/abl2__*.npz'))
if AB2:
    order2 = ['clean', 'coh -30', 'coh -25', 'coh -6', 'partial -6', 'two-ant -6', 'incoh -6', 'quad']
    SH2 = {'clean': 'clean', 'coh -30': '$-30$', 'coh -25': '$-25$', 'coh -6': '$-6$', 'partial -6': 'partial', 'two-ant -6': 'two', 'incoh -6': 'incoherent', 'quad': 'quadrature'}
    D2 = {o: dict(np.load(f'{RES}/abl2__{o}.npz')) for o in order2 if os.path.exists(f'{RES}/abl2__{o}.npz')}
    rows2 = [('full', 'SMILE (full)'), ('no_FB', 'no forward-backward'), ('no_coherence_test', 'no coherence test'),
             ('no_correlation', 'fusion ignoring $c$'), ('no_fusion', 'no fusion (model averaging)'),
             ('profile', 'profile instead of integrate'), ('no_identif_prior', 'no identifiability prior'),
             ('single_stage', 'single stage ($k\\le2$)'), ('no_Bayes_factor', 'no Bayes factor ($P_{\\rm att}=1$)')]
    with open(f'{TEX}/tab_ablation.tex', 'w') as f:
        f.write('\\begin{tabular}{l' + 'c' * len(D2) + '}\n\\toprule\nvariant & ' + ' & '.join(SH2[o] for o in D2) + ' \\\\\n\\midrule\n')
        for k, lab in rows2:
            f.write(lab + ' & ' + ' & '.join(f'{1000 * rmse(D2[o][k]):.1f}' for o in D2) + ' \\\\\n')
        f.write('\\bottomrule\n\\end{tabular}\n')

with open(f'{TEX}/numbers.tex', 'w') as f:
    for k, v in MAC.items():
        f.write(f'\\newcommand{{\\{_nm(k)}}}{{{v}}}\n')
print(json.dumps({s: (round(v['r']['SMILE'], 3), v['best'], round(v['r'][v['best']], 3), round(v['win'], 3)) for s, v in summary.items()}, indent=0))
