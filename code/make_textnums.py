"""Every number quoted in the text of the results section, computed from the stored trials.
Writes ../tex/numbers_text.tex (LaTeX macros) and prints each value with its definition.
Run after make_results.py, make_overview.py and selfcheck.py."""
import numpy as np, json, os, glob
from rio import load, rmse, boot_win, BASE, OLD
from fig_results_io import load2
from paths import RES, TEX

MAC, LOG = {}, []
WORD = {0: 'no', 1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five', 6: 'six', 7: 'seven', 8: 'eight', 9: 'nine', 10: 'ten'}


def mac(name, val, note=''):
    MAC[name] = str(val); LOG.append(f'{name:22s} = {val!s:>10s}   {note}')


def pct(x):                      # percent with one decimal below 10, integer above
    return f'{x:.1f}' if abs(x) < 9.95 else f'{x:.0f}'


S = lambda ex, k: np.load(f'{RES}/smile__{ex}__{k}.npz')
ALL = OLD[:0] + ['MUSIC', 'root-MUSIC', 'MDL-MUSIC', 'Tyler-MUSIC', 'ESPRIT', 'FBSS-AS', 'IAA-AS', 'SBL-AS',
                  'ANM-AS', 'Pavel-FBSS', 'FTMR-AS', 'StructCov-AS']

# ------------------------------------------------------------------ trial counts
ntr = lambda ex, k: len(S(ex, k)['e'])
mac('nMain', ntr('main', 'clean'), 'trials per cell, main table')
mac('nRho', ntr('rho', '-10'), 'trials per cell, power sweep')
mac('nAdapt', ntr('adapt', '0.25_0.000'), 'trials per cell, adaptive attacker')
mac('nM', ntr('M', '8'), 'trials per cell, M sweep')
mac('nOther', ntr('delta', '1.0'), 'trials per cell, other sweeps')
assert ntr('snr', '10') == ntr('N', '200') == ntr('delta', '1.0') and ntr('main', 'clean') == ntr('rho', '-10')


def ci_half(e, B=2000, seed=1):
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(e), (B, len(e)))
    r = np.sqrt(np.mean(e[idx] ** 2, 1)); lo, hi = np.percentile(r, [2.5, 97.5]); return 50 * (hi - lo) / rmse(e)


hm = [ci_half(S('main', k)['e']) for k in ['clean', 'coh -30', 'coh -25', 'coh -20', 'coh -15', 'coh -6', 'coh -2', 'side -6', 'incoh -6', 'partial -6', 'two-ant -6']]
mac('ciMain', f'{np.median(hm):.0f}', f'median half-width of the 95% bootstrap interval of the SMILE RMSE, main cells (%) {np.round(hm, 1)}')
ha = [ci_half(S('adapt', os.path.basename(f)[14:-4])['e']) for f in glob.glob(f'{RES}/smile__adapt__*.npz')]
mac('ciAdapt', f'{np.median(ha):.0f}', 'same, adaptive cells (%)')

# ------------------------------------------------------------------ main table
SC = ['clean', 'coh -30', 'coh -25', 'coh -20', 'coh -15', 'coh -6', 'coh -2', 'side -6', 'incoh -6', 'partial -6', 'two-ant -6']
summ = json.load(open(f'{RES}/summary_main.json'))
wrM = max(summ[s]['r']['MUSIC'] / summ[s]['crb'] for s in SC)
mac('worstratioMusic', f'{wrM:.1f}', 'worst RMSE/CRB of MUSIC over the eleven scenarios')
wrb = {k: max(summ[s]['r'][k] / summ[s]['crb'] for s in SC) for k in BASE}
assert min(wrb.values()) > 4, wrb
ns = [s for s in SC if summ[s]['win'] < 0.95]
mac('mainNsCount', WORD[len(ns)], 'scenarios without significant gain: ' + ', '.join(ns))
assert ns == ['clean'], ns                                   # the text says: significant gain in every attacked scenario
Ecl, ccl, _, _ = load('main', 'clean')
rng_ = np.random.default_rng(3); n_ = len(Ecl['SMILE']); ix = rng_.integers(0, n_, (4000, n_))
rr_ = np.sqrt(np.mean(Ecl['MUSIC'][ix] ** 2, 1) / np.mean(Ecl['SMILE'][ix] ** 2, 1))
assert np.percentile(rr_, 2.5) < 1 < np.percentile(rr_, 97.5), 'clean-data difference to MUSIC is significant'
mac('cleanSmileMusic', f"{100 * (rmse(Ecl['SMILE']) / rmse(Ecl['MUSIC']) - 1):.1f}", 'SMILE above MUSIC in clean data (%), not significant')
mac('cleanSmileCrb', f"{100 * (rmse(Ecl['SMILE']) / ccl - 1):.0f}", 'SMILE above the CRB in clean data (%)')
import csv
cc = list(csv.reader(open(f'{RES}/cell_comparison.csv')))[1:]
lossc = sorted((r[1], r[2], r[5]) for r in cc if r[11] == 'loss')
assert lossc == sorted([('rho', '-40', 'IAA-AS'), ('rho', '-35', 'ESPRIT'), ('delta', '2.5', 'StructCov-AS'),
                        ('adapt', '2.5_0.000', 'StructCov-AS'), ('adapt', '2.5_0.785', 'StructCov-AS')]), lossc
assert all(float(r[6]) / float(r[4]) < 1.1 and float(r[7]) / float(r[4]) < 1.1 for r in cc if r[11] == 'loss' and r[2].startswith('2.5'))
E30, _, _, _ = load('main', 'coh -30')
gw = max(summ[s]['r'][summ[s]['best']] / summ[s]['r']['SMILE'] for s in ['side -6', 'incoh -6', 'partial -6'])
mac('gainWeakMax', f'{gw:.1f}', 'largest gain of SMILE for sidelobe, incoherent and partial spoofers')
assert all(abs(summ[s]['r']['SMILE'] / summ[s]['crb'] - 1) < 0.05 for s in ['side -6', 'incoh -6', 'partial -6'])
mac('mainThirtyPct', pct(100 * (rmse(E30['ESPRIT']) / rmse(E30['SMILE']) - 1)), 'ESPRIT / SMILE - 1 at -30 dB (%)')

# ------------------------------------------------------------------ phase diagram (exact covariances) and SMILE markers
z = np.load(f'{RES}/phase.npz'); D, RDB, H, KL, DI, N = z['D'], z['RDB'], z['H'], z['KL'], z['DI'], int(z['N'])
lnN = np.log(N); DS = 4.163 / 16 / (2 * np.pi / 16); j = np.argmin(abs(D - DS))
i = np.where(KL[:, j] >= lnN)[0][0]
T = np.log10((H ** 2 + 1) / DI ** 2)
mac('phaseBIC', f'{RDB[i]:.0f}', 'BIC detectability boundary at delta* (dB)')
mac('phaseTrust', f'{RDB[np.where(T[:, j] > 0)[0][0]]:.0f}', 'oracle trust/absorb boundary at delta* (dB)')
st = (KL < lnN) & (H >= 1) & (RDB[:, None] < 0)
mac('phaseBiasStar', f'{np.max(np.where(st[:, j], H[:, j], 0)):.1f}', 'largest stealthy bias at delta* (CRB std)')
mac('phaseBiasMax', f'{np.max(np.where(st, H, 0)):.0f}', 'largest stealthy bias over the plane (CRB std)')
dmax = D[np.unravel_index(np.argmax(np.where(st, H, 0)), H.shape)[1]]
LOG.append(f'   (largest stealthy bias at delta = {dmax:.2f} beamwidth)')
pd = {r: float(np.mean(S('rho', r)['P_attack'] > 0.5)) for r in ['-35', '-30', '-25']}
mac('pdEmpThirtyfive', f"{pd['-35']:.2f}", 'detection rate P_att>1/2 at -35 dB')
mac('pdEmpThirty', f"{pd['-30']:.2f}", 'detection rate at -30 dB')
mac('pdEmpTwentyfive', f"{pd['-25']:.2f}", 'detection rate at -25 dB')
lam = {r: float(np.mean(S('rho', r)['lam'])) for r in ['-40', '-35', '-30', '-25', '-20', '-15', '-10', '-6', '-3', '-1']}
mac('lamForty', f"{lam['-40']:.2f}", 'mean fusion weight at -40 dB')
mac('lamThirty', f"{lam['-30']:.2f}", 'mean fusion weight at -30 dB')
mac('lamTwentyfive', f"{lam['-25']:.2f}", 'mean fusion weight at -25 dB')
lhi = max(lam[r] for r in ['-15', '-10', '-6', '-3', '-1'])
mac('lamHigh', f'{np.ceil(lhi * 100) / 100:.2f}', f'upper bound of mean weight for rho >= -15 dB (max {lhi:.3f})')
mac('lamSide', f"{np.mean(S('delta', '2.5')['lam']):.2f}", 'mean fusion weight at 2.5 beamwidths (-6 dB)')

# ------------------------------------------------------------------ error distributions (Fig. 5)
SW = [('rho', ['-40', '-30', '-20', '-10', '-6', '-3']), ('delta', ['0.25', '0.5', '0.66', '1.0', '1.5', '2.5']),
      ('snr', ['-5', '0', '5', '10', '15', '20']), ('N', ['25', '50', '100', '200', '500', '1000']),
      ('M', ['8', '12', '16', '24', '32'])]


def errs(ex, k):
    if ex == 'M':
        if k == '16': E, c, _, _ = load('rho', '-10')
        else: E, c, _ = load2('M', k)
    else: E, c, _, _ = load(ex, k)
    return E, c


shift = {m: [] for m in ['SMILE', 'MUSIC', 'Pavel-FBSS', 'FTMR-AS']}; width = {m: [] for m in shift}; Nsh = []
for ex, ks in SW:
    for k in ks:
        E, c = errs(ex, k)
        for m in shift:
            z_ = E[m] / c; shift[m].append(abs(np.median(z_))); width[m].append(np.std(z_))
        if ex == 'N': Nsh.append(abs(np.median(E['MUSIC'] / c)))
mac('edSettings', len(shift['SMILE']), 'settings in panels (a)-(e)')
mac('edShiftSmile', f"{np.median(shift['SMILE']):.2f}", 'median |median error| of SMILE (CRB std)')
mac('edWidthSmile', f"{np.median(width['SMILE']):.2f}", 'median std of SMILE (CRB std)')
mac('edShiftMusic', f"{np.median(shift['MUSIC']):.0f}", 'median |median error| of MUSIC')
mac('edShiftMusicMax', f"{np.max(shift['MUSIC']):.0f}", 'largest |median error| of MUSIC')
mac('edShiftNlo', f'{Nsh[0]:.1f}', 'MUSIC shift at N = 25'); mac('edShiftNhi', f'{Nsh[-1]:.0f}', 'MUSIC shift at N = 1000')
mac('edWidthPavel', f"{np.median(width['Pavel-FBSS']):.1f}", 'median std of Pavel-FBSS (CRB std)')
mac('edWidthFTMR', f"{np.median(width['FTMR-AS']):.1f}", 'median std of FTMR-AS (CRB std)')
pool = {}
for m in shift:
    zz = np.concatenate([np.abs(load('main', s)[0][m]) / load('main', s)[1] for s in SC[1:]])
    pool[m] = 100 * np.mean(zz <= 2)
mac('edPoolSmile', f"{pool['SMILE']:.0f}", 'share within 2 std, main attacked scenarios pooled (%)')
mac('edPoolFTMR', f"{pool['FTMR-AS']:.0f}", ''); mac('edPoolPavel', f"{pool['Pavel-FBSS']:.0f}", '')
mac('edPoolMusic', f"{pool['MUSIC']:.0f}", '')

# ------------------------------------------------------------------ sweeps paragraph
ex_ = [100 * (rmse(load('rho', r)[0]['SMILE']) / load('rho', r)[1] - 1) for r in ['-25', '-20', '-15', '-10', '-6', '-3']]
mac('rhoWithin', f'{np.ceil(max(ex_)):.0f}', f'SMILE RMSE above CRB for -25..-3 dB, max (%) [{max(ex_):.2f}]')
E35, c35, _, _ = load('rho', '-35')
best35 = min(ALL, key=lambda m: rmse(E35[m]))
mac('rhoThirtyfiveName', best35, 'best method at -35 dB')
mac('rhoThirtyfivePct', f"{100 * (rmse(E35['SMILE']) / rmse(E35[best35]) - 1):.0f}", 'SMILE / best - 1 at -35 dB (%)')
mac('rhoThirtyfiveSig', f"{boot_win(E35[best35], E35['SMILE']):.3f}", 'bootstrap P(best < SMILE) at -35 dB')
Ec, cc, _, _ = load('main', 'clean')
mac('cleanBestAbove', f"{100 * (rmse(Ec[best35]) / cc - 1):.0f}", f'clean RMSE of {best35} above CRB (%)')
s1 = S('rho', '-1'); off = np.rad2deg(np.arcsin(np.sin(np.deg2rad(10)) + DS * 2 / 16) ) - 10
mac('rhoOneGamma', f"{np.median(s1['gamma']):.2f}", 'median margin at -1 dB')
mac('rhoOneSel', f"{100 * np.mean(np.abs(s1['e']) > off / 2):.0f}", f'share of trials at -1 dB with |e| > half the offset ({off:.2f} deg) (%)')
for d_ in ['1.5', '2.5']:
    E, c, _, _ = load('delta', d_)
    bk = min(ALL, key=lambda m: rmse(E[m]))
    g = 100 * (rmse(E['SMILE']) / rmse(E['StructCov-AS']) - 1)
    LOG.append(f'   delta {d_}: best {bk}, SMILE/StructCov-1 = {g:.2f}%, P(StructCov<SMILE) = {boot_win(E["StructCov-AS"], E["SMILE"]):.3f}')
    mac('sideStructPct' + {'1.5': 'A', '2.5': 'B'}[d_], f'{g:.0f}', f'SMILE/StructCov-AS - 1 at {d_} beamwidths (%)')
E1k, _, _, _ = load('N', '1000')
mac('NftmrThousand', f"{rmse(E1k['FTMR-AS']):.3f}", 'FTMR-AS RMSE at N = 1000 (deg)')

# ------------------------------------------------------------------ adaptive attacker
AK = sorted(os.path.basename(f)[7:-4] for f in glob.glob(f'{RES}/adapt__*.npz'))
wr = {}
for k in AK:
    E, c, _ = load2('adapt', k)
    for m in BASE + ['SMILE']: wr[m] = max(wr.get(m, 0), rmse(E[m]) / c)
mac('adWorstSmile', f"{wr['SMILE']:.1f}", 'worst RMSE/CRB of SMILE over the 18 cells')
rb = min(BASE, key=lambda m: wr[m])
mac('adWorstBestName', rb, ''); mac('adWorstBest', f'{wr[rb]:.1f}', 'most robust baseline, worst RMSE/CRB')
oth = [wr[m] for m in BASE if m != rb]
mac('adWorstOthLo', f'{min(oth):.0f}', 'other baselines, lowest worst ratio'); mac('adWorstOthHi', f'{max(oth):.0f}', 'highest')
loss = []
for k in AK:
    E, c, _ = load2('adapt', k)
    bk = min(BASE, key=lambda m: rmse(E[m]))
    if boot_win(E['SMILE'], E[bk]) <= 0.05: loss.append((k, bk, 100 * (rmse(E['SMILE']) / rmse(E[bk]) - 1)))
for l in loss: LOG.append(f'   adaptive loss: {l[0]} vs {l[1]}: {l[2]:.1f}%')
if loss:
    mac('adLossLo', f'{min(l[2] for l in loss):.0f}', ''); mac('adLossHi', f'{max(l[2] for l in loss):.0f}', '')

# ------------------------------------------------------------------ certificates
neg = S('main', 'clean')['P_attack']
for r, nm in [('-35', 'Thirtyfive'), ('-30', 'Thirty'), ('-25', 'Twentyfive')]:
    pos = S('rho', r)['P_attack']; th = np.r_[np.inf, np.sort(np.r_[neg, pos])[::-1], -np.inf]
    auc = np.trapezoid([np.mean(pos >= t) for t in th], [np.mean(neg >= t) for t in th])
    mac('auc' + nm, f'{auc:.2f}', f'ROC area at {r} dB')
mac('nRoc', len(neg), 'attack-free trials in the ROC')
zc = np.load(f'{RES}/selfcheck.npz'); tags, pr, ac = zc['tags'], zc['pred'], zc['act']


def boundary(t):
    ex, k = t.split('__')
    if ex == 'beyond': return None
    if ex == 'rho': return float(k) <= -25 or float(k) >= -1
    if ex == 'main': return k in ('coh -30', 'coh -25')
    if ex == 'delta': return float(k) <= 0.35
    if ex == 'snr': return float(k) <= 0
    if ex == 'adapt': return k.startswith('0.25')
    return False


B = [boundary(t) for t in tags]; keep = np.array([b is not None for b in B]); Bm = np.array([bool(b) for b in B])
reg = keep & ~Bm; rr = np.abs(pr[reg] / ac[reg] - 1)
mac('scCells', int(keep.sum()), 'cells in the self-check'); mac('scRegular', int(reg.sum()), 'cells away from boundaries')
mac('scWithin', f'{100 * np.mean(rr <= 0.2):.0f}', 'share of regular cells within 20% (%)')
mac('scMedian', f'{100 * np.median(rr):.0f}', 'median deviation in regular cells (%)')
mac('scOut', int((keep & Bm).sum()), 'cells near a boundary')
med = [np.median(np.abs(S('rho', r)['e'])) for r in ['-10', '-6', '-3']]
mac('gammaMedErr', f'{np.mean(med):.2f}', f'median |error| at -10, -6, -3 dB: {np.round(med, 3)}')
mac('gammaMid', f"{np.median(S('rho', '-3')['gamma']):.1f}", 'median margin at -3 dB')

# ------------------------------------------------------------------ ablation (Table IV) and Occam constant
AB = {o: dict(np.load(f'{RES}/abl2__{o}.npz')) for o in ['clean', 'coh -30', 'coh -25']}
r_ = lambda o, v: rmse(AB[o][v])
mac('abNoFusion', f"{100 * (r_('coh -25', 'no_fusion') / r_('coh -25', 'full') - 1):.0f}", 'model averaging, -25 dB (%)')
mac('abProfA', f"{100 * (r_('coh -30', 'profile') / r_('coh -30', 'full') - 1):.0f}", 'profile, -30 dB (%)')
mac('abProfB', f"{100 * (r_('coh -25', 'profile') / r_('coh -25', 'full') - 1):.0f}", 'profile, -25 dB (%)')
mac('abNoBFa', f"{100 * (1 - r_('coh -30', 'no_Bayes_factor') / r_('coh -30', 'full')):.0f}", 'P_att = 1 lowers -30 dB error by (%)')
mac('abNoBFb', f"{100 * (r_('clean', 'no_Bayes_factor') / r_('clean', 'full') - 1):.1f}", 'P_att = 1 raises clean error by (%)')
mac('nAbl', len(AB['clean']['full']), 'ablation trials')
SK = {o: np.load(f'{RES}/smile__main__{o}.npz') for o in ['clean', 'coh -30', 'coh -25', 'coh -6']}
kr = lambda o, k: rmse(SK[o]['e_kappa' + str(k)])
mac('kapLoThirty', pct(100 * (1 - kr('coh -30', 0.5) / kr('coh -30', 1.0))), 'kappa 0.5 lowers -30 dB error by (%)')
mac('kapLoClean', f"{100 * (kr('clean', 0.5) / kr('clean', 1.0) - 1):.1f}", 'kappa 0.5 raises clean error by (%)')
mac('kapHiThirty', pct(100 * (kr('coh -30', 1.5) / kr('coh -30', 1.0) - 1)), 'kappa 1.5 raises -30 dB error by (%)')
kv = max(abs(kr(o, k) / kr(o, 1.0) - 1) for o in ['coh -25', 'coh -6'] for k in (0.5, 0.75, 1.5))
mac('kapMax', f'{100 * kv:.1f}', 'largest change for rho >= -25 dB (%)')

open(f'{TEX}/numbers_text.tex', 'w').write(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in MAC.items()))
print('\n'.join(LOG))
