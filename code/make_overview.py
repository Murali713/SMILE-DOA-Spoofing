"""Table II, overview (two-column): every method on every experiment cell of the paper.
Accuracy per scenario family (geometric mean of RMSE/CRB over the family's cells),
pooled reliability over all attacked trials, worst, near-efficient and best cells, and outputs.
Writes ../tex/tab_overview.tex and ../tex/numbers_overview.tex."""
import numpy as np, glob, os
from rio import load, rmse, BASE, OLD
from paths import RES, TEX
ORDER = [('Classical subspace', ['MUSIC', 'root-MUSIC', 'MDL-MUSIC', 'Tyler-MUSIC', 'ESPRIT']),
         ('Coherent-source and sparse', ['FBSS-AS', 'IAA-AS', 'SBL-AS', 'ANM-AS']),
         ('Recent coherent-source', ['Pavel-FBSS', 'FTMR-AS', 'StructCov-AS']),
         ('Proposed', ['SMILE'])]
METH = [m for _, g in ORDER for m in g]
NAME = {'ESPRIT': 'LS-ESPRIT'}
def keys(ex):
    return sorted([os.path.basename(f)[len(ex) + 2:-4] for f in glob.glob(f'{RES}/{ex}__*.npz')],
                  key=lambda s: [float(x) for x in s.split('_')])
FAM = [('attack-free', [('main', 'clean')] + [('snrclean', k) for k in keys('snrclean')]),
       (r'power $\rho$', [('rho', k) for k in keys('rho')]),
       (r'offset $\delta$', [('delta', k) for k in keys('delta')]),
       ('SNR', [('snr', k) for k in keys('snr')]),
       (r'snapshots $N$', [('N', k) for k in keys('N')]),
       (r'sensors $M$', [('M', k) for k in keys('M')]),
       ('attack types', [('main', k) for k in ['side -6', 'incoh -6', 'partial -6', 'two-ant -6']]),
       ('adaptive', [('adapt', k) for k in keys('adapt')])]
cells, ratio, err, tim = [], {}, {}, {m: [] for m in METH}
for f, cl in FAM:
    for ex, k in cl:
        E, crb, d, T = load(ex, k)
        c = (f, ex, k); cells.append(c)
        for m in METH:
            ratio[c, m] = rmse(E[m]) / crb
            err[c, m] = np.abs(E[m]) / crb
            if ex == 'main' and m in T: tim[m].append(T[m] * 1e3)
att = [c for c in cells if c[0] != 'attack-free']
ntr = sum(len(err[c, 'SMILE']) for c in cells); ntr_att = sum(len(err[c, 'SMILE']) for c in att)
gm = {(f, m): np.exp(np.mean([np.log(ratio[c, m]) for c in cells if c[0] == f])) for f, _ in FAM for m in METH}
S2 = {m: 100 * np.mean(np.concatenate([err[c, m] for c in att]) <= 2) for m in METH}
P95 = {m: np.percentile(np.concatenate([err[c, m] for c in att]), 95) for m in METH}
near = {m: sum(ratio[c, m] <= 1.2 for c in cells) for m in METH}
best = {m: 0 for m in METH}
for c in cells: best[min(METH, key=lambda m: ratio[c, m])] += 1
rt = {m: np.mean(tim[m]) for m in METH}
# ---------------------------------------------------------------- LaTeX
worst = {m: max(ratio[c, m] for c in cells) for m in METH}
def f2(x): return f'{x:.2f}' if x < 9.995 else (f'{x:.1f}' if x < 99.95 else f'{x:.0f}')
H = lambda *w: r'\hd{' + r'\\'.join(w) + '}'
FH = [H('attack-', 'free', '(7)'), H('power', r'$\rho$', '(10)'), H('offset', r'$\delta$', '(12)'), H('SNR', '', '(6)'),
      H('snap-', r'shots $N$', '(6)'), H('sensors', r'$M$', '(4)'), H('attack', 'types', '(4)'), H('adap-', 'tive', '(18)')]
assert [len(cl) for _, cl in FAM] == [7, 10, 12, 6, 6, 4, 4, 18]
MH = [H(r'$|e|\le2\sigma$', r'(\%)'), H(r'$95$th', 'percentile', r'of $|e|/\sigma$'), H('worst', 'cell'),
      H(r'cells', r'$\le1.2$'), H('best', 'cells'), H('attack', 'test')]
nf = len(FAM)
L = [r'\begin{tabular}{@{}l' + 'c' * nf + '|ccccc|c@{}}', r'\toprule',
     r' & \multicolumn{%d}{c|}{geometric mean of RMSE/CRB per scenario family (number of cells)} & \multicolumn{5}{c|}{all %d cells, %d attacked (%s trials)} & \\'
     % (nf, len(cells), len(att), f'{ntr_att:,}'.replace(',', '{,}')),
     r'\cmidrule(lr){2-%d}\cmidrule(lr){%d-%d}' % (nf + 1, nf + 2, nf + 6),
     'method & ' + ' & '.join(FH + MH) + r' \\', r'\midrule']
for gi, (gname, g) in enumerate(ORDER):
    if gi: L.append(r'\midrule')
    L.append(r'\multicolumn{%d}{@{}l}{\emph{%s}} \\' % (nf + 7, gname))
    for m in g:
        row = [NAME.get(m, m) if m != 'SMILE' else r'\textbf{SMILE}']
        for f, _ in FAM:
            v = gm[(f, m)]; bst = min(gm[(f, x)] for x in METH)
            s = f2(v); row.append(r'\textbf{%s}' % s if f2(v) == f2(bst) else s)
        for D, fmt, hi in [(S2, '{:.1f}', True), (P95, None, False), (worst, None, False), (near, '{:d}', True), (best, '{:d}', True)]:
            v = D[m]; b = max(D.values()) if hi else min(D.values())
            s = fmt.format(v) if fmt else f2(v); bs = fmt.format(b) if fmt else f2(b)
            row.append(r'\textbf{%s}' % s if s == bs else s)
        row.append(r'\checkmark' if m == 'SMILE' else '--')
        L.append(' & '.join(row) + r' \\')
L += [r'\bottomrule', r'\end{tabular}']
open(f'{TEX}/tab_overview.tex', 'w').write('\n'.join(L) + '\n')
b2 = max((x for x in METH if x != 'SMILE'), key=lambda m: S2[m])
bp = min((x for x in METH if x != 'SMILE'), key=lambda m: P95[m])
bn = max((x for x in METH if x != 'SMILE'), key=lambda m: near[m])
mac = {'ovCells': len(cells), 'ovAtt': len(att), 'ovTrials': f'{ntr:,}'.replace(',', '{,}'), 'ovTrialsAtt': f'{ntr_att:,}'.replace(',', '{,}'),
       'ovSsmile': f'{S2["SMILE"]:.1f}', 'ovSbest': f'{S2[b2]:.1f}', 'ovSbestName': b2,
       'ovPsmile': f2(P95['SMILE']), 'ovPbest': f2(P95[bp]), 'ovPbestName': bp,
       'ovNsmile': near['SMILE'], 'ovNbest': near[bn], 'ovNbestName': bn,
       'ovBestSmile': best['SMILE'], 'ovMethods': len(METH) - 1,
       'ovWsmile': f2(worst['SMILE']), 'ovWbest': f2(min(worst[m] for m in METH if m != 'SMILE')),
       'ovWbestName': min((m for m in METH if m != 'SMILE'), key=lambda m: worst[m])}
attf = [f for f, _ in FAM if f != 'attack-free']
sm = [gm[(f, 'SMILE')] for f in attf]; bb = [min(gm[(f, m)] for m in METH if m != 'SMILE') for f in attf]
gap = {c: 100 * (ratio[c, 'SMILE'] / min(ratio[c, m] for m in METH) - 1) for c in cells}
lost = [c for c in cells if gap[c] > 0]
big = sorted(lost, key=lambda c: -gap[c])[:2]
assert big[0][1:] == ('rho', '-35') and big[1][1] == 'adapt'
mac.update({'ovFamSmileMin': f2(min(sm)), 'ovFamSmileMax': f2(max(sm)), 'ovFamBestMin': f2(min(bb)), 'ovFamBestMax': f2(max(bb)),
            'ovLost': len(lost), 'ovLostMax': f'{max(gap[c] for c in lost if c not in big):.1f}',
            'ovLostRho': f'{gap[big[0]]:.0f}', 'ovLostAdapt': f'{gap[big[1]]:.1f}'})
open(f'{TEX}/numbers_overview.tex', 'w').write(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in mac.items()))
print(open(f'{TEX}/tab_overview.tex').read()); print(mac)
for f, _ in FAM:
    print(f'{f:16s}', ' '.join(f'{m[:7]}={gm[(f, m)]:.3f}' for m in METH))
print('best cells', best)
