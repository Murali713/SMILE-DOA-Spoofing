"""Merge the extension chunks into the per-cell result files, in exactly the format written by the
released drivers at the new trial counts (exp.py / exp2.py base files, new__, anm__, parts__).
The stored first n_old trials are kept; the chunks supply trials [n_old, n_new)."""
import numpy as np, os, sys, glob, pickle, shutil
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'code'))
import extend_trials as X
import exp
RES = os.path.join(HERE, '..', 'results'); BK = os.path.join(HERE, '..', 'results_backup_short')
CLASSIC = list(exp.METHODS); RECENT = ['Pavel-FBSS', 'FTMR-AS', 'StructCov-AS']


def chunks(e, k, n_old, n_new):
    out = []
    for a in range(n_old, n_new, X.CHUNK):
        b = min(a + X.CHUNK, n_new); fn = f'{X.CH}/{e}__{k}__{a:05d}_{b:05d}.pkl'
        assert os.path.exists(fn), f'missing chunk {fn}'
        out.append(pickle.load(open(fn, 'rb')))
    return out


def wmean(t_old, n_old, t_new_sum, n_add):
    return (t_old * n_old + t_new_sum) / (n_old + n_add)


def merge(c):
    e, k, M, att, N, snr, n_old, n_new, th0, w0 = c
    C = chunks(e, k, n_old, n_new); n_add = n_new - n_old
    cat = lambda old, m: np.concatenate([old] + [ch['E'][m] for ch in C])
    tsum = lambda m: sum(ch['T'][m] for ch in C)
    os.makedirs(BK, exist_ok=True)
    for pat in [f'{e}__{k}.npz', f'new__{e}__{k}.npz', f'anm__{e}__{k}.npz', f'parts__{e}__{k}.pkl']:
        src = f'{RES}/{pat}'
        if os.path.exists(src) and not os.path.exists(f'{BK}/{pat}'): shutil.copy2(src, f'{BK}/{pat}')
    # base file
    d = dict(np.load(f'{BK}/{e}__{k}.npz'))
    out = {'crb': d['crb']}
    if e == 'adapt':
        out['M'] = d['M']
        for m in CLASSIC + ['ANM-AS']:
            assert len(d['e_' + m]) == n_old; out['e_' + m] = cat(d['e_' + m], m)
    else:
        out['N'] = d['N']; out['snr'] = d['snr']
        for m in CLASSIC:
            assert len(d['e_' + m]) == n_old; out['e_' + m] = cat(d['e_' + m], m)
            out['t_' + m] = wmean(float(d['t_' + m]), n_old, tsum(m), n_add)
        a = dict(np.load(f'{BK}/anm__{e}__{k}.npz')); assert len(a['e']) == n_old
        np.savez(f'{RES}/anm__{e}__{k}.npz', e=cat(a['e'], 'ANM-AS'), t=wmean(float(a['t']), n_old, tsum('ANM-AS'), n_add))
    np.savez(f'{RES}/{e}__{k}.npz', **out)
    # recent baselines
    nd = dict(np.load(f'{BK}/new__{e}__{k}.npz'))
    np.savez(f'{RES}/new__{e}__{k}.npz', **{'e_' + m: cat(nd['e_' + m], m) for m in RECENT},
             **{'t_' + m: wmean(float(nd['t_' + m]), n_old, tsum(m), n_add) for m in RECENT})
    # SMILE parts
    P = pickle.load(open(f'{BK}/parts__{e}__{k}.pkl', 'rb')); assert len(P['parts']) == n_old
    P['parts'] = P['parts'] + [p for ch in C for p in ch['parts']]
    P['t'] = np.concatenate([np.asarray(P['t'])] + [ch['t_smile'] for ch in C])
    with open(f'{RES}/parts__{e}__{k}.pkl.tmp', 'wb') as f: pickle.dump(P, f)
    os.replace(f'{RES}/parts__{e}__{k}.pkl.tmp', f'{RES}/parts__{e}__{k}.pkl')
    return len(out['e_MUSIC']), len(P['parts'])


if __name__ == '__main__':
    for c in X.cells():
        print(c[0], c[1], merge(c), flush=True)
