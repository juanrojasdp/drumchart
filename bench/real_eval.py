"""motor v2 sin correcciones contra las partituras finales de Juan (batería real)"""
import sys, json, numpy as np, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/drumchart')
from bench.real_gt import load, SONGS
from bench import auto as A
from bench.gt import bar_span
from engine import grid, events, first_last_hit
import mir_eval
B = '/home/claude/bench/'
CL = {'BD': 'BD', 'SD': 'SD', 'CS': 'SD', 'HH': 'HH', 'HO': 'HH', 'HT': 'TT', 'MT': 'TT', 'FT': 'TT', 'CR': 'CY', 'R': 'CY', 'RB': 'CY'}
STEM = {'rumine': '/home/claude/am/sep/f7e0c4bc/am/drums.wav', 'profugos': '/home/claude/pf/sep/f7e0c4bc/pf/drums.wav', 'crush': '/home/claude/cc/sep/f7e0c4bc/cc/drums.wav'}
CACHE = {'rumine': B + 'cache/_rumine.npz', 'profugos': B + 'cache/_Prófugos.npz', 'crush': B + 'cache/_crush.npz'}


def ref_sets(X, nb):
    out = []
    for b in range(nb):
        x = X[b]
        if getattr(x, 'tupb', None) or getattr(x, 'tup', None): out.append(None); continue
        s = set()
        for d in (x.h, x.f):
            for k, v in d.items():
                for i in v:
                    if i in CL: s.add((int(k), CL[i]))
        out.append(s)
    return out


def est_sets(ev, D, nb, sub=16):
    out = [set() for _ in range(nb)]
    for e in ev:
        k = np.searchsorted(D, e['t'] + 0.03, 'right') - 1
        if not 0 <= k < nb: continue
        s = int(round((e['t'] - D[k]) / (D[k + 1] - D[k]) * sub))
        if s == sub: k, s = k + 1, 0
        if k >= nb: continue
        for i in e['inst']:
            if i in CL: out[k].add((s, CL[i]))
    return out


def evaluate(name):
    X, D, audio = load(name)
    nb = min(len(X), len(D) - 1)
    A.cached(audio, CACHE[name])
    f, l = first_last_hit(CACHE[name])
    Dp, ABp, m, p = grid(audio, CACHE[name], first=f, last=l)
    ev = events(audio, STEM[name], CACHE[name], quiet_db=-15, quiet_factor=0.35)
    R, E = ref_sets(X, nb), est_sets(ev, D, nb)
    res = dict(bars_ref=len(X), bars_engine=len(Dp) - 1,
               down_f=float(mir_eval.onset.f_measure(D[:nb + 1], Dp, window=0.07)[0]))
    cls = {}
    for c in ['BD', 'SD', 'HH', 'TT', 'CY']:
        tp = fp = fn = 0
        for r, e in zip(R, E):
            if r is None: continue
            rr = {s for s, cc in r if cc == c}; ee = {s for s, cc in e if cc == c}
            tp += len(rr & ee); fp += len(ee - rr); fn += len(rr - ee)
        cls[c] = round(2 * tp / max(1, 2 * tp + fp + fn), 3)
    res['clases'] = cls
    ok = [(r == e) for r, e in zip(R, E) if r is not None and (r or e)]
    core = [({x for x in r if x[1] in ('BD', 'SD')} == {x for x in e if x[1] in ('BD', 'SD')}) for r, e in zip(R, E) if r is not None and (r or e)]
    res['compases_identicos'] = round(float(np.mean(ok)), 3); res['bombo_redoblante_identicos'] = round(float(np.mean(core)), 3)
    res['n_compases'] = len(ok)
    return res, R, E, D, nb


if __name__ == '__main__':
    out = {}
    for n in ['rumine', 'profugos', 'crush']:
        r = evaluate(n)[0]; out[n] = r; print(n, r, flush=True)
    json.dump(out, open(B + 'real_eval.json', 'w'), indent=1)
