"""evaluación sobre TODAS las canciones con caché (Slakh completo). Referencias MIDI guardadas en gt_cache.pkl."""
import sys, os, json, pickle, glob, collections, warnings, numpy as np
warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/claude/drumchart')
from bench import gt as G, auto as A, evaluate as E
from bench.gt import bar_span
from bench.report import bar_class
B = '/home/claude/bench/'


def gts():
    p = B + 'gt_cache.pkl'
    D = pickle.load(open(p, 'rb')) if os.path.exists(p) else {}
    new = 0
    for f in glob.glob(B + 'cache/Track*.npz'):
        tr = os.path.basename(f)[:-4]
        if tr in D or not os.path.exists(B + f'slakh/{tr}/all_src.mid'): continue
        try: D[tr] = G.load(B + f'slakh/{tr}/all_src.mid')
        except Exception: D[tr] = None
        new += 1
    if new: pickle.dump(D, open(p, 'wb'))
    return {k: v for k, v in D.items() if v is not None}


def evaluate_all(GT, **kw):
    rows = {}
    for tr, g in GT.items():
        p = A.run_v6(None, cache=B + f'cache/{tr}.npz', **kw)
        cg = np.sort(np.r_[g['events']['BD'], g['events']['SD']]); cp = np.sort(np.r_[p['events']['BD'], p['events']['SD']])
        if not len(cg) or not len(cp): continue
        a, b = bar_span(g['downbeats'], cg[0], cg[-1]), bar_span(p['downbeats'], cp[0], cp[-1])
        lo, hi = max(cg[0], cp[0]), min(cg[-1], cp[-1])
        ia, ib = bar_span(g['downbeats'], lo, hi), bar_span(p['downbeats'], lo, hi)
        ratio = p['tempo'] / g['tempo']; c = bar_class(a, b)
        if c == 'exacto': cause = 'exacto'
        elif c.startswith('nivel') or abs(ratio - 2) < 0.15 or abs(ratio - 0.5) < 0.05:
            cause = 'ref. dudosa' if g['tempo'] < 75 and ratio > 1.7 else 'nivel métrico'
        elif ia == ib: cause = 'bordes'
        elif abs(ia - ib) <= 2: cause = 'interior ±1-2'
        else: cause = 'interior grave'
        if cause in ('interior ±1-2', 'interior grave', 'bordes'):
            # ¿la referencia está corrida? los crashes del PROPIO MIDI en el tramo desfasado caen en nuestros 'unos'
            gd = np.asarray(g['downbeats']); d = p['downbeats']
            okd = np.array([np.min(np.abs(gd - x)) < 0.12 for x in d]); ins = (d > cg[0] + 1) & (d < cg[-1] - 1)
            bd_ = d[ins & ~okd]
            if len(bd_) >= 3:
                cy = np.asarray(g['events']['CY']); cy = cy[(cy >= bd_[0] - 0.1) & (cy <= bd_[-1] + 0.1)]
                if len(cy) >= 3:
                    onp = np.mean([np.min(np.abs(d - t)) < 0.06 for t in cy]); ong = np.mean([np.min(np.abs(gd - t)) < 0.06 for t in cy])
                    if onp > ong + 0.2: cause = 'ref. corrida'
        r = E.compare(g, p); r.pop('pred_down', None)
        # métrica correcta = misma duración de compás (6 corcheas = 2 negras con puntillo: mismo compás de 6/8)
        gbl = float(np.median(np.diff(g['downbeats']))); pbl = float(np.median(np.diff(p['downbeats'])))
        rows[tr] = dict(cause=cause, gt=a, pr=b, meter_gt=g['beats_per_bar'], meter_pr=p['meter'], changes=g['meter_changes'],
                        bar_ratio=pbl / gbl, ts=[(x, y) for x, y, _ in g['ts']][:3],
                        onsets={k: (v[0] if v else None) for k, v in r['onsets'].items()}, notation=r.get('notation'), down_f=r['down_f'])
    return rows


def summary(rows):
    n = len(rows); c = collections.Counter(r['cause'] for r in rows.values())
    print(f'canciones: {n}')
    for k, v in c.most_common(): print(f'  {k:18s} {v:5d}  {100 * v / n:5.1f}%')
    ok_inner = c['exacto'] + c['bordes']
    clean = n - c['ref. dudosa'] - c['ref. corrida'] - c['nivel métrico']
    print(f'  → conteo interior correcto: {100 * ok_inner / n:.1f}%   (con referencias válidas y mismo nivel métrico: {100 * ok_inner / max(1, clean):.1f}% de {clean})')
    kind = lambda r: 'compuesto (6/8, 12/8)' if any(t in [(6, 8), (12, 8), (9, 8)] for t in map(tuple, r.get('ts', []))) else f"{r['meter_gt']} pulsos"
    for kd in sorted({kind(r) for r in rows.values()}):
        L = [r for r in rows.values() if kind(r) == kd]
        if len(L) >= 5:
            ok = np.mean([abs(r['bar_ratio'] - 1) < 0.06 for r in L]); lv = np.mean([min(abs(r['bar_ratio'] - 2), abs(r['bar_ratio'] - 0.5)) < 0.1 for r in L])
            print(f'  {kd:22s} n={len(L):4d} exacto {100 * np.mean([r["cause"] == "exacto" for r in L]):3.0f}%  compás de la misma duración {100 * ok:3.0f}%  al doble/mitad {100 * lv:3.0f}%')
    L = [r for r in rows.values() if r['changes']]
    print(f'  con cambios de compás: n={len(L)} exacto {100 * np.mean([r["cause"] == "exacto" for r in L] or [0]):.0f}%')
    print('  golpes F:', ' '.join(f"{k} {np.mean([r['onsets'][k] for r in rows.values() if r['onsets'][k] is not None]):.2f}" for k in ['BD', 'SD', 'HH', 'TT', 'CY']))
    nt = [r['notation'] for r in rows.values() if r['notation']]
    print(f"  partitura: compases idénticos {100 * np.mean([x['bar_exact'] for x in nt]):.0f}%  bombo+redoblante {100 * np.mean([x['bar_core_exact'] for x in nt]):.0f}%")


if __name__ == '__main__':
    GT = gts(); rows = evaluate_all(GT, dur_w=16)
    json.dump(rows, open(B + 'full_eval.json', 'w'), default=float)
    summary(rows)
