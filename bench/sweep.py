"""barrido de parámetros sobre la caché: mitad para ajustar (dev), mitad para validar (test)"""
import sys, json, numpy as np, itertools, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/claude/drumchart')
from bench import gt as G, auto as A
from bench.gt import bar_span
from bench.report import bar_class
B = '/home/claude/bench/'
SUB = json.load(open(B + 'subset.json'))
TR = [k.split('/')[1] for k in SUB]
DEV, TEST = TR[0::2], TR[1::2]
GTS = {t: G.load(B + f'slakh/{t}/all_src.mid') for t in TR}


def score(tracks, **kw):
    ex = near = lvl = 0
    for t in tracks:
        g = GTS[t]
        p = A.run_v6(B + f'slakh/{t}/mix.flac', cache=B + f'cache/{t}.npz', **kw)
        cg = np.sort(np.r_[g['events']['BD'], g['events']['SD']]); cp = np.sort(np.r_[p['events']['BD'], p['events']['SD']])
        a, b = bar_span(g['downbeats'], cg[0], cg[-1]), bar_span(p['downbeats'], cp[0], cp[-1])
        c = bar_class(a, b); ex += c == 'exacto'; near += c in ('exacto', '±1-2'); lvl += c.startswith('nivel')
    n = len(tracks)
    return round(ex / n, 3), round(near / n, 3), round(lvl / n, 3)


if __name__ == '__main__':
    import os
    for w in json.loads(os.environ.get('WS', '[0]')):
        print('dur_w', w, 'dev', score(DEV, dur_w=w), 'test', score(TEST, dur_w=w), flush=True)


def diagnose(tracks, **kw):
    """causa de cada error de conteo: nivel métrico, referencia dudosa (MIDI a mitad de tempo), bordes (la batería
    detectada empieza/termina en otro lado), o error interior (compases perdidos/sobrantes dentro del tramo común)"""
    rows = []
    for t in tracks:
        g = GTS[t]; p = A.run_v6(B + f'slakh/{t}/mix.flac', cache=B + f'cache/{t}.npz', **kw)
        cg = np.sort(np.r_[g['events']['BD'], g['events']['SD']]); cp = np.sort(np.r_[p['events']['BD'], p['events']['SD']])
        a, b = bar_span(g['downbeats'], cg[0], cg[-1]), bar_span(p['downbeats'], cp[0], cp[-1])
        c = bar_class(a, b)
        lo, hi = max(cg[0], cp[0]), min(cg[-1], cp[-1])
        ia, ib = bar_span(g['downbeats'], lo, hi), bar_span(p['downbeats'], lo, hi)
        ratio = p['tempo'] / g['tempo']
        if c == 'exacto': cause = 'exacto'
        elif c.startswith('nivel') or abs(ratio - 2) < 0.15 or abs(ratio - 0.5) < 0.05:
            cause = 'ref. dudosa (mitad de tempo)' if g['tempo'] < 75 and ratio > 1.7 else 'nivel métrico'
        elif ia == ib: cause = 'bordes'
        elif abs(ia - ib) <= 2: cause = 'interior ±1-2'
        else: cause = 'interior grave'
        rows.append((t, SUB['slakh/' + t] if 'slakh/' + t in SUB else '', a, b, ia, ib, round(ratio, 2), cause))
    return rows
