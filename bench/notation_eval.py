"""evaluación a nivel de PARTITURA: cada compás de la referencia, cuantizado a semicorcheas (o a 12 por pulso si es
ternario), por clase. Mide lo que el baterista lee: ¿la figura del compás es la misma?
- usa los "unos" de la referencia para aislar el ritmo del conteo (el conteo se mide aparte)"""
import numpy as np


def quantize(times, downs, sub):
    out = set()
    for t in times:
        k = np.searchsorted(downs, t + 0.03, 'right') - 1
        if k < 0 or k >= len(downs) - 1: continue
        a, c = downs[k], downs[k + 1]
        s = int(round((t - a) / (c - a) * sub))
        if s == sub: k, s = k + 1, 0
        out.add((k, s))
    return out


def bar_patterns(gt, pr, classes=('BD', 'SD', 'HH', 'TT', 'CY'), per_beat=4):
    db = np.asarray(gt['downbeats']); bt = np.asarray(gt['beats'])
    bpb = gt.get('beats_per_bar', 4); sub = bpb * per_beat
    res = {}
    allbars = set()
    for c in classes:
        G = quantize(gt['events'][c], db, sub); P = quantize(pr['events'][c], db, sub)
        tp = len(G & P); fp = len(P - G); fn = len(G - P)
        f = 2 * tp / (2 * tp + fp + fn) if (tp + fp + fn) else None
        res[c] = f
        allbars |= {k for k, _ in G | P}
        res['_G_' + c], res['_P_' + c] = G, P
    # compás exacto: todas las clases iguales en el compás (solo compases con batería en la referencia)
    gbars = {k for c in classes for k, _ in res['_G_' + c]}
    exact = 0; core_exact = 0
    for k in gbars:
        same = all({s for kk, s in res['_G_' + c] if kk == k} == {s for kk, s in res['_P_' + c] if kk == k} for c in classes)
        core = all({s for kk, s in res['_G_' + c] if kk == k} == {s for kk, s in res['_P_' + c] if kk == k} for c in ('BD', 'SD'))
        exact += same; core_exact += core
    out = {c: res[c] for c in classes}
    out['bar_exact'] = exact / max(1, len(gbars)); out['bar_core_exact'] = core_exact / max(1, len(gbars)); out['nbars'] = len(gbars)
    return out
