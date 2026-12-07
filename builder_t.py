"""escritura TERNARIA (shuffle): compás de 12/8 (cada pulso = negra con puntillo = 3 corcheas de tresillo).
Lección Rosanna: el shuffle a medio tempo cae en 6 posiciones por pulso a ♩≈83 = tresillos de corchea a ♩≈166.
Se escribe en 12/8 (sin corchetes de tresillo en cada tiempo): BarSpec(sub=24, group=6) con los golpes en las casillas
pares (2k = k-ésima corchea de tresillo). Un compás de medio tamaño (anacrusa, 6/8) usa sub=12."""
import numpy as np
from collections import Counter
from notation import BarSpec
from clusters import spec_key

DRUMS = ('BD', 'SD', 'HT', 'MT', 'FT')


def bar_specs(ev, D, slots=12, ghost_ratio=0.72, act=None):
    """eventos del motor → BarSpec ternario por compás. Notas fantasma: redoblante con activación < ghost_ratio × mediana.
    Platillos: si un compás tiene ≥ 4 golpes de platillo, es un patrón (ride); el primero en el 1 queda como crash."""
    # notas fantasma (lección Rosanna): medir la activación DEL REDOBLANTE (no la del instante, que puede ser del hi-hat)
    # y compararla con la de los golpes fuertes (percentil 75); fantasma = < ghost_ratio × fuerte
    def sd_act(t):
        if act is None: return None
        i = int(t * 100); return float(act[max(0, i - 2): i + 3, 1].max())
    sdv = [sd_act(e['t']) for e in ev if 'SD' in e['inst']] if act is not None else [e['amp'] for e in ev if 'SD' in e['inst']]
    sd_amp = np.percentile(sdv, 75) if sdv else 1.0
    specs = {}
    for b in range(1, len(D)):
        a, c = D[b - 1], D[b]; n = slots
        st = (c - a) / n
        h, f, gh = {}, {}, []
        cy = []
        for e in ev:
            if not (a - st / 2 <= e['t'] < c - st / 2): continue
            k = int(round((e['t'] - a) / st)) % n
            for i in e['inst']:
                if i == 'BD': f.setdefault(2 * k, []).append('BD')
                else:
                    h.setdefault(2 * k, [])
                    if i not in h[2 * k]: h[2 * k].append(i)
                    if i == 'SD' and (sd_act(e['t']) if act is not None else e['amp']) < ghost_ratio * sd_amp: gh.append(f'{2 * k}:SD')
                    if i == 'CR': cy.append(2 * k)
        if len(cy) >= 4:
            for s in cy:
                if s == 0 and b > 1: continue
                h[s] = ['R' if x == 'CR' else x for x in h[s]]
        # sin duplicados y orden estable
        h = {k: sorted(set(v)) for k, v in h.items()}; f = {k: ['BD'] for k in f}
        specs[b] = BarSpec(h, f, gh, sub=2 * n, group=6)
    return specs


def section_groove(specs, a, z, share=0.5):
    H, F, G = Counter(), Counter(), Counter(); n = 0
    sub = specs[a].sub
    for b in range(a, z + 1):
        sp = specs[b]; n += 1
        for s, v in sp.h.items():
            for i in v: H[(s, i)] += 1
        for s, v in sp.f.items():
            for i in v: F[(s, i)] += 1
        for g in sp.ghost: G[g] += 1
    h, f = {}, {}
    for (s, i), c in H.items():
        if c >= share * n: h.setdefault(s, []).append(i)
    for (s, i), c in F.items():
        if c >= share * n: f.setdefault(s, []).append(i)
    gh = [g for g, c in G.items() if c >= share * n and int(g.split(':')[0]) in h]
    return BarSpec(h, f, gh, sub=sub, group=6)


def extra_drums(sp, g):
    """golpes de tambor (no platillos ni notas fantasma) que el compás tiene y el groove no"""
    out = 0
    for s, v in sp.h.items():
        for i in v:
            if i in DRUMS and i not in g.h.get(s, []) and f'{s}:{i}' not in sp.ghost: out += 1
    for s in sp.f:
        if s not in g.f: out += 1
    return out


def unify_hihat(specs, a, z, share=0.4):
    """lección Prófugos/Rosanna: si en una sección la mayoría del hi-hat 'suena abierto', es un hi-hat semiabierto (sonido
    de la sección), no aperturas sueltas: se escribe como HH y la sección lleva el texto 'HH semiabierto'."""
    ho = hh = 0
    for b in range(a, z + 1):
        for v in specs[b].h.values(): ho += 'HO' in v; hh += 'HH' in v
    if ho + hh and ho / (ho + hh) >= share:
        for b in range(a, z + 1):
            sp = specs[b]
            for k in sp.h: sp.h[k] = sorted(set('HH' if x == 'HO' else x for x in sp.h[k]))
        return True
    return False
