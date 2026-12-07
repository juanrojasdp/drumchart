"""
confidence.py — puntaje de confianza (0–100 %) de una partitura de batería, por compás y global.

Por compás se combinan medidas que no necesitan la respuesta correcta:
  cov     cobertura: fracción de golpes escritos que tienen un ataque real cerca (rejilla ajustada al compás)
  unexp   ataques fuertes EN la rejilla que no están escritos (golpes que faltan)
  grid    qué tan bien caen los ataques fuertes en la rejilla de semicorcheas/tresillos (residuo en ms)
  rhythm  ambigüedad de figura: margen entre la mejor rejilla y la segunda (semicorcheas / tresillo / seisillo)
  inst    ambigüedad de instrumento: golpes de parche sin bordonero claro con tono cerca del redoblante (redoblante vs tom),
          o redoblante coincidente con crash
y la PROCEDENCIA de cada compás: 'user' (corregido por el músico) = 1.0; 'inferred' (supuesto sin ataque visible, p. ej.
hi-hat abierto, analogía) se multiplica por 0.75.
Global = promedio ponderado (fills y compases variados pesan 2, groove repetido 1) × factor de calidad de la mezcla.

Calibración: los pesos son iniciales. Con cada canción corregida, comparar la confianza por compás con los compases
que el músico corrigió (separación = AUC) y ajustar pesos; con ~10 canciones, ajustar una regresión logística
confianza → probabilidad de que el compás esté bien.
"""
import numpy as np

W = dict(cov=0.05, unexp=0.40, grid=0.0, rhythm=0.25, inst=0.30)   # calibrado con R U Mine (AUC por componente: unexp .72, inst .69, rhythm .65, cov/grid .50)


TIMEKEEP = ('HO', 'HH', 'R', 'RB')    # platillos de ritmo: su ataque es débil; se evalúan por sección, no por golpe


def bar_confidence(tx, spec, bar, events=None, snare_pitch=None, strong_db=10, song_amp=None):
    c0 = tx.bar_times[bar - 1]
    L = tx.blen(bar) if bar < len(tx.bar_times) else float(np.median(np.diff(tx.bar_times)))
    st = L / 16
    ons = tx.onsets(c0 - 0.08, c0 + L - 0.04, rel_db=24)
    written = bool(spec.h or spec.f or getattr(spec, 'tupb', {}))
    amps = np.array([max(tx._lvl(k, x + 0.01) for k in ('SDb', 'WIRE', 'BD', 'TOM')) for x in ons]) if ons else np.array([])
    # compás de silencio: si lo que hay es mucho más débil que la batería del tema, es fuga (gtr/voz), no batería
    if not written and (not ons or (song_amp is not None and amps.max() < song_amp - 15)):
        return dict(conf=1.0, cov=1.0, unexp=1.0, grid=1.0, rhythm=1.0, inst=1.0, n=len(ons))
    if not ons:
        return dict(conf=0.5, cov=0.0, unexp=1.0, grid=1.0, rhythm=1.0, inst=1.0, n=0)
    strong = [x for x, a in zip(ons, amps) if a >= amps.max() - strong_db]
    # desplazamiento que mejor alinea los golpes escritos
    slots = sorted({k for k, v in spec.h.items() if set(v) - set(TIMEKEEP)} | set(spec.f))
    best, off = -1, 0.0
    for o in np.arange(-0.45 * st, 0.45 * st, 0.004):
        sc = sum(any(abs(x - (c0 + o + s * st)) < 0.35 * st for x in ons) for s in slots)
        if sc > best: best, off = sc, o
    a0 = c0 + off
    # cobertura (incluye tresillos/seisillos)
    hit_pos = [a0 + s * st for s in slots]
    for beat, d in getattr(spec, 'tupb', {}).items():
        n = 6 if d['grid'] == '16t' else 3; bt = L / 4 / n
        for s in set(map(int, d.get('hands', {}))) | set(map(int, d.get('feet', {}))):
            hit_pos.append(a0 + beat * L / 4 + s * bt)
    cov = np.mean([any(abs(x - p) < 0.35 * st for x in ons) for p in hit_pos]) if hit_pos else (1.0 if not strong else 0.3)
    # ataques fuertes en rejilla no escritos
    miss = 0
    for x in strong:
        q = (x - a0) / st
        on_grid = abs(q - round(q)) < 0.25
        if on_grid and not any(abs(x - p) < 0.4 * st for p in hit_pos): miss += 1
    unexp = max(0.0, 1 - miss / max(len(hit_pos), 1))
    # residuo de rejilla (semicorcheas o tresillos, lo mejor de los dos)
    def resid(div):
        s2 = L / div; return np.median([abs((x - a0) / s2 - round((x - a0) / s2)) * s2 for x in strong])
    r = min(resid(16), resid(12), resid(24)) * 1000
    grid = float(np.clip(1 - (r - 8) / 30, 0, 1))
    # ambigüedad de figura por tiempo
    margins = []
    for k in range(4):
        a, c = a0 + k * L / 4, a0 + (k + 1) * L / 4
        xs = [x for x in strong if a - 0.03 <= x < c - 0.03]
        if len(xs) < 3: continue
        errs = sorted(np.mean([abs((x - a) / ((c - a) / d) - round((x - a) / ((c - a) / d))) for x in xs]) for d in (4, 3, 6))
        margins.append(np.clip((errs[1] - errs[0]) / 0.08, 0, 1))
    rhythm = float(np.mean(margins)) if margins else 1.0
    # ambigüedad de instrumento
    amb = 0; tot = 0
    if events is not None and snare_pitch:
        for e in events:
            if not (a0 - 0.5 * st <= e['t'] < a0 + L - 0.5 * st): continue
            tot += 1
            near_sd = abs(e['pitch'] - snare_pitch) < 0.15 * snare_pitch
            if any(i in e['inst'] for i in ('SD', 'MT', 'HT')) and near_sd and 3 <= e.get('wire', 0) < 9: amb += 1
            if 'SD' in e['inst'] and 'CR' in e['inst']: amb += 1
            if 'BD' in e['inst'] and 'FT' in e['inst']: amb += 1
    inst = 1 - amb / tot if tot else 1.0
    m = dict(cov=float(cov), unexp=float(unexp), grid=grid, rhythm=rhythm, inst=float(inst))
    conf = sum(W[k] * m[k] for k in W)
    return dict(conf=float(conf), n=len(ons), **m)


def song_level(tx, X):
    """nivel típico (mediana de los máximos por compás) de la batería en compases con golpes escritos"""
    mx = []
    for b, sp in enumerate(X, start=1):
        if not (sp.h or sp.f) or b >= len(tx.bar_times): continue
        ons = tx.onsets(tx.bar_times[b - 1], tx.bar_times[b], rel_db=24)
        if ons: mx.append(max(max(tx._lvl(k, x + 0.01) for k in ('SDb', 'WIRE', 'BD', 'TOM')) for x in ons))
    return float(np.median(mx)) if mx else None


def score(tx, X, source=None, weight=None, events=None, snare_pitch=None, mix_factor=1.0, bars=None):
    """source: {bar: 'user'|'auto'|'inferred'}; weight: {bar: peso}. Devuelve (global 0-100, detalle por compás)."""
    source = source or {}; weight = weight or {}
    det = {}
    sa = song_level(tx, X)
    for b in (bars or range(1, len(X) + 1)):
        src = source.get(b, 'auto')
        if src == 'user':
            det[b] = dict(conf=1.0, src=src); continue
        d = bar_confidence(tx, X[b - 1], b, events, snare_pitch, song_amp=sa)
        if src == 'inferred': d['conf'] *= 0.75
        d['src'] = src; det[b] = d
    w = np.array([weight.get(b, 1.0) for b in det]); c = np.array([det[b]['conf'] for b in det])
    return float(100 * mix_factor * (w * c).sum() / w.sum()), det


def auc(scores_bad, scores_good):
    """probabilidad de que un compás corregido por el músico tenga menos confianza que uno no corregido"""
    if not scores_bad or not scores_good: return None
    wins = sum((g > b_) + 0.5 * (g == b_) for b_ in scores_bad for g in scores_good)
    return wins / (len(scores_bad) * len(scores_good))
