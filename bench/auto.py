"""pipeline automático (sin intervención humana) para el banco de pruebas: rejilla, compás, compases y golpes por clase.
Es la línea base: usa el toolkit tal como está y solo decide lo que antes decidía el humano (métrica, fase)."""
import sys, numpy as np, librosa
sys.path.insert(0, '/home/claude/drumchart')
from grid import robust_grid, subdivision_test, downbeat_by_harmony, extend_to_last_hit
from clusters import onset_list, onset_features, cluster, describe, cluster_roles, hybrid_label

MAP = {'BD': 'BD', 'SD': 'SD', 'HH': 'HH', 'HO': 'HH', 'HT': 'TT', 'MT': 'TT', 'FT': 'TT', 'CR': 'CY', 'R': 'CY', 'RB': 'CY', 'CS': 'SD'}


def full_beats(bt, onsets, tol=0.04):
    """extiende los pulsos hacia atrás y hacia adelante hasta cubrir el primer y el último golpe"""
    bt = list(bt); p = float(np.median(np.diff(bt[:16]))); q = float(np.median(np.diff(bt[-16:])))
    t = bt[0] - p
    while len(onsets) and t > onsets.min() - 0.6 * p:
        c = onsets[np.abs(onsets - t) < tol]; bt.insert(0, float(c[0]) if len(c) else t); t = bt[0] - p
    t = bt[-1] + q
    while len(onsets) and t < onsets.max() + 0.6 * q:
        c = onsets[np.abs(onsets - t) < tol]; bt.append(float(c[0]) if len(c) else t); t = bt[-1] + q
    return np.array(bt)


def events(drums, sr=22050, k=9):
    y, _ = librosa.load(drums, sr=sr)
    ons = onset_list(y, sr)
    F, info = onset_features(y, sr, ons)
    lab, _ = cluster(F, k=min(k, max(2, len(info) // 20)))
    desc = describe(info, lab, np.array([0, 1e9])); roles = cluster_roles(desc)
    # tono del redoblante: mediana de los golpes del grupo SD más poblado
    sdcl = [d for d in desc if roles[d['cluster']] == 'SD']
    sp = float(max(sdcl, key=lambda d: d['n'])['pitch']) if sdcl else 200.0
    out = {c: [] for c in ('BD', 'SD', 'HH', 'TT', 'CY')}
    for d, l in zip(info, lab):
        inst = hybrid_label(d, l, roles, sp)
        if roles.get(l) == 'HH' and not inst: inst = ['HH']
        for i in inst:
            c = MAP.get(i)
            if c: out[c].append(d['t'])
    return {c: np.array(sorted(v)) for c, v in out.items()}, ons


def meter_and_phase(beats, ev, other=None, bass=None):
    """métrica (3 o 4 pulsos por compás) y fase del 1: bombo en el 1 y redoblante lejos del 1, más novedad armónica"""
    best = None
    bd, sd = ev['BD'], ev['SD']
    def near(ts, x, w=0.06): return np.array([np.any(np.abs(ts - b) < w) for b in x], float)
    kb, sb = near(bd, beats), near(sd, beats)
    harm = None
    if other is not None:
        try:
            ph, glob, per = downbeat_by_harmony(beats, other, bass)
            harm = (ph, glob)
        except Exception:
            harm = None
    for m in (4, 3):
        for p in range(m):
            idx = np.arange(p, len(beats), m)
            s = kb[idx].mean() - sb[idx].mean() + 0.5 * (sb.mean() if m == 3 else 0) * 0
            if m == 4:
                s += 0.5 * (sb[np.arange(p + 1, len(beats), 4)].mean() + sb[np.arange(p + 3, len(beats), 4)].mean()) - 0.5 * sb[np.arange(p + 2, len(beats), 4)].mean()
            else:
                s += 0.5 * (sb[np.arange(p + 1, len(beats), 3)].mean() + sb[np.arange(p + 2, len(beats), 3)].mean()) - kb[np.arange(p + 1, len(beats), 3)].mean() * 0.5
            if best is None or s > best[0]: best = (s, m, p)
    return best[1], best[2]


def run(drums, mix, other=None, bass=None):
    ev, ons = events(drums)
    bt, bpm, _ = robust_grid(drums, mix)
    bt = full_beats(bt, ons)
    sub = subdivision_test(ons, bt)
    m, p = meter_and_phase(bt, ev, other, bass)
    down = bt[p::m]
    # compás que empieza antes del primer golpe
    if down[0] > ons.min() + 0.05:
        down = np.r_[down[0] - m * np.median(np.diff(bt[:8])), down]
    return dict(beats=bt, downbeats=down, meter=m, tempo=60 / float(np.median(np.diff(bt))), sub=sub, events=ev,
                first=float(ons.min()), last=float(ons.max()))


# ---------- v2: detector ADTOF sobre la mezcla completa (sin separar fuentes) ----------
def grid_from_act(act, fps=100, tightness=800, snap=0.04):
    """pulsos desde las activaciones de ADTOF: envolvente = bombo + redoblante + 0.5·hi-hat; beat_track; ajuste a picos"""
    env = act[:, 0] + act[:, 1] + 0.5 * act[:, 3] + 0.3 * act[:, 4]
    env = np.maximum(0, np.diff(env, prepend=env[0]))
    sr, hop = fps * 441, 441
    bpm = float(np.atleast_1d(librosa.feature.tempo(onset_envelope=env, sr=sr, hop_length=hop))[0])
    _, bt = librosa.beat.beat_track(onset_envelope=env, sr=sr, hop_length=hop, units='time', start_bpm=bpm, tightness=tightness)
    return bt, bpm


def run_adtof(mix):
    from adtof import transcribe
    ev, act = transcribe(mix)
    allo = np.sort(np.concatenate([v for v in ev.values() if len(v)]))
    bt, bpm = grid_from_act(act)
    bt = full_beats(bt, allo)
    sub = subdivision_test(allo, bt)
    m, p = meter_and_phase(bt, ev)
    down = bt[p::m]
    if down[0] > allo.min() + 0.05:
        down = np.r_[down[0] - m * np.median(np.diff(bt[:8])), down]
    return dict(beats=bt, downbeats=down, meter=m, tempo=60 / float(np.median(np.diff(bt))), sub=sub, events=ev,
                first=float(allo.min()), last=float(allo.max()), act=act)


# ---------- v3: Beat This (pulsos + unos, sin compás fijo) + ADTOF (golpes) ----------
def bars_from_downbeats(beats, downs, first, last):
    """compases a partir de los 'unos' detectados. Lección (Prófugos/Slakh): el conteo se arma compás por compás.
    - huecos con 2×m o 3×m pulsos (un 'uno' que el detector no vio) se parten en compases de m pulsos;
    - compases cortos legítimos (2/4 intercalado) se respetan;
    - se agregan compases antes/después para cubrir del primer al último golpe."""
    beats = np.asarray(beats); downs = np.asarray(downs)
    if len(downs) < 2: return downs, 4
    nb = [int(np.sum((beats >= downs[k] - 0.02) & (beats < downs[k + 1] - 0.02))) for k in range(len(downs) - 1)]
    m = int(np.bincount([n for n in nb if 2 <= n <= 7]).argmax()) if any(2 <= n <= 7 for n in nb) else 4
    out = []
    for k in range(len(downs) - 1):
        out.append(downs[k]); n = nb[k]
        if n >= 2 * m - 1 and m >= 2:
            seg = beats[(beats >= downs[k] - 0.02) & (beats < downs[k + 1] - 0.02)]
            parts = int(round(n / m))
            for j in range(1, parts):
                if j * m < len(seg): out.append(seg[j * m])
    out.append(downs[-1])
    out = np.array(out)
    bl = float(np.median(np.diff(out)))
    while out[0] > first + 0.05: out = np.r_[out[0] - bl, out]
    while out[-1] + bl < last - 0.05 + 1e-9 or out[-1] < last - 0.05: out = np.r_[out, out[-1] + bl] if out[-1] <= last else out
    while out[-1] <= last: out = np.r_[out, out[-1] + bl]
    return out, m


def run_v3(mix):
    from adtof import transcribe
    from beatthis import track
    ev, act = transcribe(mix)
    allo = np.sort(np.concatenate([v for v in ev.values() if len(v)]))
    beats, downs = track(mix)
    first, last = float(allo.min()), float(allo.max())
    down, m = bars_from_downbeats(beats, downs, first, last)
    return dict(beats=beats, downbeats=down, meter=m, tempo=60 / float(np.median(np.diff(beats))), events=ev, first=first, last=last)


def cached(mix, cache=None):
    """activaciones de ADTOF y probabilidades de Beat This guardadas, para barrer parámetros sin recalcular redes"""
    import os
    from adtof import activations, peaks, THR, ORDER
    from beatthis import beat_down_probs
    if cache and os.path.exists(cache):
        z = np.load(cache); return z['act'], z['beats'], z['pd'], (float(z['sf']), float(z['sl']))
    act = activations(mix); beats, pd = beat_down_probs(mix); sp = song_span(mix)
    if cache: np.savez_compressed(cache, act=act, beats=beats, pd=pd, sf=sp[0], sl=sp[1])
    return act, beats, pd, sp


def fill_beats(beats, pd, lo=1.7):
    """lección del banco (Track00014): el rastreador baja a mitad de tempo en intros/breaks → 2 compases se cuentan como 1.
    Huecos de ~2× o ~3× el pulso típico se rellenan con pulsos intermedios (probabilidad de 'uno' baja)."""
    b = list(beats); p = list(pd); med = float(np.median(np.diff(beats)))
    ob, op = [b[0]], [p[0]]
    for i in range(1, len(b)):
        gap = b[i] - b[i - 1]; n = int(round(gap / med))
        if gap >= lo * med and n >= 2 and abs(gap / n - med) < 0.2 * med:
            for j in range(1, n):
                ob.append(b[i - 1] + j * gap / n); op.append(0.01)
        ob.append(b[i]); op.append(p[i])
    return np.array(ob), np.array(op)


def trim_edges(ev, gap):
    """golpes sueltos antes de que entre la batería o después de que termina (otros instrumentos que el detector toma por
    batería): se descartan los golpes de los extremos separados del resto por más de `gap` segundos"""
    allt = np.sort(np.concatenate([np.asarray(v) for v in ev.values() if len(v)]))
    if len(allt) < 10: return ev
    d = np.diff(allt); lo, hi = allt[0], allt[-1]
    i = 0
    while i < min(len(d), 8) and d[i] > gap: i += 1
    lo = allt[i]
    j = len(d) - 1
    while j > max(len(d) - 9, 0) and d[j] > gap: j -= 1
    hi = allt[j + 1]
    return {c: np.asarray(v)[(np.asarray(v) >= lo) & (np.asarray(v) <= hi)] for c, v in ev.items()}


def run_v6(mix, P=6.0, thr=None, cache=None, fill=True, dur_w=None, alt='default', cue=None, edge_gap=None):
    if alt == 'default': alt = [(0.5, 8.0)]   # ajustado en 410 canciones de Slakh: compases de 2/4 intercalados
    from adtof import peaks, THR, ORDER
    from beatthis import bar_viterbi
    act, beats, pd, (sf, sl) = cached(mix, cache)
    if fill: beats, pd = fill_beats(beats, pd)
    if cue:
        # pistas de batería para el "uno": crash (CY) y bombo suben, redoblante baja (lección: errores de fase en 4/4 estable)
        fr = np.clip(np.round(beats * 100).astype(int), 0, len(act) - 1)
        mx = lambda k: np.array([act[max(0, f - 4): f + 5, k].max() for f in fr])
        lg = np.log(np.clip(pd, 1e-4, 1 - 1e-4) / np.clip(1 - pd, 1e-4, 1)) + cue[0] * mx(4) + cue[1] * mx(0) - cue[2] * mx(1)
        pd = 1 / (1 + np.exp(-lg))
    thr = thr or THR
    ev = {c: peaks(act[:, k], thr[c]) for k, c in enumerate(ORDER)}
    if edge_gap: ev = trim_edges(ev, edge_gap)
    allo = np.sort(np.concatenate([v for v in ev.values() if len(v)]))
    best = None
    for m in (2, 3, 4, 5, 6, 7):
        idx, cost = bar_viterbi(pd, m, P)
        if best is None or cost < best[0]: best = (cost, m, idx)
    m, downs = best[1], beats[best[2]]
    if dur_w:
        from beatthis import bar_dp_duration
        L = float(np.median(np.diff(downs)))
        downs = beats[bar_dp_duration(beats, pd, L, w=dur_w, P=P, m=m, alt=alt)]
    first, last = float(allo.min()), float(allo.max())
    bl = float(np.median(np.diff(downs))) if len(downs) > 1 else 2.0
    while downs[0] > min(first, sf) + 0.05: downs = np.r_[downs[0] - bl, downs]
    while downs[-1] <= max(last, sl): downs = np.r_[downs, downs[-1] + bl]
    return dict(beats=beats, pd=pd, downbeats=downs, meter=m, song_first=sf, song_last=sl,
                tempo=60 / float(np.median(np.diff(beats))), events=ev, first=first, last=last)


def run_v4(mix, P=6.0):
    from adtof import transcribe
    from beatthis import downbeats
    ev, act = transcribe(mix)
    allo = np.sort(np.concatenate([v for v in ev.values() if len(v)]))
    beats, downs, m = downbeats(mix, P)
    first, last = float(allo.min()), float(allo.max())
    bl = float(np.median(np.diff(downs))) if len(downs) > 1 else 2.0
    while downs[0] > first + 0.05: downs = np.r_[downs[0] - bl, downs]
    while downs[-1] <= last: downs = np.r_[downs, downs[-1] + bl]
    sf, sl = song_span(mix)
    while downs[0] > sf + 0.05: downs = np.r_[downs[0] - bl, downs]
    while downs[-1] <= sl: downs = np.r_[downs, downs[-1] + bl]
    return dict(beats=beats, downbeats=downs, meter=m, song_first=sf, song_last=sl, tempo=60 / float(np.median(np.diff(beats))), events=ev, first=first, last=last)


def song_span(mix, rel_db=-40):
    """primer y último ATAQUE de la música (no el final de la cola de reverberación: el último compás es donde empieza la
    última nota; la resonancia no abre un compás nuevo — lección del banco de pruebas, errores de +1 al final)"""
    y, sr = librosa.load(mix, sr=11025)
    r = librosa.feature.rms(y=y, hop_length=256)[0]; d = 20 * np.log10(r + 1e-9)
    on = librosa.onset.onset_detect(y=y, sr=sr, hop_length=256, units='frames', backtrack=True)
    on = on[d[np.minimum(on + 2, len(d) - 1)] > d.max() + rel_db]
    t = librosa.frames_to_time(on, sr=sr, hop_length=256)
    return float(t[0]), float(t[-1])
