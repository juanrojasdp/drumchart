"""
clusters.py — identificación de instrumentos por agrupamiento de huellas espectrales (calibrado por canción).

Por qué: las reglas fijas por bandas fallan cuando la afinación del redoblante, los toms o la mezcla cambian.
Cada canción tiene su propio kit; agrupar todos los ataques del tema y etiquetar cada grupo una vez es más robusto.

1. onset_features(): por cada ataque, espectro log-mel de 5-60 ms (forma), decaimiento de graves y agudos, tono 70-400 Hz.
2. cluster(): k-means sobre la forma espectral (normalizada) → grupos.
3. describe(): resumen por grupo (bandas, tono, decaimientos, en qué posición del compás cae) para etiquetar a mano o con reglas.
4. Los golpes simultáneos (bombo+platillo, redoblante+hi-hat) forman sus propios grupos; las etiquetas pueden ser combinaciones.
"""
import numpy as np, librosa, scipy.signal as ss
from sklearn.cluster import KMeans


def onset_list(y, sr, hop=64, delta=0.06, wait=4):
    o = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop, lag=1, max_size=3)
    return librosa.onset.onset_detect(onset_envelope=o, sr=sr, hop_length=hop, units='time', delta=delta, wait=wait, backtrack=False)


def onset_features(y, sr, onsets, n_mels=48):
    M = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=1024, hop_length=128, n_mels=n_mels, fmin=30, fmax=11000)
    L = librosa.power_to_db(M + 1e-10)
    t = librosa.frames_to_time(np.arange(L.shape[1]), sr=sr, hop_length=128)
    mf = librosa.mel_frequencies(n_mels=n_mels, fmin=30, fmax=11000)
    lo = mf < 120; mid = (mf >= 150) & (mf < 400); hi = mf > 5000; wire = (mf >= 2000) & (mf < 5000); tom = (mf >= 70) & (mf < 300)
    feats, info = [], []
    for x in onsets:
        a = np.searchsorted(t, x + 0.005); b = np.searchsorted(t, x + 0.06); p = np.searchsorted(t, x - 0.03)
        if b >= L.shape[1] or a >= b: continue
        att = L[:, a:b].mean(1); pre = L[:, max(p, 0)]
        rise = np.maximum(att - pre, 0)                 # lo que apareció con el golpe
        shape = att - att.max()
        k1 = np.searchsorted(t, x + 0.15); k2 = np.searchsorted(t, x + 0.30)
        dec_lo = L[lo, a:b].mean() - L[lo, min(k1, L.shape[1] - 1)].mean()
        dec_hi = L[hi, a:b].mean() - L[hi, min(k2, L.shape[1] - 1)].mean()
        k3 = np.searchsorted(t, x + 0.20)
        dec_tom = L[tom, a:b].mean() - L[tom, min(k3, L.shape[1] - 1)].mean()
        s0 = int((x + 0.02) * sr); s1 = int((x + 0.08) * sr)
        seg = y[s0:s1] * np.hanning(max(s1 - s0, 2))
        sp = np.abs(np.fft.rfft(seg, 8192)); f = np.fft.rfftfreq(8192, 1 / sr); m = (f >= 70) & (f < 400)
        pitch = f[m][np.argmax(sp[m])]
        feats.append(np.r_[shape / 10, rise / 20])
        info.append(dict(t=float(x), amp=float(att.max()), lo=float(rise[lo].mean()), mid=float(rise[mid].mean()),
                         hi=float(rise[hi].mean()), wire=float(rise[wire].mean()), dec_lo=float(dec_lo), dec_hi=float(dec_hi),
                         dec_tom=float(dec_tom), pitch=float(pitch)))
    return np.array(feats), info


def cluster(F, k=8, seed=0):
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(F)
    return km.labels_, km


def describe(info, labels, bar_starts=None, sub=16):
    out = []
    for c in sorted(set(labels)):
        idx = [i for i, l in enumerate(labels) if l == c]
        g = lambda k: float(np.median([info[i][k] for i in idx]))
        pos = None
        if bar_starts is not None:
            ph = []
            for i in idx:
                x = info[i]['t']; j = np.searchsorted(bar_starts, x) - 1
                if 0 <= j < len(bar_starts) - 1:
                    L = bar_starts[j + 1] - bar_starts[j]; ph.append(int(round((x - bar_starts[j]) / L * sub)) % sub)
            pos = np.bincount(ph, minlength=sub)
        out.append(dict(cluster=int(c), n=len(idx), amp=g('amp'), lo=g('lo'), mid=g('mid'), hi=g('hi'),
                        dec_lo=g('dec_lo'), dec_hi=g('dec_hi'), pitch=g('pitch'), pos=pos))
    return out


def label_onsets(info, labels, mapping, extra_bd_lo=20):
    """mapping: {cluster: ['SD'] | ['BD','CR'] ...}. Añade BD a un golpe de redoblante si la subida grave es muy fuerte."""
    out = []
    for d, l in zip(info, labels):
        inst = list(mapping.get(int(l), []))
        if 'SD' in inst and 'BD' not in inst and d['lo'] >= extra_bd_lo and d['pitch'] < 110: inst.append('BD')
        out.append(dict(d, cl=int(l), inst=inst))
    return out


def bar_grid_events(events, bar_starts, bar, sub=16, offset=0.0, window=None):
    """golpes de un compás cuantizados a `sub` subdivisiones; offset = corrección de fase (s)."""
    a, c = bar_starts[bar - 1] + offset, bar_starts[bar] + offset
    st = (c - a) / sub
    res = {}
    for e in events:
        if a - 0.45 * st <= e['t'] < c - 0.45 * st:
            q = (e['t'] - a) / st; s = int(round(q))
            if 0 <= s < sub: res.setdefault(s, {'inst': set(), 'amp': -99, 'res': q - s})
            if 0 <= s < sub:
                res[s]['inst'].update(e['inst']); res[s]['amp'] = max(res[s]['amp'], e['amp'])
    return res


def best_offset(events, bar_starts, bar, sub=16, span=0.45):
    a, c = bar_starts[bar - 1], bar_starts[bar]; st = (c - a) / sub
    xs = [e['t'] for e in events if a - st <= e['t'] < c and e['inst']]
    if len(xs) < 3: return 0.0
    best, bo = -1, 0.0
    for off in np.arange(-span * st, span * st, 0.003):
        sc = sum(np.exp(-(((x - a - off) / st - round((x - a - off) / st)) * st / 0.012) ** 2) for x in xs)
        if sc > best: best, bo = sc, off
    return float(bo)


def plot_cluster_bars(y, sr, events, bar_starts, bars, out, sub=16):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, librosa.display
    col = {'BD': 'red', 'SD': 'blue', 'HT': 'green', 'FT': 'darkgreen', 'CR': 'orange', 'HH': 'gray'}
    fig, axs = plt.subplots(len(bars), 1, figsize=(16, 2.5 * len(bars)))
    for ax, b in zip(np.atleast_1d(axs), bars):
        off = best_offset(events, bar_starts, b)
        a, c = bar_starts[b - 1] + off, bar_starts[b] + off
        t0, t1 = a - 0.1, c + 0.05
        seg = y[int(t0 * sr):int(t1 * sr)]
        S = librosa.amplitude_to_db(np.abs(librosa.stft(seg, n_fft=1024, hop_length=64)), ref=np.max)
        librosa.display.specshow(S, sr=sr, hop_length=64, y_axis='log', x_axis='time', ax=ax, cmap='gray_r', vmin=-60, vmax=0)
        st = (c - a) / sub
        for j in range(sub + 1):
            ax.axvline(a + j * st - t0, color='purple', lw=1.6 if j % 4 == 0 else 0.4)
            if j % 4 == 0 and j < sub: ax.text(a + j * st - t0 + 0.005, 9000, str(j // 4 + 1), color='purple')
        for e in events:
            if t0 <= e['t'] < t1:
                for k, i in enumerate(e['inst'] or ['?']):
                    ax.scatter(e['t'] - t0, 50 + 40 * k, s=80, color=col.get(i, 'black'), zorder=5)
                ax.text(e['t'] - t0, 3000, f"c{e['cl']}", fontsize=7, color='black')
        ax.set_title(f'compás {b}', fontsize=9); ax.set_xlabel('')
    plt.tight_layout(); plt.savefig(out, dpi=58); plt.close()


def rule_label(d, snare_pitch, min_rise=6):
    """etiqueta por golpe con umbrales calibrados por canción.
    - redoblante: parche con bordonero (subida 2-5 kHz) o tono del redoblante sin resonar
    - tom: parche sin bordonero que resuena (banda 70-300 Hz decae lento); HT/MT/FT por tono
    - bombo: subida grave con tono < 100 Hz (en esta clase de mezclas el bombo es largo: no exigir decaimiento)
    - crash: subida de agudos que se sostiene"""
    lo, mid, hi, wire = d['lo'], d['mid'], d['hi'], d.get('wire', 0)
    if max(lo, mid, hi, wire) < min_rise: return []
    inst = []
    p = d['pitch']
    near_sd = abs(p - snare_pitch) < 0.12 * snare_pitch
    head = mid >= 8 or (lo >= 8 and p >= 100)
    if head:
        ring = d.get('dec_tom', 99) < 9
        if wire >= 6 or (near_sd and not ring):
            inst.append('SD')
        elif d.get('dec_tom', 0) < -5:
            pass                     # la energía grave CRECE después: no es ataque de tom (fuga del bajo / bombo largo)
        elif ring or not near_sd:
            inst.append('HT' if p >= 1.2 * snare_pitch else ('MT' if p >= 0.72 * snare_pitch else 'FT'))
        else:
            inst.append('SD')
    if lo >= 12 and p < 100:
        inst.append('BD')
        if 'FT' in inst and mid < lo: inst.remove('FT')   # el cuerpo del bombo no es un tom de piso
        # el 'clic' del bombo sube la banda media: no es redoblante salvo que el medio domine o haya bordonero fuerte
        if 'SD' in inst and mid < 0.8 * lo and wire < 10: inst.remove('SD')
    if hi >= 15 and d['dec_hi'] < 6: inst.append('CR')
    return inst


def events_to_barspec(events, bar_starts, bar, sub=16, group=4):
    """golpes detectados de un compás -> BarSpec (manos: SD/HT/MT/FT/CR/HH/R, pies: BD)"""
    from notation import BarSpec
    off = best_offset(events, bar_starts, bar, sub)
    g = bar_grid_events(events, bar_starts, bar, sub, offset=off)
    hands, feet = {}, {}
    for s, d in g.items():
        h = sorted(i for i in d['inst'] if i != 'BD')
        if h: hands[s] = h
        if 'BD' in d['inst']: feet[s] = ['BD']
    return BarSpec(hands, feet, sub=sub, group=group)


def spec_key(spec):
    return (tuple(sorted((k, tuple(v)) for k, v in spec.h.items())), tuple(sorted(spec.f)))


def spec_diff(a, b):
    """número de golpes distintos entre dos compases (por instrumento y posición)"""
    A = {(k, i) for k, v in a.h.items() for i in v} | {(k, 'BD') for k in a.f}
    B = {(k, i) for k, v in b.h.items() for i in v} | {(k, 'BD') for k in b.f}
    return len(A ^ B)


BEAT_GRIDS = [('16', 4), ('8t', 3), ('16t', 6)]   # semicorcheas, tresillo de corchea, seisillo


def beat_grid_test(times, a, c, tie=0.035, min_hits=3, ratio=0.7, min_err16=0.14):
    """para un tiempo (a..c): ¿qué rejilla explica mejor los golpes? error normalizado al paso.
    Seisillo/tresillo solo si hay >= 2 golpes en posiciones que la rejilla de semicorcheas no tiene."""
    xs = [x for x in times if a - 0.03 <= x < c - 0.03]
    if len(xs) < min_hits: return '16', {}
    L = c - a; errs = {}
    for name, div in BEAT_GRIDS:
        st = L / div
        errs[name] = float(np.mean([abs((x - a) / st - round((x - a) / st)) for x in xs]))
    best = min(errs.values())
    grid = next(n for n, _ in BEAT_GRIDS if errs[n] <= best + tie)
    # en vivo el tempo flota: exigir que las semicorcheas encajen MAL y la rejilla ternaria claramente mejor
    if grid != '16' and not (errs['16'] >= min_err16 and errs[grid] <= ratio * errs['16']):
        grid = '16'
    if grid != '16':
        div = dict(BEAT_GRIDS)[grid]; st = L / div
        pos = [int(round((x - a) / st)) % div for x in xs]
        only = sum(1 for p in pos if (p * 4 / div) % 1 > 0.01)
        if only < 2: grid = '16'
    return grid, errs



def tuplet_beat_from_events(events, a, c, grid, onsets=None, classify=None):
    """instrumentos por posición de un tiempo en tresillo/seisillo. Ocupación = ataques fuertes (onsets) si se dan;
    instrumento = golpe etiquetado más cercano (±35 ms) o classify(t) como respaldo."""
    n = 6 if grid == '16t' else 3; st = (c - a) / n
    hands, feet = {}, {}
    if onsets is not None:
        for x in onsets:
            if not (a - 0.45 * st <= x < c - 0.45 * st): continue
            s = int(round((x - a) / st))
            if not 0 <= s < n: continue
            near = [e for e in events if abs(e['t'] - x) < 0.035 and e['inst']]
            inst = min(near, key=lambda e: abs(e['t'] - x))['inst'] if near else (classify(x) if classify else ['SD'])
            for i in (inst or ['SD']):
                (feet if i == 'BD' else hands).setdefault(s, set()).add(i)
        return {'grid': grid, 'hands': {k: sorted(v) for k, v in hands.items()}, 'feet': {k: sorted(v) for k, v in feet.items()}}
    for e in events:
        if a - 0.45 * st <= e['t'] < c - 0.45 * st and e['inst']:
            s = int(round((e['t'] - a) / st))
            if 0 <= s < n:
                for i in e['inst']:
                    (feet if i == 'BD' else hands).setdefault(s, set()).add(i)
    return {'grid': grid, 'hands': {k: sorted(v) for k, v in hands.items()}, 'feet': {k: sorted(v) for k, v in feet.items()}}


def parallel_consensus(specs, bars, max_diff=6):
    """compases paralelos (p. ej. cortes que se repiten cada 2 compases) deberían ser iguales: devuelve el patrón por mayoría
    por posición y la lista de compases que difieren, para marcarlos en revisión. En el audio, el crash del corte anterior
    enmascara los golpes del siguiente, así que la mayoría suele ser más fiable que cada compás por separado."""
    from collections import Counter
    votes = Counter(); n = len(bars)
    for b in bars:
        s = specs[b]
        for k, v in s.h.items():
            for i in v: votes[(k, i)] += 1
        for k in s.f: votes[(k, 'BD')] += 1
    keep = {key for key, c in votes.items() if c > n / 2}
    from notation import BarSpec
    h, f = {}, {}
    for k, i in keep:
        (f if i == 'BD' else h).setdefault(k, []).append(i)
    cons = BarSpec(h, f, sub=specs[bars[0]].sub, group=specs[bars[0]].group)
    diff = [b for b in bars if spec_diff(specs[b], cons) > 0]
    return cons, diff


def cluster_roles(desc):
    """rol de cada grupo por su centroide: 'BD' (subida grave dominante), 'SD' (medio + agudo fuertes),
    'HH' (golpes suaves solo de agudos), None (decidir con reglas)."""
    roles = {}
    for d in desc:
        lo, mid, hi = d['lo'], d['mid'], d['hi']
        if lo >= 15 and mid < 0.8 * lo: roles[d['cluster']] = 'BD'
        elif mid >= 20 and hi >= 8: roles[d['cluster']] = 'SD'
        elif max(lo, mid) < 2 and hi < 6: roles[d['cluster']] = 'HH'
        else: roles[d['cluster']] = None
    return roles


def hybrid_label(d, cl, roles, snare_pitch):
    """bombo/redoblante por el grupo (más estable cuando los grupos son limpios); toms y crash por reglas."""
    r = roles.get(cl)
    base = rule_label(d, snare_pitch)
    if r == 'BD':
        inst = ['BD'] + [i for i in base if i == 'CR']
    elif r == 'SD':
        inst = ['SD'] + [i for i in base if i in ('CR', 'BD')]
    elif r == 'HH':
        # el hi-hat se escribe por sección; pero un golpe con subida fuerte de parche dentro de un grupo de hi-hat
        # es un tom/redoblante raro que el agrupamiento no separó (los toms son pocos y no forman grupo propio)
        inst = base if max(d['lo'], d['mid']) >= 8 else []
    else:
        inst = [i for i in base if i != 'SD'] if 'BD' in base and d['mid'] < 0.8 * d['lo'] else base
    return inst


def hands_from_onsets(y, sr, onsets, a, c, snare_pitch, sub=16, kick_slots=(0, 4, 8, 12)):
    """manos de un compás sin hi-hat (puentes con bombo + toms), por TONO y no por bordonero.
    lección (Prófugos, puente): sin hi-hat, el bombo y los toms hacen vibrar el bordonero por simpatía, así que 'wire'
    deja de distinguir redoblante de tom. Reglas:
      tono >= 0.88×redoblante: redoblante si bordonero >= 10, si no tom agudo;  0.70–0.88: tom agudo;
      0.45–0.70 fuera de los golpes de bombo y con medio >= grave: tom de piso;  agudos >= 25 con poco cuerpo: crash.
    Dos golpes de mano a < 0.35 semicorchea = apoyatura sobre el segundo."""
    F, info = onset_features(y, sr, np.array(onsets))
    st = (c - a) / sub
    hits = []
    for d in info:
        q = (d['t'] - a) / st; s = int(round(q))
        if not 0 <= s < sub: continue
        lo, mid, wire, hi, p = d['lo'], d['mid'], d['wire'], d['hi'], d['pitch']
        inst = []
        if hi >= 25 and mid < 12: inst.append('CR')
        elif p >= 0.88 * snare_pitch: inst.append('SD' if wire >= 10 else 'HT')
        elif p >= 0.70 * snare_pitch: inst.append('HT')
        elif p >= 0.45 * snare_pitch and s not in kick_slots and mid >= lo: inst.append('FT')
        if inst: hits.append((d['t'], s, inst))
    hands, grace = {}, {}
    for i, (t, s, inst) in enumerate(hits):
        nxt = hits[i + 1] if i + 1 < len(hits) else None
        if nxt and nxt[0] - t < 0.35 * st and inst[0] != 'CR' and nxt[2][0] != 'CR':
            grace[nxt[1]] = grace.get(nxt[1], 0) + 1; continue
        v = hands.setdefault(s, [])
        for x in inst:
            if x not in v: v.append(x)
    return hands, grace
