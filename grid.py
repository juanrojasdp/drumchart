"""
grid.py — rejilla rítmica para grabaciones con o sin metrónomo.

beat_grid(drums)        -> tiempos de cada pulso, ajustados a los golpes reales (tempo variable)
tempo_report(beats)     -> tempo medio, deriva y si parece grabado con click
subdivision_test(...)   -> binario vs ternario midiendo dónde caen los onsets DENTRO de cada pulso local
downbeat_phase(...)     -> en qué pulso de cada grupo cae el "1" (backbeat del redoblante + bombo)
"""
import numpy as np, librosa, scipy.signal as ss


def _band_onsets(y, sr, lo, hi, hop=64, delta=0.2):
    sos = ss.butter(4, [lo / (sr / 2), hi / (sr / 2)], 'band', output='sos')
    o = librosa.onset.onset_strength(y=ss.sosfiltfilt(sos, y), sr=sr, hop_length=hop)
    return librosa.onset.onset_detect(onset_envelope=o, sr=sr, hop_length=hop, units='time', delta=delta, wait=6, backtrack=False)


def beat_grid(path, sr=22050, start_bpm=120, refine_win=0.045):
    y, _ = librosa.load(path, sr=sr)
    o = librosa.onset.onset_strength(y=y, sr=sr, hop_length=128)
    tempo, beats = librosa.beat.beat_track(onset_envelope=o, sr=sr, hop_length=128, units='time',
                                           start_bpm=start_bpm, tightness=60)
    # ajustar cada pulso al golpe fuerte (bombo/redoblante) más cercano, y suavizar
    strong = np.sort(np.concatenate([_band_onsets(y, sr, 35, 110), _band_onsets(y, sr, 150, 300)]))
    ref = beats.copy()
    for i, b in enumerate(beats):
        j = np.searchsorted(strong, b)
        cand = [strong[k] for k in (j - 1, j) if 0 <= k < len(strong) and abs(strong[k] - b) < refine_win]
        if cand: ref[i] = min(cand, key=lambda x: abs(x - b))
    # suavizado: mediana de 5 sobre los intervalos para quitar saltos de un golpe adelantado
    ibi = np.diff(ref)
    ibi_s = ss.medfilt(ibi, 5)
    bad = np.abs(ibi - ibi_s) > 0.12 * ibi_s
    sm = ref.copy()
    for i in range(1, len(sm)):
        if bad[i - 1]:
            sm[i] = sm[i - 1] + ibi_s[i - 1]
    return sm, float(np.atleast_1d(tempo)[0]), y


def tempo_report(beats, win=8):
    ibi = np.diff(beats)
    bpm = 60 / ibi
    loc = np.array([60 / np.median(ibi[max(0, i - win):i + win]) for i in range(len(ibi))])
    # con click: la desviación de una recta (tempo fijo) es pequeña (<20 ms)
    i = np.arange(len(beats)); p = np.polyfit(i, beats, 1)
    resid = beats - np.polyval(p, i)
    return dict(bpm_mean=float(60 / p[0]), bpm_min=float(np.percentile(loc, 2)), bpm_max=float(np.percentile(loc, 98)),
                resid_ms_std=float(resid.std() * 1000), resid_ms_max=float(np.abs(resid).max() * 1000),
                likely_click=bool(resid.std() < 0.02), local_bpm=loc)


def subdivision_test(onsets, beats):
    """fase de cada onset dentro de su pulso local (0..1). Ternario: picos en 1/3, 2/3; binario: en 1/2 (y 1/4, 3/4)."""
    ph = []
    for x in onsets:
        j = np.searchsorted(beats, x) - 1
        if 0 <= j < len(beats) - 1:
            ph.append((x - beats[j]) / (beats[j + 1] - beats[j]))
    ph = np.array(ph)
    def err(div):
        g = np.round(ph * div) / div; return float(np.mean(np.abs(ph - g)))
    hist, _ = np.histogram(ph, bins=24, range=(0, 1))
    mass = lambda c, w=0.04: int(((ph > c - w) & (ph < c + w)).sum())
    return dict(err_bin2=err(2), err_bin4=err(4), err_ter3=err(3), err_ter6=err(6),
                at_half=mass(0.5), at_thirds=mass(1 / 3) + mass(2 / 3), at_quarters=mass(0.25) + mass(0.75), hist=hist)


def downbeat_phase(y, sr, beats, n=4):
    """para un compás de n pulsos: en qué fase cae el bombo fuerte vs el redoblante (backbeat)."""
    def at(lo, hi):
        sos = ss.butter(4, [lo / (sr / 2), hi / (sr / 2)], 'band', output='sos'); e = np.abs(ss.sosfiltfilt(sos, y))
        return np.array([e[int((b - 0.02) * sr):int((b + 0.05) * sr)].max() if b + 0.05 < len(y) / sr else 0 for b in beats])
    K, S = at(35, 100), at(150, 300)
    res = {}
    for ph in range(n):
        idx = np.arange(len(beats)); sel = (idx - ph) % n
        res[ph] = dict(kick=[float(K[sel == k].mean()) for k in range(n)], snare=[float(S[sel == k].mean()) for k in range(n)])
    return K, S, res


def robust_grid(drums_path, mix_path, sr=22050, hop=128, start_bpm=None, tightness=800, silence_db=-45, snap=0.04):
    """rejilla para grabaciones con paradas/silencios de batería y sin click (aprendido en R U Mine):
    envolvente combinada (batería donde suena, mezcla donde no) + beat_track con tightness alta,
    cada pulso ajustado al golpe fuerte más cercano (±snap) y suavizado con ajuste lineal local de 9 pulsos."""
    yd, _ = librosa.load(drums_path, sr=sr); ym, _ = librosa.load(mix_path, sr=sr)
    od = librosa.onset.onset_strength(y=yd, sr=sr, hop_length=hop); om = librosa.onset.onset_strength(y=ym, sr=sr, hop_length=hop)
    od /= np.percentile(od, 99); om /= np.percentile(om, 99)
    n = min(len(od), len(om))
    act = 20 * np.log10(librosa.feature.rms(y=yd, hop_length=hop)[0][:n] + 1e-9) > silence_db
    env = np.where(act, od[:n], 0.6 * om[:n])
    if start_bpm is None:
        start_bpm = float(np.atleast_1d(librosa.feature.tempo(onset_envelope=env, sr=sr, hop_length=hop))[0])
    _, bt = librosa.beat.beat_track(onset_envelope=env, sr=sr, hop_length=hop, units='time', start_bpm=start_bpm, tightness=tightness)
    strong = np.sort(np.concatenate([_band_onsets(yd, sr, 35, 110), _band_onsets(yd, sr, 150, 300)]))
    ref = bt.copy()
    for i, b in enumerate(bt):
        j = np.searchsorted(strong, b)
        c = [strong[k] for k in (j - 1, j) if 0 <= k < len(strong) and abs(strong[k] - b) < snap]
        if c: ref[i] = min(c, key=lambda x: abs(x - b))
    sm = ref.copy()
    for i in range(len(ref)):
        a, z = max(0, i - 4), min(len(ref), i + 5); idx = np.arange(a, z); p = np.polyfit(idx, ref[a:z], 1)
        pred = np.polyval(p, i); sm[i] = pred if abs(ref[i] - pred) > 0.025 else 0.5 * (ref[i] + pred)
    return sm, start_bpm, yd


def downbeat_by_harmony(beats, other_path, bass_path, sr=22050, n=4, seg=32):
    """fase del '1': mayor novedad armónica (croma de bajo+otros por pulso). Devuelve fase global y por segmento."""
    yo, _ = librosa.load(other_path, sr=sr); yb, _ = librosa.load(bass_path, sr=sr)
    C = librosa.feature.chroma_cqt(y=yo + yb, sr=sr, hop_length=512); ct = librosa.times_like(C, sr=sr, hop_length=512)
    cb = np.array([C[:, (ct >= beats[i]) & (ct < beats[i + 1])].mean(1) for i in range(len(beats) - 1)])
    cn = cb / (np.linalg.norm(cb, axis=1, keepdims=True) + 1e-9); nv = np.r_[0, 1 - np.sum(cn[1:] * cn[:-1], 1)]
    glob = [float(nv[p::n].mean()) for p in range(n)]
    per = []
    for a in range(0, len(nv) - seg, seg):
        s = np.arange(a, a + seg); per.append((float(beats[a]), int(np.argmax([nv[s[s % n == p]].mean() for p in range(n)]))))
    return int(np.argmax(glob)), glob, per



def extend_to_last_hit(down, allbeats, onsets, tol=0.06, max_add=8):
    """la rejilla debe llegar hasta el último golpe de batería (lección R U Mine y Prófugos: el último compás —una negra
    de bombo— empieza justo donde terminaba la rejilla y se perdía). Agrega compases con la duración del último."""
    down = list(down); ab = list(allbeats)
    blen = down[-1] - down[-2]; added = 0
    while len(onsets) and onsets.max() >= down[-1] - tol and added < max_add:
        st = down[-1]
        for k in range(1, 5): ab.append(st + k * blen / 4)
        down.append(st + blen); added += 1
    return np.array(down), np.array(ab), added
