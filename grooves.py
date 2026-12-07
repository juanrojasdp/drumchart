"""
grooves.py — grooves por promedio sincronizado sobre una rejilla VARIABLE (cada compás con sus propios tiempos).

slot_times(beats, down_idx, bar, sub_per_beat, beats_per_bar) -> tiempos de cada subdivisión del compás
SlotAnalyzer(drums_path).table(bars, ...)                     -> ataque medio por banda en cada subdivisión
"""
import numpy as np, librosa

BANDS = {'HH': (7000, 11000), 'SDn': (1000, 4000), 'SDb': (150, 280), 'mid': (400, 900), 'BD': (30, 90)}


def slot_times(allbeats, bar, sub_per_beat=4, beats_per_bar=4, first_down=0):
    i0 = first_down + (bar - 1) * beats_per_bar
    out = []
    for k in range(beats_per_bar):
        a, b = allbeats[i0 + k], allbeats[i0 + k + 1]
        out += [a + (b - a) * j / sub_per_beat for j in range(sub_per_beat)]
    return np.array(out)


class SlotAnalyzer:
    def __init__(self, path, sr=22050, hop=64):
        y, _ = librosa.load(path, sr=sr)
        S = np.abs(librosa.stft(y, n_fft=1024, hop_length=hop)); f = librosa.fft_frequencies(sr=sr, n_fft=1024)
        L = np.log1p(1000 * S)
        self.t = librosa.frames_to_time(np.arange(S.shape[1]), sr=sr, hop_length=hop)
        self.F = {}
        for k, (lo, hi) in BANDS.items():
            e = L[(f >= lo) & (f < hi)].mean(0); self.F[k] = np.maximum(0, np.diff(e, prepend=e[0]))
        # nivel en agudos para medir decaimiento (hi-hat cerrado vs abierto)
        self.H = 10 * np.log10((S[f > 6000] ** 2).sum(0) + 1e-9)

    def val(self, k, c, w0=0.025, w1=0.035):
        m = (self.t >= c - w0) & (self.t < c + w1); return self.F[k][m].max() if m.any() else 0.0

    def decay(self, c, d=0.09):
        i0 = np.searchsorted(self.t, c + 0.012); i1 = np.searchsorted(self.t, c + d)
        return self.H[i0] - self.H[i1]

    def table(self, allbeats, bars, ref=None, **kw):
        V = {k: [] for k in BANDS}; D = []
        for b in bars:
            st = slot_times(allbeats, b, **kw)
            for k in BANDS: V[k].append([self.val(k, c) for c in st])
            D.append([self.decay(c) for c in st])
        M = {k: np.mean(V[k], 0) for k in BANDS}
        if ref is not None: M = {k: M[k] / ref[k] for k in BANDS}
        return M, np.median(D, 0)

    def ref(self, allbeats, bars, **kw):
        return {k: np.percentile(np.concatenate([[self.val(k, c) for c in slot_times(allbeats, b, **kw)] for b in bars]), 97) for k in BANDS}


def print_table(name, M, D=None, labels=None):
    n = len(next(iter(M.values())))
    labels = labels or (['1', 'e', '&', 'a', '2', 'e', '&', 'a', '3', 'e', '&', 'a', '4', 'e', '&', 'a'] * 4)[:n]
    print(f"\n== {name}")
    print('      ' + ' '.join(f'{l:>3}' for l in labels))
    for k in ['HH', 'SDn', 'SDb', 'mid', 'BD']:
        print(f'{k:5s} ' + ' '.join(f'{int(round(v * 100)):3d}' for v in M[k]))
    if D is not None:
        print('decay ' + ' '.join(f'{int(round(v)):3d}' for v in D))


def ride_bell_test(drums_path, on_times, off_times, sr=22050):
    """¿patrón campana/cuerpo del ride? La campana es mucho más 'tonal' (picos fijos 1-8 kHz) que el cuerpo.
    Compara el espectro del ataque en golpes a tiempo vs a contratiempo. Ratio > 2 => campana a tiempo, cuerpo a contratiempo.
    (Control: con hi-hat el ratio sale ~1.)"""
    y, _ = librosa.load(drums_path, sr=sr)
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=128)); f = librosa.fft_frequencies(sr=sr, n_fft=2048)
    t = librosa.frames_to_time(np.arange(S.shape[1]), sr=sr, hop_length=128)
    def tonal(times):
        acc = []
        for c in times:
            m = (t >= c + 0.005) & (t < c + 0.06); pre = (t >= c - 0.06) & (t < c - 0.01)
            acc.append(np.maximum(S[:, m].mean(1) - S[:, pre].mean(1), 0))
        x = np.mean(acc, 0)[(f >= 1000) & (f < 8000)]
        return float(np.sort(x)[-20:].mean() / (np.median(x) + 1e-9))
    a, b = tonal(on_times), tonal(off_times)
    return dict(tonal_on=round(a, 1), tonal_off=round(b, 1), ratio=round(a / (b + 1e-9), 2), bell_bow=a / (b + 1e-9) > 2)


def parity_kick_report(analyzer, allbeats, bars, slot, known_slot, start_bar, base_slots=(1, 3, 5, 13)):
    """¿el bombo en `slot` aparece cada 2 compases? Compara compases 1º/2º de cada par y mide si el bombo es
    DETECTABLE en esta mezcla (bombo conocido vs semicorcheas vacías). Si no es detectable, hay que marcarlo como dudoso."""
    v = lambda b, s: analyzer.val('BD', slot_times(allbeats, b)[s])
    odd = [v(b, slot) for b in bars if (b - start_bar) % 2 == 0]; even = [v(b, slot) for b in bars if (b - start_bar) % 2 == 1]
    base = np.median([v(b, s) for b in bars for s in base_slots]); known = np.median([v(b, known_slot) for b in bars])
    detectable = known > 3 * base and known > 0.3
    return dict(first_of_pair=round(float(np.median(odd)), 2), second_of_pair=round(float(np.median(even)), 2),
                empty=round(float(base), 2), known_kick=round(float(known), 2), kick_detectable=bool(detectable),
                note='la banda grave tiene fugas (bajo) en los tiempos fuertes: confirmar con el músico' if not detectable or abs(np.median(odd) - np.median(even)) < 0.15 else '')


def hihat_profile(drums_path, allbeats, bars, sr=22050, lo=7000, hi=11000, offset=-0.022):
    """por semicorchea: subida del ataque agudo y 'sostén' (cuánto cae el agudo antes de la siguiente semicorchea).
    cerrado = cae mucho (>8 dB); abierto = casi no cae (<4 dB). Devuelve (subida, caída) promediadas."""
    import scipy.signal as ss
    y, _ = librosa.load(drums_path, sr=sr)
    sos = ss.butter(4, [lo / (sr / 2), min(hi, sr / 2 - 50) / (sr / 2)], 'band', output='sos')
    e = librosa.feature.rms(y=ss.sosfiltfilt(sos, y), frame_length=256, hop_length=32)[0]
    E = 20 * np.log10(e + 1e-9); t = librosa.times_like(e, sr=sr, hop_length=32)
    R, Dp = [], []
    for b in bars:
        st = slot_times(allbeats, b) + offset
        L = (allbeats[4 * b] - allbeats[4 * (b - 1)]) / 16 if 4 * b < len(allbeats) else st[1] - st[0]
        r, d = [], []
        for c in st:
            pk = E[(t >= c - 0.01) & (t < c + 0.03)].max()
            pre = E[(t >= c - 0.03) & (t < c - 0.005)].mean()
            late = E[(t >= c + 0.7 * L) & (t < c + 0.95 * L)].mean()
            r.append(pk - pre); d.append(pk - late)
        R.append(r); Dp.append(d)
    return np.mean(R, 0), np.mean(Dp, 0)


def hihat_presence(drums_path, allbeats, nbars, sr=22050, lo=7000, hi=11000, offset=-0.022):
    """por compás: subida mediana del agudo en las semicorcheas SIN golpe fuerte de parche (e, a), en dB.
    Sirve para no inventar hi-hat en compases escasos (anacrusas, cortes) ni en puentes sin hi-hat."""
    import scipy.signal as ss
    y, _ = librosa.load(drums_path, sr=sr)
    sos = ss.butter(4, [lo / (sr / 2), min(hi, sr / 2 - 50) / (sr / 2)], 'band', output='sos')
    e = librosa.feature.rms(y=ss.sosfiltfilt(sos, y), frame_length=256, hop_length=32)[0]
    E = 20 * np.log10(e + 1e-9); t = librosa.times_like(e, sr=sr, hop_length=32)
    out = {}
    for b in range(1, nbars + 1):
        if 4 * b >= len(allbeats): break
        st = slot_times(allbeats, b) + offset
        r = []
        for k in (1, 3, 5, 7, 9, 11, 13, 15):
            c = st[k]
            pk = E[(t >= c - 0.01) & (t < c + 0.03)]; pre = E[(t >= c - 0.03) & (t < c - 0.005)]
            if len(pk) and len(pre): r.append(pk.max() - pre.mean())
        out[b] = float(np.median(r)) if r else 0.0
    return out
