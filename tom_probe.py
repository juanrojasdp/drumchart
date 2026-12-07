"""sonda por golpe para secciones de toms: tono resonante y bandas, por semicorchea"""
import numpy as np, librosa, scipy.signal as ss
def probe(y, sr, a, c, sub=16, delta=0.03, fmin=60, fmax=350):
    o = librosa.onset.onset_detect(y=y, sr=sr, units='time', delta=delta, backtrack=False, hop_length=128)
    o = o[(o > a - 0.04) & (o < c - 0.04)]
    st = (c - a) / sub; out = []
    for t in o:
        i = int(t * sr)
        w = y[i + int(0.015 * sr): i + int(0.13 * sr)]
        if len(w) < 256: continue
        W = np.abs(np.fft.rfft(w * np.hanning(len(w)), 8192)); f = np.fft.rfftfreq(8192, 1 / sr)
        def band(l, h): return 20 * np.log10(W[(f >= l) & (f < h)].mean() + 1e-9)
        m = (f >= fmin) & (f < fmax); pk = f[m][np.argmax(W[m])]
        pre = y[max(0, i - int(0.03 * sr)): i]; post = y[i: i + int(0.03 * sr)]
        rise = 20 * np.log10((np.abs(post).max() + 1e-9) / (np.abs(pre).max() + 1e-9))
        h = y[i + int(0.01 * sr): i + int(0.20 * sr)]
        hh = librosa.feature.rms(y=ss.sosfiltfilt(ss.butter(4, 6000 / (sr / 2), 'high', output='sos'), h), frame_length=256, hop_length=128)[0] if len(h) > 600 else np.array([1, 1])
        hdrop = 20 * np.log10((hh[:3].max() + 1e-9) / (hh[-3:].mean() + 1e-9))
        out.append(dict(t=t, s=(t - a) / st, pk=pk, lo=band(40, 90), tom=band(90, 260), wire=band(2500, 6000), hi=band(7000, 11000), rise=rise, hdrop=hdrop))
    return out


def bar_from_probe(y, sr, a, c, snare_pitch=207.0, kick_quarters=True):
    """compás de puente (bombo + toms, sin hi-hat) por tono resonante de cada golpe.
    lección (Prófugos): sin hi-hat el bordonero suena por simpatía; lo que separa los tambores es el TONO:
      redoblante ≈ su tono (≥ 0.94×) con bordonero; tom agudo 150-195 Hz; tom de piso 115-150 Hz; < 115 Hz = bombo.
    kick_quarters: el músico confirmó bombo en negras; si False, el bombo sale de lo detectado (p. ej. el corte final)."""
    hands, feet = {}, {}
    for d in probe(y, sr, a, c):
        s = int(round(d['s']))
        if abs(d['s'] - s) > 0.4 or not 0 <= s < 16: continue
        pk = d['pk']
        if d['tom'] < 8 and d['lo'] < 15: continue        # demasiado débil: sangrado o resonancia
        if pk >= 0.94 * snare_pitch and d['wire'] >= -3: inst = 'SD'
        elif 150 <= pk < 0.94 * snare_pitch and d['lo'] < 22: inst = 'HT'
        elif 115 <= pk < 150: inst = 'FT'
        elif pk < 115 and d['lo'] >= 19: feet.setdefault(s, ['BD']); continue
        elif pk < 115: inst = 'FT'
        else: continue
        v = hands.setdefault(s, [])
        if inst not in v: v.append(inst)
    if kick_quarters: feet = {0: ['BD'], 4: ['BD'], 8: ['BD'], 12: ['BD']}
    return hands, feet
