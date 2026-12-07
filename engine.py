"""motor v2 para partituras: Beat This (pulsos/unos, conteo por duración) + ADTOF (golpes por clase) + reglas finas.
Devuelve la rejilla (DOWN, AB) y los eventos en el formato que usa Builder."""
import sys, numpy as np, librosa
sys.path.insert(0, '/home/claude/drumchart')
from bench import auto as A
from adtof import peaks, THR, ORDER
from templates import tone


def grid(mix, cache, meter=None, dur_w=16, first=None, last=None):
    """first/last: primer y último golpe real (los eventos con umbral bajo en tramos suaves); si no, el inicio de la música.
    Lección crushcrushcrush: el detector de inicio de la música agarró un ruido en 0.0 s y abrió un compás vacío."""
    p = A.run_v6(mix, cache=cache, dur_w=dur_w)
    d = p['downbeats']; sf, sl = (first, last) if first is not None else (p['song_first'], max(p['song_last'], p['last']))
    bl = float(np.median(np.diff(d)))
    while d[-1] <= sl + 0.06: d = np.r_[d, d[-1] + bl]            # el último golpe (aunque caiga justo en el "uno") abre su compás
    while d[0] > sf + 0.06: d = np.r_[d[0] - bl, d]
    i0 = max(np.searchsorted(d, sf + 0.06, 'right') - 1, 0); i1 = np.searchsorted(d, sl + 0.06, 'right')   # compás del último ataque
    D = d[i0:i1 + 1]
    m = meter or p['meter']
    AB = np.concatenate([np.linspace(D[k], D[k + 1], m + 1)[:-1] for k in range(len(D) - 1)] + [D[-1:]])
    return D, AB, m, p


def events(mix, drums_stem, cache, quiet_factor=0.6, quiet_db=-25):
    """golpes ADTOF. En tramos suaves (nivel de batería < quiet_db respecto del máximo) se baja el umbral
    (intros en crescendo quedan por debajo del umbral global). Toms partidos por tono (85-140 Hz piso, si no agudo);
    hi-hat abierto si el agudo casi no cae en 150 ms; platillo = crash."""
    z = np.load(cache); act = z['act']
    yd, sr = librosa.load(drums_stem, sr=22050)
    rms = librosa.feature.rms(y=yd, hop_length=220)[0]; lv = 20 * np.log10(rms + 1e-9); lv -= lv.max()   # ~100 fps
    ev = []
    for k, c in enumerate(ORDER):
        a = act[:, k]
        loud = peaks(a, THR[c])
        q = peaks(a, THR[c] * quiet_factor)
        # lección crushcrushcrush: el umbral bajo solo vale donde NO hay golpes normales cerca (intros en crescendo);
        # aplicado en estrofas suaves inventó redoblantes y hi-hats abiertos (fill falso del c. 8, redoblante en el pre-coro)
        q = [t for t in q if lv[min(int(t * 100), len(lv) - 1)] < quiet_db and np.min(np.abs(loud - t), initial=9) > 1.0]
        for t in sorted(list(loud) + list(q)):
            inst = {'BD': 'BD', 'SD': 'SD', 'HH': 'HH', 'CY': 'CR'}.get(c)
            pitch = None
            if c == 'TT':
                pitch = tone(yd, sr, t, fmin=85, fmax=400); inst = 'FT' if pitch < 140 else 'HT'
            if c == 'HH':
                i = int(t * sr); h = yd[i: i + int(0.17 * sr)]
                if len(h) > 1000:
                    import scipy.signal as ss
                    e = librosa.feature.rms(y=ss.sosfiltfilt(ss.butter(4, 6000 / (sr / 2), 'high', output='sos'), h), frame_length=256, hop_length=128)[0]
                    if 20 * np.log10((e[:3].max() + 1e-9) / (e[-3:].mean() + 1e-9)) < 6: inst = 'HO'
            ev.append(dict(t=float(t), inst=[inst], amp=float(a[min(int(t * 100), len(a) - 1)]), pitch=pitch or 0.0))
    # golpes simultáneos (≤ 25 ms) se juntan
    ev.sort(key=lambda e: e['t']); out = []
    for e in ev:
        if out and e['t'] - out[-1]['t'] <= 0.025:
            out[-1]['inst'] = sorted(set(out[-1]['inst'] + e['inst'])); out[-1]['amp'] = max(out[-1]['amp'], e['amp'])
        else: out.append(dict(e))
    return out


def section_groove(specs, a, z, min_share=0.5):
    """groove de una sección = lo que aparece en ≥ min_share de sus compases, por semicorchea e instrumento"""
    from notation import BarSpec
    from collections import Counter
    H, F = Counter(), Counter(); n = 0
    for b in range(a, z + 1):
        sp = specs.get(b)
        if sp is None: continue
        n += 1
        for s, v in sp.h.items():
            for i in v: H[(s, i)] += 1
        for s, v in sp.f.items():
            for i in v: F[(s, i)] += 1
    h, f = {}, {}
    for (s, i), c in H.items():
        if c >= min_share * n: h.setdefault(s, []).append(i)
    for (s, i), c in F.items():
        if c >= min_share * n: f.setdefault(s, []).append(i)
    return BarSpec(h, f, sub=16, group=4)


def first_last_hit(cache, thr=0.08):
    """primer y último instante con activación de batería (cualquier clase) ≥ thr: incluye intros muy suaves"""
    z = np.load(cache); a = z['act'].max(1); idx = np.where(a >= thr)[0]
    return idx[0] / 100.0, idx[-1] / 100.0


def kick_bleed_filter(specs, a, z, share=0.75, bars_share=0.6, quarter_share=0.8):
    """lección crushcrushcrush (pre-coro, subidas, puente): ADTOF marca 'tom' en golpes de bombo con mucho cuerpo.
    Es resonancia del bombo cuando, en la sección: los toms aparecen en la mayoría de los compases (≥ bars_share),
    caen casi siempre con el bombo (≥ share) y casi siempre en negras (≥ quarter_share). Los fills con toms (ocasionales)
    y los patrones de toms en corcheas (intro) no cumplen y se conservan."""
    tot = co = qn = nb = withtom = 0
    for b in range(a, z + 1):
        sp = specs.get(b)
        if sp is None: continue
        nb += 1; has = False
        for s, v in sp.h.items():
            if any(i in ('FT', 'HT', 'MT') for i in v):
                tot += 1; co += s in sp.f; qn += s % 4 == 0; has = True
        withtom += has
    if tot and nb and withtom / nb >= bars_share and co / tot >= share and qn / tot >= quarter_share:
        for b in range(a, z + 1):
            sp = specs.get(b)
            if sp is None: continue
            for s in list(sp.h):
                sp.h[s] = [i for i in sp.h[s] if i not in ('FT', 'HT', 'MT')]
                if not sp.h[s]: del sp.h[s]
        return True
    return False


def kick_under_toms(ev, downs, win=4, share=0.8, sub=16):
    """lección crushcrushcrush (puente) + banco de pruebas (bombo con tom: 70 % detectado vs 89 % solo):
    si en los compases vecinos (±win) el bombo está en una posición de negra en ≥ share de los compases, y en este compás
    hay tom en esa posición pero no bombo, el bombo está tapado por el tom: se agrega.
    ev: dict clase -> tiempos (formato del banco: BD, SD, TT, HH, CY)."""
    downs = np.asarray(downs); bd = list(ev['BD']); tt = np.asarray(ev['TT'])
    def slots(times, i):
        a, c = downs[i], downs[i + 1]
        return {int(round((t - a) / (c - a) * sub)) % sub for t in times if a - 0.03 <= t < c - 0.03}
    n = len(downs) - 1
    B = [slots(ev['BD'], i) for i in range(n)]; T = [slots(tt, i) for i in range(n)]
    add = []
    for i in range(n):
        for s in T[i] - B[i]:
            if s % (sub // 4): continue
            nb = [j for j in range(max(0, i - win), min(n, i + win + 1)) if j != i]
            if nb and np.mean([s in B[j] for j in nb]) >= share:
                add.append(downs[i] + s * (downs[i + 1] - downs[i]) / sub)
    out = dict(ev); out['BD'] = np.sort(np.r_[np.asarray(ev['BD']), add]); return out, len(add)


def cymbal_runs_to_hihat(ev, min_run=4, tol=0.12):
    """lección (R U Mine, banco real): ADTOF mete el hi-hat ABIERTO en la clase 'platillo'. Un crash es un golpe aislado
    (o pocos); una serie regular de 'platillos' (≥ min_run golpes con el mismo intervalo, ±tol) es hi-hat abierto (o ride).
    Esos golpes pasan a 'HO'."""
    cr = [i for i, e in enumerate(ev) if 'CR' in e['inst']]
    t = np.array([ev[i]['t'] for i in cr])
    mark = np.zeros(len(cr), bool)
    i = 0
    while i < len(cr) - 1:
        j = i + 1; d0 = t[j] - t[i]
        while j + 1 < len(cr) and abs((t[j + 1] - t[j]) - d0) <= tol * d0: j += 1
        if j - i + 1 >= min_run and d0 < 1.0: mark[i:j + 1] = True
        i = j if j > i + 1 else i + 1
    for k, ok in zip(cr, mark):
        if ok:
            ev[k]['inst'] = sorted(set(['HO' if x == 'CR' else x for x in ev[k]['inst']]))
    return ev, int(mark.sum())
