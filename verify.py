"""verify.py — compara una partitura expandida (lista de BarSpec por compás) contra la pista de batería.
Mide, por semicorchea, si hay ataque de bombo / redoblante (flux por banda) y calcula aciertos, falsos y omitidos.
Las diferencias que se repiten en la misma posición señalan notas que faltan o sobran en la transcripción."""
import numpy as np, librosa

def flux_bands(path, sr=22050, hop=64):
    y, _ = librosa.load(path, sr=sr)
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=hop)); f = librosa.fft_frequencies(sr=sr, n_fft=1024)
    L = np.log1p(1000 * S)
    def fl(lo, hi):
        e = L[(f >= lo) & (f < hi)].mean(0); return np.maximum(0, np.diff(e, prepend=e[0]))
    return librosa.frames_to_time(np.arange(S.shape[1]), sr=sr, hop_length=hop), {'BD': fl(30, 90), 'SD': fl(150, 280)}

def verify(X, bar_times, bar_len, path, sub=12, ref_bars=None, ref_slots=None, th=0.45, fill_bars=()):
    t, F = flux_bands(path)
    step = bar_len / sub
    def val(k, b, s):
        c = bar_times[b - 1] + s * step; m = (t >= c - 0.03) & (t < c + 0.045); return F[k][m].max()
    ref = {k: np.percentile([val(k, b, s) for b in ref_bars for s in ref_slots[k]], 60) for k in F}
    res = {'all': {'BD': [0, 0, 0], 'SD': [0, 0, 0]}, 'fills': {'BD': [0, 0, 0], 'SD': [0, 0, 0]}}
    for b, spec in enumerate(X, start=1):
        for s in range(sub):
            pred = {'BD': 'BD' in spec.f.get(s, []), 'SD': 'SD' in spec.h.get(s, [])}
            for k in F:
                m = val(k, b, s) / ref[k] > th
                p = pred[k]
                if s % 2 and not p and not (b in fill_bars): continue   # contratiempos: solo se evalúan en fills
                idx = 0 if (p and m) else (1 if m else (2 if p else None))
                if idx is None: continue
                res['all'][k][idx] += 1
                if b in fill_bars: res['fills'][k][idx] += 1
    out = {}
    for scope in res:
        for k, (tp, fp, fn) in res[scope].items():
            out[f'{scope}:{k}'] = dict(tp=tp, fp=fp, fn=fn, precision=round(tp / (tp + fp + 1e-9), 2), recall=round(tp / (tp + fn + 1e-9), 2))
    return out


def verify_fills(tx, fills, tol=0.35, strong_db=14):
    """para cada compás de fill: ¿cada golpe escrito tiene un ataque real cerca (rejilla local)?
    ¿hay ataques fuertes que no están escritos?  Devuelve {bar: (escritos_ok, escritos_total, fuertes_no_escritos)}"""
    """tol en fracción de semicorchea; el desplazamiento se ajusta al patrón ESCRITO (±0.5 semicorchea), así funciona
    también en paradas y sin click."""
    out = {}
    for b, d in fills.items():
        step = tx.bstep(b) if hasattr(tx, 'bstep') else tx.step
        slots_w = sorted(set(int(s) for s in d['hands']) | set(int(s) for s in d.get('feet', {})))
        base = tx.bar_times[b - 1]
        ons_all = tx.onsets(base - 0.1, base + (tx.blen(b) if hasattr(tx, 'blen') else tx.bar_len))
        best, c0 = -1, base
        for off in np.arange(-0.5 * step, 0.5 * step, 0.004):
            sc = sum(any(abs(x - (base + off + s * step)) < tol * step for x in ons_all) for s in slots_w)
            if sc > best: best, c0 = sc, base + off
        ons = [x for x in ons_all if c0 - 0.04 <= x < c0 + (tx.blen(b) if hasattr(tx, 'blen') else tx.bar_len) - 0.04]
        amps = [max(tx._lvl(k, x + 0.01) for k in ('SDb', 'WIRE', 'BD', 'TOM')) for x in ons]
        amax = max(amps) if amps else 0
        slots = slots_w
        ok = 0
        used = set()
        for s in slots:
            c = c0 + s * step
            near = [i for i, x in enumerate(ons) if abs(x - c) < tol * step]
            if near: ok += 1; used.update(near)
        extra = [round(float((ons[i] - c0) / step), 1) for i in range(len(ons)) if i not in used and amps[i] >= amax - strong_db]
        out[b] = (ok, len(slots), extra)
    return out


def verify_bars(tx, X, bars=None, insts=('BD', 'SD')):
    """compara cada compás escrito (BarSpec) con la detección del transcriptor (rejilla local, todas las semicorcheas).
    Devuelve totales por instrumento y la lista de compases con más desacuerdo."""
    bars = bars or range(1, len(X) + 1)
    tot = {i: [0, 0, 0] for i in insts}; worst = []
    for b in bars:
        spec = X[b - 1]
        det = tx.pattern(b)
        bad = 0
        for s in range(tx.sub):
            for i in insts:
                w = i in (spec.f.get(s, []) if i == 'BD' else spec.h.get(s, []))
                d = s in det and i in det[s]['inst'] and not det[s].get('ghost')
                if w and d: tot[i][0] += 1
                elif d: tot[i][1] += 1; bad += 1
                elif w: tot[i][2] += 1; bad += 1
        worst.append((bad, b))
    res = {i: dict(tp=v[0], extra=v[1], missing=v[2], precision=round(v[0] / (v[0] + v[1] + 1e-9), 2),
                   recall=round(v[0] / (v[0] + v[2] + 1e-9), 2)) for i, v in tot.items()}
    return res, sorted(worst, reverse=True)[:12]


def count_from_mei(mei_text):
    """recuenta los compases del MEI ya renderizado (expandiendo multiRpt/multiRest) por sección de ensayo.
    Es la verificación final obligatoria: el conteo impreso debe coincidir con el conteo de la rejilla y con el del músico."""
    import re
    out, tot = [], 0
    for x in re.findall(r'<measure[^>]*>(.*?)</measure>', mei_text, re.S):
        r = re.search(r'<reh[^>]*>(?:<rend[^>]*>)?([^<]+)', x)
        if r: out.append([r.group(1), 0])
        mr = re.search(r'multiRpt[^>]*num="(\d+)"', x); ms = re.search(r'multiRest[^>]*num="(\d+)"', x)
        n = int(mr.group(1)) if mr else int(ms.group(1)) if ms else 1
        if not out: out.append(['(antes de la 1ª sección)', 0])
        out[-1][1] += n; tot += n
    return tot, [tuple(o) for o in out]
