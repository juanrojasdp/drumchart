"""detector de golpes ADTOF (Zehren, Alunno, Bientinesi; Frame_RNN entrenado con 359 h de música real), versión ONNX.
Licencia CC BY-NC-SA 4.0 (uso no comercial). Clases: BD, SD, TT, HH, CY (platillos + ride)."""
import numpy as np, librosa, onnxruntime as ort
MODEL = '/home/claude/models/adtof/adtof_frame_rnn.onnx'
ORDER = ['BD', 'SD', 'TT', 'HH', 'CY']
THR = {'BD': 0.22, 'SD': 0.24, 'TT': 0.32, 'HH': 0.16, 'CY': 0.30}   # HH 0.22→0.16: mejora en canciones reales (R U Mine, Prófugos) y en Slakh
_S = None


def activations(path, chunk_s=None):
    global _S
    if _S is None:
        o = ort.SessionOptions(); o.intra_op_num_threads = 2; _S = ort.InferenceSession(MODEL, o)
    y, _ = librosa.load(path, sr=44100, mono=True)
    y = (y / max(1e-9, np.abs(y).max()) * 0.99).astype(np.float32) if np.abs(y).max() > 1 else y.astype(np.float32)
    # por trozos de 60 s con 3 s de solape (memoria acotada: la red completa sobre 5 min se comía la RAM)
    seg, ov, sr = 60 * 44100, 3 * 44100, 44100
    nfr = int(np.ceil(len(y) / 441)); out = np.zeros((nfr, 5), np.float32)
    st = 0
    while True:
        a0 = max(0, st - ov); a1 = min(len(y), st + seg + ov)
        act = _S.run(None, {'waveform': y[a0:a1][None, :]})[0][0]
        f0 = a0 // 441; keep0 = (st - a0) // 441; keep1 = min(len(act), (min(st + seg, len(y)) - a0) // 441 + 1)
        out[f0 + keep0: f0 + keep1] = act[keep0:keep1][: nfr - (f0 + keep0)]
        st += seg
        if st >= len(y): break
    return out  # [frames, 5] a 100 fps


def peaks(act, thr, fps=100, pre_avg=0.1, post_avg=0.01, pre_max=0.02, post_max=0.01, combine=0.02):
    """equivalente simple del NotePeakPickingProcessor de madmom"""
    n = len(act); out = []; last = -1e9
    pa, po, pm, pM = int(round(pre_avg * fps)), int(round(post_avg * fps)), int(round(pre_max * fps)), int(round(post_max * fps))
    for i in range(n):
        v = act[i]
        if v < thr: continue
        lo, hi = max(0, i - pm), min(n, i + pM + 1)
        if v < act[lo:hi].max(): continue
        alo, ahi = max(0, i - pa), min(n, i + po + 1)
        if v < act[alo:ahi].mean(): continue
        t = i / fps
        if t - last < combine: continue
        out.append(t); last = t
    return np.array(out)


def transcribe(path, thr=None):
    thr = thr or THR
    a = activations(path)
    return {c: peaks(a[:, k], thr[c]) for k, c in enumerate(ORDER)}, a
