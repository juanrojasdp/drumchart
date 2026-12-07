"""pulsos y "unos" (downbeats) con Beat This! (Foscarin, Schlüter, Widmer, ISMIR 2024), ONNX, licencia MIT.
Sin tempo ni compás fijo: maneja cambios de compás (2/4 intercalados, 3/4, 6/8)."""
import numpy as np, librosa, onnxruntime as ort
MODEL = '/home/claude/models/beatthis/beat_this.onnx'
_S = None
HOP, WIN, CH, BORDER = 441, 1024, 1500, 6


def logits(path):
    global _S
    if _S is None:
        o = ort.SessionOptions(); o.intra_op_num_threads = 2; _S = ort.InferenceSession(MODEL, o)
    y, _ = librosa.load(path, sr=22050, mono=True); y = y.astype(np.float32)
    nfr = len(y) // HOP + 1
    yp = np.pad(y, (WIN // 2, WIN // 2 + HOP), mode='reflect')       # audio centrado, frame i en muestra i*HOP
    beat = np.full(nfr, -np.inf, np.float32); down = np.full(nfr, -np.inf, np.float32)
    starts = list(range(0, max(nfr - CH, 0) + 1, CH - 2 * BORDER))
    if starts[-1] + CH < nfr: starts.append(max(nfr - CH, 0))
    for st in starts:
        a, b = st, min(st + CH, nfr)
        seg = yp[a * HOP: (b - 1) * HOP + WIN]
        pad = np.array([BORDER if a == 0 else 0, BORDER if b == nfr else 0], np.int64)
        ob, od = _S.run(None, {'waveform': seg[None, :], 'pad_frames': pad})
        ob, od = ob[0][pad[0]: len(ob[0]) - pad[1]], od[0][pad[0]: len(od[0]) - pad[1]]
        lo = 0 if a == 0 else BORDER; hi = (b - a) if b == nfr else (b - a) - BORDER
        for k in range(lo, hi):
            if beat[a + k] == -np.inf: beat[a + k] = ob[k]; down[a + k] = od[k]
    return beat, down


def pick(lg, fps=50):
    pk = [i for i in range(len(lg)) if lg[i] > 0 and lg[i] == lg[max(0, i - 3): i + 4].max()]
    out = []
    for i in pk:
        if out and i - out[-1] <= 1: continue
        out.append(i)
    return np.array(out) / fps


def track(path):
    b, d = logits(path)
    beats = pick(b); downs = pick(d)
    downs = np.unique(np.array([beats[np.argmin(np.abs(beats - x))] for x in downs])) if len(beats) and len(downs) else downs
    return beats, downs


def beat_down_probs(path):
    b, d = logits(path)
    beats = pick(b)
    fr = np.round(beats * 50).astype(int)
    pd = np.array([1 / (1 + np.exp(-d[max(0, f - 2): f + 3].max())) for f in fr])
    return beats, pd


def bar_viterbi(pd, m, P=6.0, allow=(2, 3, 4, 5, 6, 7)):
    """'unos' sobre los pulsos con una cadena de compases: la longitud normal es m pulsos; un compás de otra longitud
    (2/4 intercalado, compás de 5) cuesta P. Emisión: probabilidad de 'uno' del modelo en cada pulso."""
    n = len(pd); M = max(allow)
    eps = 1e-4; L1 = -np.log(np.clip(pd, eps, 1)); L0 = -np.log(np.clip(1 - pd, eps, 1))
    INF = 1e18
    C = np.full((n, M), INF); bp = np.zeros((n, M), int)
    C[0, 0] = L1[0]
    for k in range(1, M): C[0, k] = L0[0] + 2.0   # empezar a mitad de compás (anacrusa) cuesta un poco
    for i in range(1, n):
        for k in range(1, M):
            C[i, k] = C[i - 1, k - 1] + L0[i]; bp[i, k] = k - 1
        best, arg = INF, 0
        for k in range(M):
            L = k + 1
            if L not in allow: continue
            c = C[i - 1, k] + (0 if L == m else P)
            if c < best: best, arg = c, k
        C[i, 0] = best + L1[i]; bp[i, 0] = arg
    k = int(np.argmin(C[-1])); path = [k]
    for i in range(n - 1, 0, -1):
        k = bp[i, k]; path.append(k)
    path = path[::-1]
    return np.array([i for i, k in enumerate(path) if k == 0]), float(C[-1].min())


def downbeats(path, P=6.0):
    beats, pd = beat_down_probs(path)
    best = None
    for m in (2, 3, 4, 5, 6, 7):
        idx, cost = bar_viterbi(pd, m, P)
        nb = np.diff(idx); share = np.mean(nb == m) if len(nb) else 0
        score = cost + 0.0
        if best is None or score < best[0]: best = (score, m, idx)
    return beats, beats[best[2]], best[1]


def bar_dp_duration(beats, pd, L, w=8.0, P=6.0, m=4, K=16, alt=None):
    """'unos' por programación dinámica sobre los pulsos con costo por DURACIÓN del compás (no por número de pulsos).
    Lección del banco: el rastreador mete pulsos de más (secciones a doble tempo) o de menos; contar pulsos rompe el conteo.
    Costo de un compás de i a j: w·|log((t_j − t_i)/L)| (+P si su número de pulsos no es m, más suave que antes)."""
    n = len(beats); eps = 1e-4
    L1 = -np.log(np.clip(pd, eps, 1)); L0 = -np.log(np.clip(1 - pd, eps, 1)); cs = np.r_[0, np.cumsum(L0)]
    D = np.full(n, np.inf); bp = -np.ones(n, int)
    for j in range(n):
        # empezar aquí (primer compás) cuesta lo que no fue 'uno' antes
        D[j] = cs[j] + L1[j] + 2.0
        for i in range(max(0, j - K), j):
            if not np.isfinite(D[i]): continue
            dur = beats[j] - beats[i]
            dc = w * abs(np.log(dur / L))
            # compases cortos legítimos (2/4, 3/4 intercalados): duración r·L con un costo fijo (lección Slakh: los
            # 2/4 se fundían con el compás vecino y salían "compases" de 6 pulsos)
            if alt:
                for r, pen in alt: dc = min(dc, w * abs(np.log(dur / (r * L))) + pen)
            c = D[i] + (cs[j] - cs[i + 1]) + L1[j] + dc + (0 if j - i == m else 0.3 * P)
            if c < D[j]: D[j] = c; bp[j] = i
    # terminar: lo que queda después del último 'uno' no es 'uno'
    tot = D + (cs[n] - cs[np.arange(n) + 1])
    j = int(np.argmin(tot)); out = [j]
    while bp[j] >= 0: j = bp[j]; out.append(j)
    return np.array(out[::-1])
