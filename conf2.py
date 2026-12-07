"""confianza v2 (motor ADTOF + Beat This): probabilidad de que un compás esté escrito sin errores, aprendida del banco
de pruebas (regresión logística sobre rasgos por compás). El % global = promedio de compases correctos esperados."""
import numpy as np
from adtof import THR, ORDER
FEATS = ['margin_min', 'margin_mean', 'n_ambig', 'n_hits', 'down_p', 'dur_dev', 'has_tt', 'has_cy', 'n_classes', 'dens16']


def bar_features(act, beats, pd, downs, thr=None):
    """rasgos por compás a partir de la caché: márgenes de las activaciones sobre el umbral, picos ambiguos (entre 0.5 y 1×
    el umbral), probabilidad de 'uno', desviación de la duración del compás, presencia de toms/platillos, densidad"""
    from adtof import peaks
    thr = thr or THR
    fps = 100; X = []
    L = float(np.median(np.diff(downs))) if len(downs) > 1 else 2.0
    pk = {}; amb = {}
    for k, c in enumerate(ORDER):
        a = act[:, k]
        full = peaks(a, thr[c] * 0.5)
        pk[c] = [(t, a[min(int(t * fps), len(a) - 1)]) for t in full]
    for i in range(len(downs) - 1):
        a0, a1 = downs[i], downs[i + 1]
        margins, nam, nh, cls, has_tt, has_cy = [], 0, 0, 0, 0, 0
        for c in ORDER:
            inb = [(t, v) for t, v in pk[c] if a0 - 0.03 <= t < a1 - 0.03]
            strong = [v for t, v in inb if v >= thr[c]]
            nam += sum(1 for t, v in inb if v < thr[c])
            nh += len(strong); cls += bool(strong)
            margins += [(v - thr[c]) / (1 - thr[c]) for v in strong]
            if c == 'TT' and strong: has_tt = 1
            if c == 'CY' and strong: has_cy = 1
        j = int(np.argmin(np.abs(beats - a0))) if len(beats) else 0
        X.append([min(margins) if margins else 1.0, float(np.mean(margins)) if margins else 1.0, nam, nh,
                  float(pd[j]) if len(pd) else 0.5, abs(np.log(max(a1 - a0, 1e-3) / L)), has_tt, has_cy, cls, nh / 16])
    return np.array(X, float)


def fit(X, y, l2=1.0, iters=300, lr=0.1):
    mu, sd = X.mean(0), X.std(0) + 1e-9; Z = (X - mu) / sd
    w = np.zeros(Z.shape[1]); b = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(Z @ w + b))); g = p - y
        w -= lr * (Z.T @ g / len(y) + l2 * w / len(y)); b -= lr * g.mean()
    return dict(mu=mu.tolist(), sd=sd.tolist(), w=w.tolist(), b=float(b))


def predict(model, X):
    Z = (X - np.array(model['mu'])) / np.array(model['sd'])
    return 1 / (1 + np.exp(-(Z @ np.array(model['w']) + model['b'])))
