"""datos para calibrar la confianza: por cada compás predicho, rasgos (conf2.bar_features) y etiqueta = 1 si el compás
existe en la referencia (su 'uno' coincide ±70 ms) y todas las clases coinciden cuantizadas a semicorcheas."""
import sys, os, glob, pickle, numpy as np, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/claude/drumchart')
from bench import auto as A
from bench.full_eval import gts
from conf2 import bar_features
B = '/home/claude/bench/'


def q(times, a0, a1, sub=16):
    return {int(round((t - a0) / (a1 - a0) * sub)) % sub for t in times if a0 - 0.03 <= t < a1 - 0.03}


def build(GT, max_tracks=None):
    X, y, tid = [], [], []
    for n, (tr, g) in enumerate(GT.items()):
        if max_tracks and n >= max_tracks: break
        z = np.load(B + f'cache/{tr}.npz')
        p = A.run_v6(None, cache=B + f'cache/{tr}.npz', dur_w=16)
        d = p['downbeats']; F = bar_features(z['act'], p['beats'], p['pd'] if 'pd' in p else z['pd'], d)
        gd = np.asarray(g['downbeats'])
        for i in range(len(d) - 1):
            a0, a1 = d[i], d[i + 1]
            gt_has = any(len(q(g['events'][c], a0, a1)) for c in g['events'])
            pr_has = any(len(q(p['events'][c], a0, a1)) for c in p['events'])
            if not gt_has and not pr_has: continue          # compás sin batería en ambos: no cuenta
            ok = np.min(np.abs(gd - a0)) < 0.07 and all(q(g['events'][c], a0, a1) == q(p['events'][c], a0, a1) for c in g['events'])
            X.append(F[i]); y.append(int(ok)); tid.append(tr)
    return np.array(X), np.array(y), np.array(tid)


if __name__ == '__main__':
    GT = gts(); X, y, t = build(GT)
    pickle.dump((X, y, t), open(B + 'conf_data.pkl', 'wb'))
    print(len(y), 'compases de', len(set(t)), 'canciones; correctos', round(y.mean(), 3))
