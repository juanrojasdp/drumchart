"""tabla por compás para decidir la estructura y CONTAR compases con evidencia:
acorde por medio compás (croma de bajo+otros contra plantillas mayor/menor), niveles de batería, voz, bajo, otros,
presencia de hi-hat y una firma de textura de la batería. Lección Prófugos: cada límite de sección debe apoyarse en
dos evidencias independientes (armonía + textura/voz), sin asumir múltiplos de 4 ni copiar longitudes."""
import numpy as np, librosa

NOTES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']


def _templates():
    T, names = [], []
    for r in range(12):
        for q, iv in (('', (0, 4, 7)), ('m', (0, 3, 7))):
            v = np.zeros(12); v[[(r + i) % 12 for i in iv]] = 1; v[r] += 0.5
            T.append(v / np.linalg.norm(v)); names.append(NOTES[r] + q)
    return np.array(T), names


def bar_table(stem_dir, down, allbeats=None, sr=22050):
    T, names = _templates()
    L = {k: librosa.load(f'{stem_dir}/{k}.wav', sr=sr)[0] for k in ('drums', 'bass', 'other', 'vocals')}
    C = librosa.feature.chroma_cqt(y=L['bass'] * 1.5 + L['other'], sr=sr, hop_length=512)
    ct = librosa.times_like(C, sr=sr, hop_length=512)
    R = {k: librosa.feature.rms(y=v, hop_length=512)[0] for k, v in L.items()}
    rows = []
    for b in range(1, len(down)):
        a, c = down[b - 1], down[b]; m = (a + c) / 2
        ch = []
        for x, z in ((a, m), (m, c)):
            v = C[:, (ct >= x) & (ct < z)].mean(1); v = v / (np.linalg.norm(v) + 1e-9)
            ch.append(names[int(np.argmax(T @ v))])
        sel = (ct >= a) & (ct < c)
        lv = {k: round(float(20 * np.log10(np.percentile(R[k][sel], 90) + 1e-9))) for k in R}
        rows.append(dict(bar=b, t=round(float(a), 1), chords=ch, **lv))
    return rows


def print_table(rows, hh=None, extra=None):
    for r in rows:
        b = r['bar']
        s = f"{b:4d} {r['t']:6.1f}s dr{r['drums']:4d} vo{r['vocals']:4d} ba{r['bass']:4d} ot{r['other']:4d}  {r['chords'][0]:>3s} {r['chords'][1]:>3s}"
        if hh: s += f"  hh{hh.get(b, 0):5.1f}"
        if extra: s += '  ' + extra.get(b, '')
        print(s)


def texture_signature(events_by_bar):
    """firma corta de la batería por compás (qué instrumentos suenan) para detectar cambios de sección"""
    out = {}
    for b, ev in events_by_bar.items():
        inst = sorted({i for v in ev.values() for i in v})
        out[b] = ''.join(x[0] for x in inst)
    return out
