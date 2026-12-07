"""clasificación por PLANTILLAS de la propia canción (lección crushcrushcrush): en grabaciones de estudio limpias,
el bombo y el redoblante del groove principal se aprenden de sus posiciones seguras (1 y 3 / 2 y 4 de la estrofa).
Cada golpe se explica como mezcla no negativa (NNLS) de bombo + redoblante + platillo; lo que sobra en 70-500 Hz
con resonancia es un tom, y su tono decide tom de piso / tom agudo."""
import numpy as np, librosa
from scipy.optimize import nnls

def mel_frames(y, sr, n_mels=64):
    M = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=2048, hop_length=128, n_mels=n_mels, fmin=30, fmax=11000)
    t = librosa.frames_to_time(np.arange(M.shape[1]), sr=sr, hop_length=128)
    return M ** 0.33, t, librosa.mel_frequencies(n_mels=n_mels, fmin=30, fmax=11000)   # compresión: que agudos y medios pesen


def attack_vec(M, t, x, a=0.008, b=0.07, pre=0.03):
    i0, i1, ip = np.searchsorted(t, x + a), np.searchsorted(t, x + b), np.searchsorted(t, x - pre)
    v = M[:, i0:i1].mean(1) - M[:, max(ip - 1, 0):ip + 1].mean(1)
    return np.maximum(v, 0)


def learn(M, t, times):
    V = np.array([attack_vec(M, t, x) for x in times])
    v = np.median(V / (V.sum(1, keepdims=True) + 1e-12), 0)
    return v / (v.sum() + 1e-12)


def decompose(v, T):
    """T: dict nombre -> plantilla normalizada. Devuelve pesos y la fracción de energía residual por banda"""
    names = list(T); A = np.array([T[k] for k in names]).T
    w, _ = nnls(A, v)
    res = np.maximum(v - A @ w, 0)
    return dict(zip(names, w)), res


def tone(y, sr, x, fmin=70, fmax=400):
    s0, s1 = int((x + 0.03) * sr), int((x + 0.16) * sr)
    seg = y[s0:s1] * np.hanning(max(s1 - s0, 2))
    S = np.abs(np.fft.rfft(seg, 16384)); f = np.fft.rfftfreq(16384, 1 / sr); m = (f >= fmin) & (f < fmax)
    return float(f[m][np.argmax(S[m])])


def label(r, tom_res=0.4, min_tot=2.5):
    """etiqueta de un golpe a partir de la descomposición (pesos BD/SD, residuo grave y tono)"""
    B, S = r['w']['BD'], r['w']['SD']; out = []
    if r['tot'] < min_tot: return out
    if S >= 4: out.append('SD')
    if B >= 3 and B >= 0.6 * S: out.append('BD')
    if r['res_low'] >= tom_res and S < 6:
        f = r['tone']
        if 85 <= f < 140: out.append('FT')
        elif 140 <= f < 230: out.append('HT')
    return out
