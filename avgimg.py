"""avgimg.py — imagen del compás promedio de una sección, con rejilla variable (cada compás se estira al mismo largo)."""
import numpy as np, librosa, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

def bar_avg_images(drums_path, bar_starts, secs, out, sub=16, frames=400, sr=22050, nbars=1):
    y, _ = librosa.load(drums_path, sr=sr)
    hop = 64
    M = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=sr, n_fft=1024, hop_length=hop, n_mels=96, fmin=30, fmax=11000), ref=np.max)
    t = librosa.frames_to_time(np.arange(M.shape[1]), sr=sr, hop_length=hop)
    # onset (flux) para ver ataques
    O = np.maximum(0, np.diff(M, axis=1, prepend=M[:, :1]))
    mf = librosa.mel_frequencies(n_mels=96, fmin=30, fmax=11000)
    fig, axs = plt.subplots(len(secs), 2, figsize=(18, 2.9 * len(secs)), gridspec_kw={'width_ratios': [1, 1]})
    axs = np.atleast_2d(axs)
    for row, (name, bars) in enumerate(secs.items()):
        accL, accO = [], []
        for b in bars:
            a = bar_starts[b - 1] - 0.03 * (bar_starts[b] - bar_starts[b - 1]) / 1.8
            e = bar_starts[b - 1 + nbars]
            grid = np.linspace(a, e, frames)
            idx = np.clip(np.searchsorted(t, grid), 0, M.shape[1] - 1)
            accL.append(M[:, idx]); accO.append(O[:, idx])
        for col, A, vm in ((0, np.mean(accL, 0), (-70, -15)), (1, np.mean(accO, 0), (0, np.percentile(np.mean(accO, 0), 99.5)))):
            ax = axs[row, col]
            ax.imshow(A, origin='lower', aspect='auto', cmap='magma', vmin=vm[0], vmax=vm[1])
            yt = [0, 20, 40, 60, 80, 95]; ax.set_yticks(yt); ax.set_yticklabels([f"{int(mf[k])}" for k in yt])
            off = frames * 0.03 / (1.03 * nbars)
            for j in range(sub * nbars + 1):
                x = off + j * (frames - off) / (sub * nbars)
                ax.axvline(x, color='w', lw=2 if j % sub == 0 else (1 if j % 4 == 0 else 0.3))
                if j % 2 == 0 and j < sub * nbars:
                    k = j % sub; ax.text(x + 1, 90, str(k // 4 + 1) if k % 4 == 0 else '&', color='cyan', fontsize=9)
            ax.set_xticks([])
            ax.set_title(f"{name}  ({'nivel' if col == 0 else 'ATAQUES'}, n={len(bars)})", fontsize=10)
    plt.tight_layout(); plt.savefig(out, dpi=55); plt.close()
