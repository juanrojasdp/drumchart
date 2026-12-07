"""mixview.py — compases con la batería separada y la mezcla (para ver hits de banda y paradas)."""
import numpy as np, librosa, librosa.display, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

def mix_view(drums, mix, bar_starts, bars, out, sub=16, sr=22050):
    yd, _ = librosa.load(drums, sr=sr); ym, _ = librosa.load(mix, sr=sr)
    fig, axs = plt.subplots(len(bars), 1, figsize=(16, 2.6 * len(bars)))
    for ax, (a, z) in zip(np.atleast_1d(axs), bars):
        t0, t1 = bar_starts[a - 1] - 0.05, bar_starts[z] + 0.02
        for y, col, off in ((yd, 'red', 1.0), (ym, 'black', 0.0)):
            s = y[int(t0 * sr):int(t1 * sr)]
            e = librosa.feature.rms(y=s, frame_length=512, hop_length=64)[0]
            tt = librosa.times_like(e, sr=sr, hop_length=64)
            e = 20 * np.log10(e + 1e-6); e = (e - e.max()) / 50 + 1
            ax.plot(tt, np.clip(e, 0, 1) + off, color=col, lw=0.8)
        for b in range(a - 1, z):
            L = bar_starts[b + 1] - bar_starts[b]
            for j in range(sub):
                x = bar_starts[b] + j * L / sub - t0
                ax.axvline(x, color='purple', lw=2 if j == 0 else (0.9 if j % 4 == 0 else (0.5 if j % 2 == 0 else 0.2)))
                if j % 4 == 0: ax.text(x + 0.01, 1.95, f"{b + 1}.{j // 4 + 1}" if j == 0 else str(j // 4 + 1), fontsize=9, color='purple')
        ax.set_ylim(0, 2.1); ax.set_yticks([0.5, 1.5]); ax.set_yticklabels(['mezcla', 'batería'])
        ax.set_title(f"compases {a}-{z}", fontsize=10)
    plt.tight_layout(); plt.savefig(out, dpi=60); plt.close()
