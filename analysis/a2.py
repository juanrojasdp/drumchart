import librosa, numpy as np, sys
y, sr = librosa.load(sys.argv[1], sr=22050, mono=True)
hop=256
oenv = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
tempo, beats = librosa.beat.beat_track(onset_envelope=oenv, sr=sr, hop_length=hop, units='time', start_bpm=125)
bt=beats; print("tempo",tempo, "n",len(bt), bt[0], bt[-1])
i=np.arange(len(bt)); p=np.polyfit(i,bt,1); print("fit period",p[0],"bpm",60/p[0])
res=bt-np.polyval(p,i); print("resid ms max",np.abs(res).max()*1000, "std",res.std()*1000)
# windowed bpm by regression, 16-beat windows
for k in range(0,len(bt)-16,16):
    q=np.polyfit(np.arange(16),bt[k:k+16],1); print(f"{bt[k]:6.1f}s {60/q[0]:6.2f}", end="  ")
    if (k//16)%6==5: print()
np.save('/home/claude/work/beats.npy',bt)
