import librosa, numpy as np
D='/home/claude/work/sep/f7e0c4bc/afuera/'; sr=22050; hop=128; nfft=1024
bars=np.load('/home/claude/work/bars_ideal.npy'); P=float(np.load('/home/claude/work/P.npy')[0])
T0=bars[0]-0.02; BAR=2*P; E8=BAR/6
yd,_=librosa.load(D+'drums.wav',sr=sr)
S=np.abs(librosa.stft(yd,n_fft=nfft,hop_length=hop)); f=librosa.fft_frequencies(sr=sr,n_fft=nfft); t=librosa.frames_to_time(np.arange(S.shape[1]),sr=sr,hop_length=hop)
H=10*np.log10((S[(f>5000)]**2).sum(0)+1e-9)
def lvl(a,b): m=(t>=a)&(t<b); return H[m].mean()
sec=[(1,8,'intro'),(9,24,'riff'),(25,56,'E1'),(57,88,'C1'),(89,92,'GA'),(93,100,'int'),(101,132,'E2'),(133,164,'C2'),(165,168,'GA'),(169,176,'cie'),(177,184,'hits'),(185,200,'gtr'),(201,232,'pue'),(233,248,'esp'),(249,280,'C3'),(281,284,'GA'),(285,289,'fin')]
out=[]
for b in range(1,290):
    c=T0+(b-1)*BAR
    # crash: sustained high level during 8ths 1-3 (avoid 4 snare) vs. typical
    sus=lvl(c+0.12,c+0.45); pre=lvl(c-0.2,c-0.02)
    out.append((b,sus,sus-pre))
arr=np.array([o[1] for o in out]); med=np.median(arr[(arr>-30)])
for s0,s1,n in sec:
    line=f"{n:5s} {s0:3d}-{s1:3d}: "
    for b in range(s0,s1+1):
        v=out[b-1][1]-med; d=out[b-1][2]
        mark='C' if (v>4 and d>3) else ('c' if v>2.5 else '.')
        line+=mark
    print(line)
