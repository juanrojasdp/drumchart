import librosa, numpy as np, sys, json
D='/home/claude/work/sep/f7e0c4bc/afuera/'; sr=22050; hop=64; nfft=2048
bars=np.load('/home/claude/work/bars_ideal.npy'); P=float(np.load('/home/claude/work/P.npy')[0])
T0=bars[0]-0.02; BAR=2*P; E8=BAR/6
yd,_=librosa.load(D+'drums.wav',sr=sr)
S=np.abs(librosa.stft(yd,n_fft=nfft,hop_length=hop)); f=librosa.fft_frequencies(sr=sr,n_fft=nfft)
t=librosa.frames_to_time(np.arange(S.shape[1]),sr=sr,hop_length=hop)
P2=S**2
def env(lo,hi): return 10*np.log10(P2[(f>=lo)&(f<hi)].sum(0)+1e-9)
EH=env(6000,11000); EL=env(30,90); EM=env(150,300); ER=env(3000,6000)
def at(e,c,d): i=np.searchsorted(t,c+d); return e[i]
secs=json.loads(sys.argv[1])
for name,(bl,slots) in secs.items():
    print("==",name)
    for (bb,s) in slots:   # bb: 0/1 bar within pair, s: 8th 1..6
        rows=[]
        for b in bl:
            c=T0+(b-1+bb)*BAR+(s-1)*E8
            pre=at(EH,c,-0.03); rows.append([at(EH,c,0.015)-pre, at(EH,c,0.015)-at(EH,c,0.09), at(EH,c,0.015)-at(EH,c,0.15), at(EL,c,0.02)-at(EL,c,-0.03), at(EM,c,0.02)-at(EM,c,-0.03)])
        r=np.median(rows,0)
        print(f"  bar{bb+1} 8th{s}: HHrise {r[0]:5.1f}dB  decay@90ms {r[1]:5.1f}  decay@150ms {r[2]:5.1f}  | BDrise {r[3]:5.1f}  SDbody rise {r[4]:5.1f}")
# spectrum of high cymbal hit: mean spectrum 20-60ms after slot, 2-11k peaks
