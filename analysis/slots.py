import librosa, numpy as np, sys, json
D='/home/claude/work/sep/f7e0c4bc/afuera/'; sr=22050; hop=64; nfft=1024
bars=np.load('/home/claude/work/bars_ideal.npy'); P=float(np.load('/home/claude/work/P.npy')[0])
T0=bars[0]-0.02; BAR=2*P
yd,_=librosa.load(D+'drums.wav',sr=sr)
S=np.abs(librosa.stft(yd,n_fft=nfft,hop_length=hop)); f=librosa.fft_frequencies(sr=sr,n_fft=nfft)
L=np.log1p(1000*S)
bands={'BD':(30,90),'SDb':(150,280),'SDn':(1000,4000),'HH':(7000,11000),'mid':(400,900)}
FL={}
for k,(lo,hi) in bands.items():
    e=L[(f>=lo)&(f<hi)].mean(0); FL[k]=np.maximum(0,np.diff(e,prepend=e[0]))
t=librosa.frames_to_time(np.arange(S.shape[1]),sr=sr,hop_length=hop)
np.savez('/home/claude/work/flux.npz',t=t,**FL)
def slotvals(b0,nb=2,div=12):
    out={k:[] for k in FL}
    for j in range(nb*div):
        c=T0+(b0-1)*BAR+j*BAR/div; m=(t>=c-0.035)&(t<c+0.035)
        for k in FL: out[k].append(FL[k][m].max())
    return out
# global norm: 95th pct of slot maxima in chorus
secs=json.loads(sys.argv[1])
ref={k:np.percentile(np.concatenate([slotvals(b)[k] for b in range(59,88,2)]),97) for k in FL}
lab=['1','.','2','.','3','.','4','.','5','.','6','.']
for name,bl in secs.items():
    V={k:np.mean([slotvals(b)[k] for b in bl],0)/ref[k] for k in FL}
    print(f"\n== {name} (n={len(bl)})")
    print("     "+' '.join(f"{l:>3}" for l in lab*2))
    for k in ['HH','SDn','SDb','mid','BD']:
        print(f"{k:4s} "+' '.join(f"{int(round(v*100)):3d}" for v in V[k]))
