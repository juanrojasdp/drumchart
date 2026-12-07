import librosa, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D='/home/claude/work/sep/f7e0c4bc/afuera/'; sr=22050; nfft=4096; hop=128
bars=np.load('/home/claude/work/bars_ideal.npy'); P=float(np.load('/home/claude/work/P.npy')[0])
T0=bars[0]-0.02; BAR=2*P; E8=BAR/6
yd,_=librosa.load(D+'drums.wav',sr=sr)
S=np.abs(librosa.stft(yd,n_fft=nfft,hop_length=hop)); f=librosa.fft_frequencies(sr=sr,n_fft=nfft); t=librosa.frames_to_time(np.arange(S.shape[1]),sr=sr,hop_length=hop)
def prof(bl,bb,s,d0=0.01,d1=0.07):
    acc=[]
    for b in bl:
        c=T0+(b-1+bb)*BAR+(s-1)*E8; m=(t>=c+d0)&(t<c+d1); acc.append(S[:,m].mean(1))
    return 20*np.log10(np.mean(acc,0)+1e-6)
VB=[27,29,31,43,45,47,103,105,107,119,121,123]
CO=[59,61,63,65,67,69,73,75,77,79,81,83,85,87,135,137,139,141,143,145]
cur={'Estrofa B: 8va 2 (cimbal?)':prof(VB,0,2),'Estrofa B: 8va 6 c1':prof(VB,0,6),'Estrofa B: 8va 4 (SD)':prof(VB,0,4),
     'Coro: 8va 2 (vacia=wash)':prof(CO,0,2),'Coro: 8va 1':prof(CO,0,1),'Coro: 8va 6':prof(CO,0,6),'Coro: 8va 4':prof(CO,0,4)}
fig,ax=plt.subplots(2,1,figsize=(15,9))
for k,v in cur.items():
    a=ax[0] if 'Estrofa' in k else ax[1]; a.plot(f,v,label=k,lw=1)
for a in ax: a.set_xscale('log'); a.set_xlim(60,11000); a.legend(); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig('/home/claude/work/spec.png',dpi=60)
