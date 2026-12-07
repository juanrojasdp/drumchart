import librosa, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, sys, json
D='/home/claude/work/sep/f7e0c4bc/afuera/'; sr=22050; hop=32; nfft=1024
bars=np.load('/home/claude/work/bars_ideal.npy'); P=float(np.load('/home/claude/work/P.npy')[0])
T0=bars[0]-0.02; BAR=2*P
yd,_=librosa.load(D+'drums.wav',sr=sr)
S=np.abs(librosa.stft(yd,n_fft=nfft,hop_length=hop)); fr=librosa.fft_frequencies(sr=sr,n_fft=nfft)
mel=librosa.feature.melspectrogram(S=S**2,sr=sr,n_mels=96,fmin=30,fmax=11000); M=librosa.power_to_db(mel,ref=np.max)
np.save('/home/claude/work/melT.npy',M)
def bt(b): return T0+(b-1)*BAR
L=int(round(2*BAR*sr/hop))  # 2-bar window
secs=json.loads(sys.argv[1])
fig,axs=plt.subplots(len(secs),1,figsize=(16,3.3*len(secs)))
mf=librosa.mel_frequencies(n_mels=96,fmin=30,fmax=11000)
for ax,(name,blist) in zip(np.atleast_1d(axs),secs.items()):
    acc=[]
    for b in blist:
        i=int(round((bt(b)-0.03)*sr/hop)); acc.append(M[:,i:i+L])
    A=np.mean(acc,0)
    ax.imshow(A,origin='lower',aspect='auto',cmap='magma',vmin=-70,vmax=-15,extent=[-0.03,2*BAR-0.03,0,96])
    yt=[0,20,40,60,80,95]; ax.set_yticks(yt); ax.set_yticklabels([f"{int(mf[k])}" for k in yt])
    lab=['1','e','&','a']; 
    for j in range(25):
        x=j*P/6; ax.axvline(x,color='w',lw=2 if j%12==0 else (1 if j%6==0 else (0.6 if j%2==0 else 0.2)))
        if j%2==0 and j<24: ax.text(x+0.005,90,str((j%12)//2+1),color='cyan',fontsize=10)
    ax.set_title(f"{name}  (n={len(blist)} pares de compases, empezando en {blist[:3]}...)")
plt.tight_layout(); plt.savefig(sys.argv[2],dpi=62)
