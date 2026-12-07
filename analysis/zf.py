import librosa, librosa.display, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, sys
D='/home/claude/work/sep/f7e0c4bc/afuera/'; sr=22050; hop=32
bars=np.load('/home/claude/work/bars_ideal.npy'); P=float(np.load('/home/claude/work/P.npy')[0])
T0=bars[0]-0.02; BAR=2*P; E8=BAR/6
yd,_=librosa.load(D+'drums.wav',sr=sr)
ref=np.max(np.abs(librosa.stft(yd[int(30*sr):int(60*sr)],n_fft=512,hop_length=hop)))
specs=sys.argv[2:]
fig,axs=plt.subplots(len(specs),1,figsize=(17,3.4*len(specs)))
for ax,spec in zip(np.atleast_1d(axs),specs):
    a,b=map(int,spec.split('-')); t0=T0+(a-1)*BAR-0.03; t1=T0+b*BAR+0.03
    seg=yd[int(t0*sr):int(t1*sr)]
    Sd=librosa.amplitude_to_db(np.abs(librosa.stft(seg,n_fft=512,hop_length=hop)),ref=ref)
    librosa.display.specshow(Sd,sr=sr,hop_length=hop,x_axis='time',y_axis='log',ax=ax,vmin=-50,vmax=0,cmap='gray_r')
    o=librosa.onset.onset_strength(y=seg,sr=sr,hop_length=hop); tt=librosa.times_like(o,sr=sr,hop_length=hop)
    ax.plot(tt,60+o/o.max()*3000,color='red',lw=1)
    n16=(b-a+1)*12
    for j in range(n16+1):
        x=0.03+j*E8/2; ax.axvline(x,color='blue',lw=2.2 if j%12==0 else (1.2 if j%6==0 else (0.7 if j%2==0 else 0.25)),alpha=0.8)
        if j%2==0 and j<n16: ax.text(x+0.004,8500,str((j%12)//2+1) if j%12 else str(a+j//12),color='blue' if j%12 else 'red',fontsize=11 if j%12==0 else 9,weight='bold')
    ax.set_title(f"compases 6/8 {spec}"); ax.set_xlabel('')
plt.tight_layout(); plt.savefig(sys.argv[1],dpi=60)
