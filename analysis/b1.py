import librosa, numpy as np
D='/home/claude/work/sep/f7e0c4bc/afuera/'; sr=22050; hop=64
y,_=librosa.load(D+'drums.wav',sr=sr)
bars=np.load('/home/claude/work/bars_ideal.npy'); P=float(np.load('/home/claude/work/P.npy')[0]); t0=bars[0]
o=librosa.onset.onset_strength(y=y,sr=sr,hop_length=hop)
on=librosa.onset.onset_detect(onset_envelope=o,sr=sr,hop_length=hop,units='time',delta=0.15,wait=3)
on=on[(on>9.5)&(on<170)|(on>236)&(on<276)]
ph=((on-t0)/P)%1.0
h,_=np.histogram(ph,bins=24,range=(0,1))
for i,v in enumerate(h): print(f"{i/24:.3f} {'#'*(v//3)} {v}")
def err(div): g=np.round(ph*div)/div; return np.mean(np.abs(ph-g))*P*1000
print("mean dist ms to grid: binary(2)",err(2),"binary(4)",err(4),"ternary(3)",err(3),"ternary(6)",err(6))
