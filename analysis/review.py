import sys, numpy as np
sys.path.insert(0,'/home/claude/drumchart')
from drumtx import DrumTx, plot_bars
bars=np.load('/home/claude/work/bars_ideal.npy'); P=float(np.load('/home/claude/work/P.npy')[0])
T0=bars[0]-0.02; BAR=2*P
tx=DrumTx('/home/claude/work/sep/f7e0c4bc/afuera/drums.wav',[T0+i*BAR for i in range(300)],BAR)
tx.calibrate_snare(list(range(59,88,2)),6)
out=sys.argv[1]; bl=list(map(int,sys.argv[2:]))
plot_bars(tx,bl,out)
