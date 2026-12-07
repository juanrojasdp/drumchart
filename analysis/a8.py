import numpy as np
o=np.load('/home/claude/work/onsets.npz'); sn=o['snare']
P=0.4765; t0=0.48
for it in range(3):
    n=np.round((sn-t0)/(2*P)); r=sn-(t0+n*2*P); m=np.abs(r)<0.06
    A=np.vstack([np.ones(m.sum()),n[m]]).T; c,_,_,_=np.linalg.lstsq(A,sn[m],rcond=None); t0,P2=c; P=P2/2
    print(it,"t0 %.4f period %.5f bpm %.3f inliers %d/%d resid ms %.1f"%(t0,P,60/P,m.sum(),len(sn),1000*np.std(sn[m]-(t0+n[m]*2*P))))
# backbeat (beat 2) times = t0 + n*2P; downbeat = beat before snare that is bar start; from phase analysis, bt[0]=1.95 is downbeat, bt[1] snare
# downbeat k: t0 + n*2P - P where (n) such that 1.95 aligned
n0=np.round((1.95+P-t0)/(2*P)); d0=t0+n0*2*P-P
print("bar1 downbeat ideal", d0)
bars=d0+np.arange(0,155)*4*P
np.save('/home/claude/work/bars_ideal.npy',bars); np.save('/home/claude/work/P.npy',np.array([P]))
old=np.load('/home/claude/work/bars.npy'); print("max diff vs tracker", np.abs(old[:150]-bars[:150]).max(), np.argmax(np.abs(old[:150]-bars[:150]))+1)
