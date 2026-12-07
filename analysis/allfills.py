import sys, numpy as np, json
sys.path.insert(0,'/home/claude/drumchart')
from drumtx import DrumTx
bars=np.load('/home/claude/work/bars_ideal.npy'); P=float(np.load('/home/claude/work/P.npy')[0])
T0=bars[0]-0.02; BAR=2*P
tx=DrumTx('/home/claude/work/sep/f7e0c4bc/afuera/drums.wav',[T0+i*BAR for i in range(300)],BAR)
tx.calibrate_snare(list(range(59,88,2)),6)
FB=[8,39,40,54,55,56,63,64,71,72,79,80,87,88,91,92,115,116,130,131,132,139,140,147,148,155,156,163,164,167,168,175,176,246,247,248,255,256,263,264,271,272,279,280,283,284]
res={}
for b in FB:
    p=tx.pattern(b); res[b]={str(k):{'inst':v['inst'],'ghost':bool(v['ghost']),'grace':int(v['grace'])} for k,v in p.items()}
    print(f"{b:3d}: {DrumTx.pattern_str(p)}")
json.dump(res,open('/home/claude/work/fills_auto.json','w'),indent=0)
