import sys, json, collections, itertools, numpy as np, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/drumchart')
from bench.full_eval import gts, evaluate_all
GT = gts(); keys = sorted(GT); dev = {k: GT[k] for k in keys[0::2]}; test = {k: GT[k] for k in keys[1::2]}
def sc(D, cue):
    R = evaluate_all(D, dur_w=16, cue=cue); c = collections.Counter(r['cause'] for r in R.values())
    return c['exacto'], c['exacto'] + c['bordes'], c['interior ±1-2'], c['interior grave']
grid = [None, (1, 0, 0), (2, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1), (2, 1, 1), (2, 0.5, 0.5), (3, 1, 1)]
for cue in grid:
    print(cue, 'dev', sc(dev, cue), flush=True)
