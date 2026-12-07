import sys, json
sys.path.insert(0, '/home/claude/drumchart')
from profugos_score import S, BLD, TX, EV, P
from confidence import score
W = {b: 2.0 for b in BLD.fills}
g, det = score(TX, S.X, BLD.source, W, EV, 207.0, mix_factor=1.0)
json.dump({'global': g, 'bars': {str(k): v for k, v in det.items()}}, open(P + 'confidence.json', 'w'), indent=0, default=float)
print('global', round(g, 1))
low = sorted((v['conf'], b) for b, v in det.items() if v['src'] != 'user')[:14]
print('bajos', [(b, round(c, 2), det[b]['src']) for c, b in low])
print('completados', BLD.completed)
