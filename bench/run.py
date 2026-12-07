"""uso: python -m bench.run slakh|mdb [max]   → results_<set>.json"""
import sys, json, glob, os, time, traceback, numpy as np
sys.path.insert(0, '/home/claude/drumchart')
from bench import gt as G, auto as A, evaluate as E
B = '/home/claude/bench/'


def conv(o):
    if isinstance(o, (np.floating, np.integer)): return o.item()
    if isinstance(o, np.bool_): return bool(o)
    if isinstance(o, np.ndarray): return o.tolist()
    return str(o)


def run_slakh(limit):
    RF = B + f'results_slakh_{MODE}{TAG}.json'
    out = json.load(open(RF)) if os.path.exists(RF) else {}
    sub = json.load(open(B + 'subset.json'))
    n = 0
    for k, tag in sub.items():
        tr = k.split('/')[1]; s = B + f'sep/f7e0c4bc/mix_{tr}/'
        if tr in out: continue
        if MODE not in ('adtof', 'v3', 'v4', 'v5', 'v6') and not os.path.exists(s + 'drums.wav'): continue
        t0 = time.time()
        try:
            g = G.load(B + f'slakh/{tr}/all_src.mid')
            p = A.run_v6(B + f'slakh/{tr}/mix.flac', cache=B + f'cache/{tr}.npz', **PARAMS) if MODE == 'v6' else A.run_v4(B + f'slakh/{tr}/mix.flac') if MODE in ('v4', 'v5') else A.run_v3(B + f'slakh/{tr}/mix.flac') if MODE == 'v3' else A.run_adtof(B + f'slakh/{tr}/mix.flac') if MODE == 'adtof' else A.run(s + 'drums.wav', B + f'slakh/{tr}/mix.flac', s + 'other.wav', s + 'bass.wav')
            p.pop('act', None)
            r = E.compare(g, p); r['tag'] = tag; r['secs'] = round(time.time() - t0)
        except Exception as e:
            r = {'error': traceback.format_exc()[-400:], 'tag': tag}
        out[tr] = r; n += 1
        json.dump(out, open(RF, 'w'), default=conv, indent=0)
        print(tr, tag, {k: r.get(k) for k in ('bars_gt', 'bars_pr', 'meter_gt', 'meter_pr', 'beat_f', 'down_f')}, flush=True)
        if n >= limit: break


def run_mdb(limit):
    out = {}
    for line in open(B + 'mdb/list.txt'):
        a, m, style, dur = line.split()
        try:
            g = G.load(B + 'mdb/' + m, drums_only_file=True)
            if MODE == 'adtof':
                from adtof import transcribe
                ev, _ = transcribe(B + 'mdb/' + a)
            else:
                ev, ons = A.events(B + 'mdb/' + a)
            r = E.compare(g, {'events': ev}, has_grid=False); r['style'] = style
        except Exception:
            r = {'error': traceback.format_exc()[-400:], 'style': style}
        out[style] = r
        print(style, {c: (round(v[0], 2) if v else None) for c, v in r.get('onsets', {}).items()}, flush=True)
    json.dump(out, open(B + f'results_mdb_{MODE}.json', 'w'), default=conv, indent=0)


MODE = os.environ.get('DETECTOR', 'base')
PARAMS = json.loads(os.environ.get('PARAMS', '{}'))
TAG = os.environ.get('TAG', '')
if __name__ == '__main__':
    lim = int(sys.argv[2]) if len(sys.argv) > 2 else 10 ** 6
    run_slakh(lim) if sys.argv[1] == 'slakh' else run_mdb(lim)
