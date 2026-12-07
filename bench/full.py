"""procesa Slakh completo: descarga → caché (activaciones ADTOF, pulsos y 'unos' de Beat This, inicio/fin) → borra el audio.
Reanudable: salta lo que ya tiene caché. Descarga la siguiente canción mientras procesa la actual."""
import sys, os, json, subprocess, time, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/claude/drumchart')
B = '/home/claude/bench/'
HF = 'https://huggingface.co/datasets/DreamyWanderer/Slakh2100-FLAC-Redux-Reduced/resolve/main/data/'
from bench.auto import cached


def fetch(k):
    tr = k.split('/')[1]; d = B + f'slakh/{tr}/'; os.makedirs(d, exist_ok=True)
    cmds = []
    if not os.path.exists(d + 'all_src.mid'): cmds.append(f"curl -sL -m 60 -o {d}all_src.mid {HF}{k}/all_src.mid")
    if not os.path.exists(B + f'cache/{tr}.npz') and not (os.path.exists(d + 'mix.flac') and os.path.getsize(d + 'mix.flac') > 1e5):
        cmds.append(f"curl -sL -m 300 -o {d}mix.flac {HF}{k}/mix.flac")
    return subprocess.Popen(' && '.join(cmds) or 'true', shell=True)


def main(limit):
    scan = json.load(open(B + 'scan.json'))
    keys = [k for k in sorted(scan) if not os.path.exists(B + f"cache/{k.split('/')[1]}.npz")]
    keep = set(k.split('/')[1] for k in json.load(open(B + 'subset.json')))
    print('pendientes', len(keys), flush=True)
    nxt = fetch(keys[0]) if keys else None
    for i, k in enumerate(keys[:limit]):
        tr = k.split('/')[1]; d = B + f'slakh/{tr}/'
        nxt.wait()
        nxt = fetch(keys[i + 1]) if i + 1 < len(keys) else None
        t0 = time.time()
        try:
            cached(d + 'mix.flac', B + f'cache/{tr}.npz')
            st = 'ok'
        except Exception as e:
            st = 'error ' + str(e)[:80]
        if tr not in keep and os.path.exists(d + 'mix.flac'): os.remove(d + 'mix.flac')
        with open(B + 'full.log', 'a') as f: f.write(f"{time.strftime('%H:%M')} {tr} {st} {time.time() - t0:.0f}s\n")


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10 ** 6)
