"""crushcrushcrush (Paramore, 2007) — batería. 4/4, ♩ ≈ 137 (con click). Estudio, golpes muy presentes."""
import sys, pickle, json, os, numpy as np
sys.path.insert(0, '/home/claude/drumchart')
from notation import BarSpec
from builder import Builder
from drumtx import DrumTx
from clusters import events_to_barspec
from templates import label

P = '/home/claude/cc/'
AB = np.load(P + 'allbeats.npy'); DOWN = np.load(P + 'down.npy')
TX = DrumTx(P + 'sep/f7e0c4bc/cc/drums.wav', DOWN, None, sub=16); TX.snare_pitch = 183.0
T = pickle.load(open(P + 'tmpl.pkl', 'rb'))


def lab2(r):
    out = label(r, tom_res=0.5)
    if 'SD' in out and 'BD' in out and r['w']['BD'] < r['w']['SD']: out.remove('BD')   # el cuerpo del redoblante no es bombo
    return out


EV = [dict(t=r['t'], inst=lab2(r), amp=r['tot'], pitch=r['tone']) for r in T['rows'] if lab2(r)]
NB = len(DOWN) - 1
specs = {b: events_to_barspec(EV, DOWN, b) for b in range(1, NB + 1)}
OVR = {}
if os.path.exists('/home/claude/drumchart/fills_crush.json'):
    OVR = {int(k): v for k, v in json.load(open('/home/claude/drumchart/fills_crush.json')).items() if not k.startswith('_')}


def B(h, f): return BarSpec(h, f, sub=16, group=4)
ROCK = B({4: ['SD'], 12: ['SD']}, {0: ['BD'], 8: ['BD']})
CORO = B({4: ['SD'], 12: ['SD']}, {0: ['BD'], 3: ['BD'], 8: ['BD']})
FOUR = B({}, {0: ['BD'], 4: ['BD'], 8: ['BD'], 12: ['BD']})
FOURSD = B({0: ['SD'], 4: ['SD'], 8: ['SD'], 12: ['SD']}, {0: ['BD'], 4: ['BD'], 8: ['BD'], 12: ['BD']})
INST = B({}, {0: ['BD'], 4: ['BD'], 12: ['BD']})


def mmss(b):
    t = DOWN[b - 1]; return f'{int(t // 60)}:{int(t % 60):02d}'


def sec(name, a, z, **kw): return dict(name=name, a=a, z=z, t=mmss(a), **kw)


# estructura: límites verificados con armonía por compás (structure.bar_table), entrada de voz y cambio de textura
SECTIONS = [
    sec('INTRO', 1, 4, groove=None, hh=None, detect_all=True, note='tom de piso en corcheas · crescendo · la banda entra en el 3 del c. 4'),
    sec('ESTROFA 1', 5, 12, groove=ROCK, hh='4', note='HH en negras'),
    sec('PRE-CORO', 13, 16, groove=FOUR, hh='4', note='bombo en negras · sin redoblante'),
    sec('pre b', 17, 20, groove=ROCK, hh='4', noreh=True),
    sec('CORTE', 21, 22, groove=None, hh=None, detect_all=True),
    sec('BOMBO EN NEGRAS', 23, 26, groove=FOUR, hh='4', note='"crush crush crush" · 4 compases'),
    sec('CORO', 27, 34, groove=CORO, hh='CR4', note='crash/ride abierto en negras', kick_inferred=True),
    sec('INSTRUMENTAL', 35, 38, groove=INST, hh='HO&', detect_all=True, note='HH abierto en los "y" · toms'),
    sec('ESTROFA 2', 39, 46, groove=ROCK, hh='4'),
    sec('PRE-CORO', 47, 54, groove=ROCK, hh='4', note='esta vez con redoblante en 2 y 4'),
    sec('CORTE', 55, 56, groove=None, hh=None, detect_all=True),
    sec('BOMBO EN NEGRAS', 57, 60, groove=FOUR, hh='4'),
    sec('CORO 2', 61, 68, groove=CORO, hh='CR4', kick_inferred=True),
    sec('PUENTE', 69, 72, groove=FOURSD, hh='4', note='sin bajo · bombo y redoblante en negras'),
    sec('crescendo', 73, 76, groove=None, hh='4', detect_all=True, noreh=True, note='redoblante en aumento'),
    sec('PUENTE 2', 77, 84, groove=ROCK, hh='HO&', note='HH abierto en los "y"'),
    sec('CORO 3', 85, 100, groove=CORO, hh='CR4', note='16 compases', kick_inferred=True),
    sec('OUTRO', 101, 107, groove=None, hh='CR4', detect_all=True, note='6 compases + golpe final'),
]
BLD = Builder(specs, SECTIONS, OVR, EV, AB, DOWN, TX, systems_per_page=12)
S = BLD.build()

if __name__ == '__main__':
    from verify import count_from_mei
    print('compases expandidos:', len(S.X))
    conf = json.load(open(P + 'confidence.json'))['global'] if os.path.exists(P + 'confidence.json') else None
    mei = S.mei('CRUSHCRUSHCRUSH', ['Paramore · Riot! (2007) · batería · ♩ = 137 · 4/4' + (f' · confianza estimada {conf:.0f} %' if conf else ''),
                                    'Clave: x sobre el pentagrama = hi-hat (o = abierto) · x con línea adicional = crash · tom agudo 4º esp., tom de piso 2º esp.'])
    open(P + 'cc.mei', 'w').write(mei)
    tot, cnt = count_from_mei(mei); print('conteo MEI', tot, cnt)
    files, log = S.render(mei, P + 'ccs', scale=44, page_factor=float(sys.argv[1]) if len(sys.argv) > 1 else 1.2)
    print(files)
