"""crushcrushcrush (Paramore, 2007) — batería. 4/4, ♩ ≈ 137 (con click). Estudio, golpes muy presentes."""
import sys, pickle, json, os, numpy as np
sys.path.insert(0, '/home/claude/drumchart')
from notation import BarSpec
from builder import Builder
from drumtx import DrumTx
from clusters import events_to_barspec
from engine import section_groove, kick_bleed_filter
from score import cresc

P = '/home/claude/cc/'
AB = np.load(P + 'allbeats_v2.npy'); DOWN = np.load(P + 'down_v2.npy')
TX = DrumTx(P + 'sep/f7e0c4bc/cc/drums.wav', DOWN, None, sub=16); TX.snare_pitch = 183.0
EV = pickle.load(open(P + 'events_v2.pkl', 'rb'))   # motor v2: ADTOF + Beat This
NB = len(DOWN) - 1
specs = {b: events_to_barspec(EV, DOWN, b) for b in range(1, NB + 1)}
OVR = {}   # sin correcciones a mano: motor puro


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
FILTERED = [sec_['name'] + f" {sec_['a']}-{sec_['z']}" for sec_ in SECTIONS if kick_bleed_filter(specs, sec_['a'], sec_['z'])]
print('toms = resonancia del bombo en:', FILTERED)

# ---- correcciones del músico (5 dic 2026) ----
def drop(*inst):
    def f(sp):
        for k in list(sp.h):
            sp.h[k] = [i for i in sp.h[k] if i not in inst]
            if not sp.h[k]: del sp.h[k]
        return sp
    return f
# puente c. 73-76: bombo siempre en negras; dos toms juntos (agudo + piso)
T2 = ['HT', 'FT']
Q = {'0': ['BD'], '4': ['BD'], '8': ['BD'], '12': ['BD']}
OVR[73] = {'hands': {'0': T2, '6': T2, '12': T2}, 'feet': Q, 'src': 'user: toms en la 1ª negra, la 2ª corchea del 2 y el 4'}
OVR[74] = {'hands': {'10': T2, '12': T2}, 'feet': Q, 'src': 'user: toms en el contratiempo del 3 y la negra del 4'}
OVR[75] = dict(OVR[73]); OVR[75]['src'] = 'user: igual al c. 73'
OVR[76] = {'hands': {str(k): T2 for k in range(0, 16, 2)}, 'feet': Q, 'src': 'user: corcheas en ambos toms con crescendo, bombo en negras'}

for sec_ in SECTIONS:
    if not sec_.get('detect_all'):
        sec_['groove'] = section_groove(specs, sec_['a'], sec_['z'])
    sec_['hh'] = None
    if sec_.get('note') and not any(x in sec_['note'] for x in ('compases', 'crush')): sec_.pop('note')   # notas de oído viejas fuera
    if sec_['name'] == 'BOMBO EN NEGRAS': sec_['name'] = 'SUBIDA'
# secciones que el músico describió completas: groove sin tambores de mano inventados
for sec_ in SECTIONS:
    if (sec_['a'], sec_['z']) in ((13, 16), (23, 26), (57, 60), (69, 72)):
        sec_['groove'] = drop('SD', 'FT', 'HT', 'MT')(section_groove(specs, sec_['a'], sec_['z']))
        sec_['groove_only'] = True; sec_['detect_all'] = False
        sec_['src_user'] = True
SECTIONS[[i for i, x in enumerate(SECTIONS) if x['a'] == 69][0]]['z'] = 72
BLD = Builder(specs, SECTIONS, OVR, EV, AB, DOWN, TX, systems_per_page=12)
def bar8(sp):
    # ritmo normal; el hi-hat se abre solo en el 4 (y suena hasta el final del compás)
    g = [x for x in SECTIONS if x['a'] == 5][0]['groove']
    h = {k: list(v) for k, v in g.h.items()}; f = {k: list(v) for k, v in g.f.items()}
    h[12] = [i if i != 'HH' else 'HO' for i in h.get(12, [])]
    h.pop(14, None)
    return BarSpec(h, f, sub=16, group=4)   # objeto nuevo: no tocar el groove compartido
BLD.patch(8, bar8, fill=False)
BLD.extra_ctrl = {76: cresc(4)}
for sec_ in SECTIONS:
    if sec_.get('src_user'):
        for b in range(sec_['a'], sec_['z'] + 1): BLD.source[b] = 'user'
S = BLD.build()

if __name__ == '__main__':
    from verify import count_from_mei
    print('compases expandidos:', len(S.X))
    conf = json.load(open(P + 'confidence_v2.json'))['global'] if os.path.exists(P + 'confidence_v2.json') else None
    MEI_ARGS = ('CRUSHCRUSHCRUSH', ['Paramore · Riot! (2007) · batería · ♩ = 137 · 4/4' + (f' · confianza estimada {conf:.0f} %' if conf else ''),
                                    'Clave: x sobre el pentagrama = hi-hat (o = abierto) · x con línea adicional = crash · tom agudo 4º esp., tom de piso 2º esp.'])
    from score import render_fit, Score
    def build(spp):
        BLD.S = Score(per_system=4, systems_per_page=spp); S2 = BLD.build()
        return S2, S2.mei(*MEI_ARGS)
    files, spp, S, mei = render_fit(build, P + 'ccs2', scale=44, page_factor=float(sys.argv[1]) if len(sys.argv) > 1 else 1.2)
    open(P + 'cc2.mei', 'w').write(mei)
    print(files, 'sistemas por página', spp)
    tot, cnt = count_from_mei(mei); print('conteo MEI', tot, cnt)
