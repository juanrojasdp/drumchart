"""R U Mine (Arctic Monkeys) — batería. 4/4, ♩≈97. Compases escritos desde la detección (events -> BarSpec),
con canonización a groove cuando difieren en <= 1 golpe. Correcciones del usuario: fills_rumine.json (si existe)."""
import sys, pickle, json, os, copy
sys.path.insert(0, '/home/claude/drumchart')
from notation import BarSpec, bar_layers
from score import Score, reh, above, below, harm, dyn
from clusters import spec_diff, spec_key

specs = pickle.load(open('/home/claude/am/specs.pkl', 'rb'))
OVR = {}
if os.path.exists('/home/claude/drumchart/fills_rumine.json'):
    OVR = {int(k): v for k, v in json.load(open('/home/claude/drumchart/fills_rumine.json')).items() if not k.startswith('_')}

def B(h, f): return BarSpec(h, f, sub=16, group=4)
A = B({4: ['SD'], 9: ['SD'], 12: ['SD']}, {0: ['BD'], 3: ['BD'], 6: ['BD'], 10: ['BD'], 14: ['BD']})
A_C = B({0: ['CR'], 4: ['SD'], 9: ['SD'], 12: ['SD']}, {0: ['BD'], 3: ['BD'], 6: ['BD'], 10: ['BD'], 14: ['BD']})
D1 = B({0: ['FT'], 4: ['SD'], 6: ['MT'], 7: ['MT'], 8: ['SD'], 9: ['FT'], 12: ['SD', 'CR']}, {0: ['BD'], 3: ['BD'], 14: ['BD']})
D2 = B({0: ['SD'], 4: ['SD'], 6: ['MT'], 7: ['MT'], 8: ['MT'], 9: ['FT'], 12: ['SD', 'CR']}, {3: ['BD'], 14: ['BD']})


TUPLETS = {(19, 3): '8t', (21, 3): '16t', (21, 4): '16t', (26, 3): '8t', (45, 2): '8t', (47, 3): '16t',
           (47, 4): '8t', (56, 4): '16t', (57, 2): '8t', (72, 4): '16t'}
EV = pickle.load(open('/home/claude/am/events4.pkl', 'rb'))
import numpy as np
AB = np.load('/home/claude/am/allbeats.npy'); DOWN = np.load('/home/claude/am/down.npy')
from clusters import tuplet_beat_from_events, best_offset
from drumtx import DrumTx
TX = DrumTx('/home/claude/am/sep/f7e0c4bc/am/drums.wav', DOWN, None, sub=16); TX.snare_pitch = 180.3
OPEN_HH = set(range(11, 27)) | set(range(35, 43)) | set(range(44, 49)) | set(range(65, 73))   # estrofas
CLOSED_HH = set(range(27, 34))                                                              # coro


def add_tuplets(b, s):
    beats = [k for (bb, k) in TUPLETS if bb == b]
    if not beats: return s
    off = best_offset(EV, DOWN, b)
    ons = TX.onsets(DOWN[b - 1] + off - 0.1, DOWN[b] + off, rel_db=10, min_rise=8)
    def cls(x):
        inst, _ = TX.classify(x); return [i for i in inst if i in ('BD', 'SD', 'HT', 'FT', 'CR')] or ['SD']
    for k in beats:
        i = 4 * (b - 1) + (k - 1)
        s.tupb[k - 1] = tuplet_beat_from_events(EV, AB[i] + off, AB[i + 1] + off, TUPLETS[(b, k)], onsets=ons, classify=cls)
        for sl in range(4 * (k - 1), 4 * k):
            s.h.pop(sl, None); s.f.pop(sl, None)
    return s


def add_hihat(b, s):
    kind = 'HO' if b in OPEN_HH else ('HH' if b in CLOSED_HH else None)
    if not kind: return s
    for beat in range(4):
        if beat in s.tupb: continue
        sl = range(4 * beat, 4 * beat + 4)
        hand = [i for k in sl for i in s.h.get(k, [])]
        if any(i in ('HT', 'MT', 'FT') for i in hand) or sum(len(s.h.get(k, [])) for k in sl) >= 3:
            continue                                   # tiempo de fill: las manos están ocupadas
        for k in (4 * beat, 4 * beat + 2):
            v = s.h.setdefault(k, [])
            if 'CR' not in v and kind not in v and 'HO' not in v and 'HH' not in v: v.append(kind)
    return s


CHOKE_BARS = {56}                 # corte obligado: negras de bombo + crash ahogado con la mano, encima del fill
FINAL_CRASH = set(range(73, 81))  # final: crash en los tiempos 1, 2 y 3


def add_beats(s, beats, insts):
    for beat in beats:
        if beat in s.tupb:
            d = s.tupb[beat]
            for i in insts:
                tgt = d.setdefault('feet' if i == 'BD' else 'hands', {})
                key = 0 if 0 in tgt or not any(isinstance(k, str) for k in tgt) else '0'
                tgt.setdefault(key, [])
                if i not in tgt[key]: tgt[key].append(i)
        else:
            for i in insts:
                tgt = s.f if i == 'BD' else s.h
                v = tgt.setdefault(4 * beat, [])
                if i not in v: v.append(i)
    return s


def clean(b):
    s = _clean(b)
    if not hasattr(s, 'tupb'): s.tupb = {}          # compases guardados antes de existir tupb
    if b not in OVR: s = add_tuplets(b, s)
    if b not in OVR: s = add_hihat(b, s)          # las correcciones del usuario son completas: no se les agrega nada
    if b in CHOKE_BARS: s = add_beats(s, range(4), ['BD', 'CR'])
    if b in FINAL_CRASH: s = add_beats(s, range(3), ['CR'])
    return s


def _clean(b):
    """compás detectado, con limpieza: redoblante coincidente con bombo+crash (falso por el crash) se quita,
    salvo en 2 y 4"""
    if b in OVR:
        d = OVR[b]; return BarSpec(d['hands'], d.get('feet'), d.get('ghost', []), d.get('grace'), d.get('acc', []), sub=16, group=4, tup=d.get('tup'), tupb=d.get('tupb'))
    s = copy.deepcopy(specs[b])
    for k, v in list(s.h.items()):
        if 'SD' in v and k in s.f and k not in (4, 12) and ('CR' in v or b in range(27, 34)):
            v.remove('SD')
            if not v: del s.h[k]
    return s


def canon(b, groove, groove_c=None, tol=1):
    if groove is A: tol = 2
    s = clean(b)
    if b in OVR or s.tupb or b in CHOKE_BARS or b in FINAL_CRASH: return s, False
    g = add_hihat(b, copy.deepcopy(groove)); gc = add_hihat(b, copy.deepcopy(groove_c)) if groove_c is not None else None
    if spec_diff(s, g) <= tol: return g, True
    if gc is not None and spec_diff(s, gc) <= tol: return gc, True
    return s, False


S = Score(per_system=4, systems_per_page=11)
S.m(bar_layers(B({}, {})), reh('INTRO') + above('♩ ≈ 97', 1, big=True) + above('gtr', 3) + below('0:00'))
S.X.append(B({}, {}))

def write_range(a, z, groove=None, groove_c=None, sb_first=False, ctrl_first='', labels=None):
    """escribe compases a..z; repeticiones (%) para iguales consecutivos; groove canónico con tolerancia"""
    prev = None; run = 0; first = True
    pending = []
    def flush():
        nonlocal run
        if run > 0 and prev is not None:
            S.rpt(run, prev); run = 0
    for b in range(a, z + 1):
        sp, _ = canon(b, groove, groove_c) if groove is not None else (clean(b), False)
        ctrl = (ctrl_first if first else '') + (labels.get(b, '') if labels else '')
        empty = not sp.h and not sp.f and not sp.tup
        if prev is not None and spec_key(sp) == spec_key(prev) and not ctrl:
            run += 1
        else:
            flush()
            if empty:
                S.rest(1, ctrl, sb=(sb_first and first)); prev = None
            else:
                S.bar(sp, ctrl, sb=(sb_first and first))
                prev = sp
        first = False
    flush()

# INTRO (riff con paradas): 2-9 escritos, 10 fill
write_range(2, 2, labels={2: above('fill', 1)})
write_range(3, 4)
S.m(bar_layers(clean(5)), above('corte (igual las 3 veces)', 1), left='rptstart')
S.m('<layer n="1"><mRest/></layer>', above('2×', 4, big=True), right='rptend')
S.X += [clean(5), B({}, {})] * 2
S.bar(clean(9))
write_range(10, 10, labels={10: above('fill', 1)})
S.body[-1] = S.body[-1].replace('</measure>', '</measure>', 1)
# ESTROFA 1
write_range(11, 26, A, A_C, sb_first=True, ctrl_first=reh('ESTROFA 1') + below('0:24') + above('HH abierto', 2),
            labels={15: above('fill', 3), 19: above('fill', 3), 21: above('fill', 3), 23: above('fill', 2), 26: above('corte', 3)})
# CORO (crash en acentos del riff)
write_range(27, 33, sb_first=True, ctrl_first=reh('CORO') + above('HH cerrado · crash + bombo en los acentos', 2) + below('1:03'))
write_range(34, 34, labels={34: above('fill', 1)})
# ESTROFA 2
write_range(35, 42, A, A_C, sb_first=True, ctrl_first=reh('ESTROFA 2') + below('1:23') + above('HH abierto', 2),
            labels={38: above('fill', 3), 42: above('fill', 1)})
S.rest(1, reh('STOP') + above('banda tacet', 2) + below('1:43'))
write_range(44, 48, A, A_C, ctrl_first=reh('ESTROFA') + below('1:45'), labels={45: above('fill', 3), 47: above('fill', 3)})
write_range(49, 56, D1, sb_first=True, ctrl_first=reh('TOMS') + below('1:58') + above('groove de toms', 2),
            labels={50: above('var.', 1), 56: above('fill + negras de bombo y crash AHOGADO (corte de banda)', 1)})
# BREAK: los mismos cortes de la intro (3 veces, cada 2 compases)
S.m(bar_layers(clean(57)), reh('BREAK') + below('2:17') + above('corte (igual que la intro)', 2), left='rptstart', sb=True)
S.m('<layer n="1"><mRest/></layer>', above('3×', 4, big=True) + above('gtr + voz', 2), right='rptend')
S.X += [clean(57), B({}, {})] * 3
write_range(63, 64, labels={64: above('entrada', 4)})
write_range(65, 72, A, A_C, sb_first=True, ctrl_first=reh('ESTROFA 3') + below('2:38') + above('HH abierto', 2), labels={72: above('fill', 1)})
write_range(73, 80, D2, sb_first=True, ctrl_first=reh('FINAL') + below('2:57') + above('groove de toms · crash en 1, 2 y 3', 2),
            labels={79: above('fill', 3), 80: above('fill', 3)})
S.bar(clean(81), above('corte final (el de la intro)', 1) + below('3:17'), right='end')

if __name__ == '__main__':
    print('compases expandidos:', len(S.X))
    conf = json.load(open('/home/claude/am/confidence_rumine.json'))['global'] if os.path.exists('/home/claude/am/confidence_rumine.json') else None
    mei = S.mei('R U MINE?', ['Arctic Monkeys · batería · ♩ ≈ 97 · 4/4' + (f' · confianza estimada {conf:.0f} %' if conf else ''),
                              'Clave: x sobre el pentagrama = hi-hat (o = abierto) · x con línea adicional = crash · toms: agudo 4º espacio, medio 4ª línea, piso 2º espacio'])
    open('/home/claude/am/rumine.mei', 'w').write(mei)
    files, log = S.render(mei, '/home/claude/am/rm', scale=44, page_factor=float(sys.argv[1]) if len(sys.argv) > 1 else 1.0)
    print(files); print(log[:600])
