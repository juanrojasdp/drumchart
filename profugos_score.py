import pickle
"""Prófugos (Soda Stereo, Gira Me Verás Volver, en vivo) — batería. 4/4, ♩ 125→130 (acelera)."""
import sys, pickle, json, os, numpy as np
sys.path.insert(0, '/home/claude/drumchart')
from notation import BarSpec
from builder import Builder
from drumtx import DrumTx

P = '/home/claude/pf/'
specs = pickle.load(open(P + 'specs.pkl', 'rb')); EV = pickle.load(open(P + 'events.pkl', 'rb'))
AB = np.load(P + 'allbeats.npy'); DOWN = np.load(P + 'down.npy')
TX = DrumTx(P + 'sep/f7e0c4bc/pf/drums.wav', DOWN, None, sub=16); TX.snare_pitch = 207.0
OVR = {}
if os.path.exists('/home/claude/drumchart/fills_profugos.json'):
    OVR = {int(k): v for k, v in json.load(open('/home/claude/drumchart/fills_profugos.json')).items() if not k.startswith('_')}

def B(h, f): return BarSpec(h, f, sub=16, group=4)
ROCK = B({4: ['SD'], 12: ['SD']}, {0: ['BD'], 8: ['BD']})
INTRO = B({}, {0: ['BD'], 8: ['BD'], 15: ['BD']})
import librosa
from clusters import best_offset
from tom_probe import bar_from_probe
Y, _ = librosa.load(P + 'sep/f7e0c4bc/pf/drums.wav', sr=22050)


def bridge_bar(b, last=False, src='auto: puente, toms por tono (bombo en negras confirmado por el músico)'):
    off = best_offset(EV, DOWN, b); a, c = DOWN[b - 1] + off, DOWN[b] + off
    hands, feet = bar_from_probe(Y, 22050, a, c, 207.0, kick_quarters=not last)
    return {'hands': {str(k): v for k, v in hands.items()}, 'feet': {str(k): v for k, v in feet.items()}, 'src': src}


for b in (68, 69, 70, 71):
    OVR.setdefault(b, bridge_bar(b, last=(b == 71)))
for b in (106, 107, 108, 109):
    OVR.setdefault(b, bridge_bar(b, last=(b == 109)))


def mmss(b):
    t = DOWN[b - 1]; return f'{int(t // 60)}:{int(t % 60):02d}'


def sec(name, a, z, **kw):
    n = z - a + 1
    return dict(name=name, a=a, z=z, t=mmss(a), **kw)


# estructura: cada límite verificado con armonía (bars.txt), entrada/salida del hi-hat (hh_presence) y voz;
# frases de 10 compases en los coros y de 4 en los puentes (no se asumen múltiplos de 4 ni se copia el primer coro)
SECTIONS = [
    sec('INTRO', 1, 8, groove=INTRO, hh='16', note='HH cerrado en semicorcheas · sin redoblante'),
    sec('RIFF', 9, 17, groove=ROCK, hh='16'),
    sec('ESTROFA 1', 18, 33, groove=ROCK, hh='16'),
    sec('INTERLUDIO', 34, 41, groove=ROCK, hh='16'),
    sec('ESTROFA 2', 42, 57, groove=ROCK, hh='16'),
    sec('CORO', 58, 67, groove=ROCK, hh='wash', note='"no seas tan cruel" · 10 compases · HH semiabierto', kick_inferred=True),
    sec('PUENTE', 68, 71, groove=None, hh=None, note='4 compases · bombo en negras · sin HH · toms', detect_all=True),
    sec('INTERLUDIO', 72, 79, groove=ROCK, hh='16'),
    sec('ESTROFA 3', 80, 95, groove=ROCK, hh='16'),
    sec('CORO 2', 96, 105, groove=ROCK, hh='wash', note='instrumental · 10 compases · HH semiabierto', kick_inferred=True),
    sec('PUENTE', 106, 109, groove=None, hh=None, note='4 compases · bombo en negras · sin HH · toms', detect_all=True),
    sec('INTERLUDIO', 110, 117, groove=ROCK, hh='16'),
    sec('SOLO', 118, 125, groove=ROCK, hh='wash', note='solo de guitarra · HH semiabierto · parón en el último compás', kick_inferred=True),
    sec('INTERLUDIO', 126, 133, groove=ROCK, hh='16'),
    sec('BREAK', 134, 135, groove=None, hh=None, detect_all=True),
    sec('CORO (final)', 136, 156, groove=ROCK, hh='wash', note='21 compases · HH semiabierto', kick_inferred=True),
    sec('TRAMO BAJO', 157, 164, groove=INTRO, hh='16', note='8 compases · solo bombo y HH'),
    sec('SUBIDA', 165, 172, groove=ROCK, hh='16', groove_only=True, note='8 compases · ritmo de estrofa'),
    sec('FINAL', 173, 178, groove=ROCK, hh='wash', groove_only=True, note='4 de coro + corte del compás 1 + negra de bombo', kick_inferred=True),
]
BLD = Builder(specs, SECTIONS, OVR, EV, AB, DOWN, TX, systems_per_page=13)
_HP = pickle.load(open(P + 'hh_presence.pkl', 'rb'))
BLD.hh_present = lambda b: _HP.get(b, 9) >= 1.5
def patch9(sp):
    # tiempos 1-2 perfectos; tiempo 3: HH en semicorcheas + redoblante en la 1ª y 3ª; tiempo 4: 4 semicorcheas de redoblante
    for k in range(8, 16): sp.h.pop(k, None)
    for k in (12, 13, 14, 15): sp.f.pop(k, None)
    for k in (8, 9, 10, 11): sp.h[k] = ['HH']
    sp.h[8] = ['HH', 'SD']; sp.h[10] = ['HH', 'SD']
    for k in (12, 13, 14, 15): sp.h[k] = ['SD']
    sp.tupb = {kk: v for kk, v in sp.tupb.items() if kk < 2}
    return sp


def patch37(sp):
    # faltaba el redoblante a tiempo en el 4; el HH en semicorcheas sigue
    sp.tupb.pop(3, None)
    for k in (12, 13, 14, 15):
        v = sp.h.setdefault(k, [])
        if 'HH' not in v: v.append('HH')
    if 'SD' not in sp.h[12]: sp.h[12].append('SD')
    return sp


def patch77(sp):
    # tiempos 2 y 3: carreras completas de 4 semicorcheas (instrumento dominante del fill; sin HH ahí)
    for beat in (1, 2):
        sp.tupb.pop(beat, None)
        for k in range(4 * beat, 4 * beat + 4):
            v = [i for i in sp.h.get(k, []) if i not in ('HH', 'HO')]
            if not any(i in ('SD', 'HT', 'MT', 'FT') for i in v): v.append('SD')
            sp.h[k] = v
    return sp


BLD.patch(9, patch9); BLD.patch(37, patch37); BLD.patch(77, patch77)
S = BLD.build()

if __name__ == '__main__':
    print('compases expandidos:', len(S.X))
    conf = json.load(open(P + 'confidence.json'))['global'] if os.path.exists(P + 'confidence.json') else None
    mei = S.mei('PRÓFUGOS', ['Soda Stereo · Gira Me Verás Volver (en vivo) · batería · ♩ 125 → 130 · 4/4' + (f' · confianza estimada {conf:.0f} %' if conf else ''),
                            'Clave: x sobre el pentagrama = hi-hat (o = semiabierto) · x con línea adicional = crash · toms: agudo 4º esp., medio 4ª línea, piso 2º esp.'])
    open(P + 'pf.mei', 'w').write(mei)
    files, log = S.render(mei, P + 'pfs', scale=44, page_factor=float(sys.argv[1]) if len(sys.argv) > 1 else 1.13)
    print(files)
