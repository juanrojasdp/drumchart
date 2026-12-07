"""Rosanna (Toto, 1982) — batería. Shuffle a medio tiempo escrito en 12/8 (♩. ≈ 83 = 4/4 ♩≈166 en tresillos).
Motor v2 (ADTOF + Beat This), rejilla en compases de medio tiempo verificada por la posición del redoblante."""
import sys, pickle, json, numpy as np
sys.path.insert(0, '/home/claude/drumchart')
from score import Score, reh, above, below, render_fit
from engine import events
from builder_t import bar_specs, section_groove, extra_drums, unify_hihat
from notation import BarSpec

P = '/home/claude/rs/'; C = '/home/claude/bench/cache/_rosanna.npz'
D = pickle.load(open(P + 'grid_half.pkl', 'rb'))['D']
EV = events(P + 'rs.wav', P + 'sep/f7e0c4bc/rs/drums.wav', C, quiet_db=-15, quiet_factor=0.35)
NB = len(D) - 1
ACT = np.load(C)['act']
SP = bar_specs(EV, D, act=ACT)
SP[1] = bar_specs(EV, D[:2], slots=6, act=ACT)[1]          # anacrusa de medio compás (6/8)
SP[1].sub, SP[1].group = 12, 6


def mmss(b): t = D[b - 1]; return f'{int(t // 60)}:{int(t % 60):02d}'


def sec(name, a, z, **kw): return dict(name=name, a=a, z=z, **kw)


SECTIONS = [
    sec('INTRO', 2, 13, note='shuffle a medio tiempo'),
    sec('ESTROFA 1', 14, 27),
    sec('PRE-CORO', 28, 37),
    sec('CORO', 38, 48, note='redoblante en 2 y 4'),
    sec('CORTE', 49, 50, hits=True),
    sec('RIFF', 51, 67),
    sec('ESTROFA 2', 68, 81),
    sec('PRE-CORO', 82, 91),
    sec('CORO 2', 92, 102),
    sec('CORTE', 103, 104, hits=True),
    sec('RIFF', 105, 121),
    sec('SOLO', 122, 135),
    sec('PRE-CORO (instr.)', 136, 145, note='ride'),
    sec('CORO 3', 146, 155, note='recto: bombo en negras'),
    sec('HITS', 156, 158, hits=True),
    sec('RIFF', 159, 175),
    sec('RIFF', 176, 192, note='ride'),
    sec('OUTRO', 193, 227, note='fade'),
]


for sc in SECTIONS:
    if unify_hihat(SP, sc['a'], sc['z']):
        sc['note'] = (sc.get('note', '') + ' · HH semiabierto').strip(' ·')


def hand_extra(sp, g):
    return sum(1 for s, v in sp.h.items() for i in v if i in ('SD', 'HT', 'MT', 'FT') and i not in g.h.get(s, []) and f'{s}:{i}' not in sp.ghost)


def key(sp): return (tuple(sorted((k, tuple(v)) for k, v in sp.h.items())), tuple(sorted(sp.f)), tuple(sorted(sp.ghost)))


def build(spp=12):
    S = Score(empty=BarSpec({}, {}, sub=24, group=6), per_system=4, systems_per_page=spp)
    S.bar(SP[1], above('anacrusa', 1), pre='<scoreDef meter.count="6" meter.unit="8"/>')
    first_pre = '<scoreDef meter.count="12" meter.unit="8"/>'
    fills = []
    exp = 2
    for sc in SECTIONS:
        assert sc['a'] == exp, f"hueco antes de {sc['name']}"; exp = sc['z'] + 1
        g = section_groove(SP, sc['a'], sc['z'])
        bars = []
        for b in range(sc['a'], sc['z'] + 1):
            sp = SP[b]
            if sc.get('hits') or extra_drums(sp, g) >= 2: bars.append((b, sp, True))
            else: bars.append((b, g, False))
        i = 0
        while i < len(bars):
            b, sp, fl = bars[i]
            j = i + 1
            while j < len(bars) and not bars[j][2] and key(bars[j][1]) == key(sp) and not fl: j += 1
            ctrl = ''
            if i == 0:
                ctrl += reh(sc['name']) + below(mmss(b)) + (above(sc['note'], 1) if sc.get('note') else '')
            elif fl and not sc.get('hits') and hand_extra(sp, g) >= 2: ctrl += above('fill', 1); fills.append(b)   # variaciones de bombo: se escriben, sin 'fill'
            S.bar(sp, ctrl, sb=(i == 0), pre=first_pre if b == 2 else '')
            if j - i > 1: S.rpt(j - i - 1, sp)
            i = j
    assert exp == NB + 1, f'las secciones cubren hasta {exp - 1}, la rejilla tiene {NB}'
    sub = ['Toto · Toto IV (1982) · batería · ♩. ≈ 83 (shuffle a medio tiempo = 4/4 ♩≈166 en tresillos)',
           'motor v2 sin correcciones · ride/hi-hat abierto/crash por confirmar · (x) = nota fantasma']
    return S, S.mei('ROSANNA', sub, meter=(12, 8))


if __name__ == '__main__':
    from verify import count_from_mei
    files, spp, S, mei = render_fit(build, P + 'rss', scale=42, page_factor=float(sys.argv[1]) if len(sys.argv) > 1 else 1.25)
    open(P + 'rs.mei', 'w').write(mei)
    print(files, 'sistemas/página', spp)
    print('conteo MEI', count_from_mei(mei))
