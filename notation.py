"""
notation.py — convierte compases de batería (rejilla de semicorcheas) en MEI para Verovio.

Un compás se describe así (slots = semicorcheas; en 6/8 hay 12, en 4/4 hay 16):
    {'hands': {slot: ['R','SD']}, 'feet': {slot: ['BD']},
     'ghost': ['2:SD'], 'grace': {slot: n}, 'acc': ['0:CR']}
Instrumentos: BD bombo, SD redoblante, HT tom agudo, MT tom medio, FT tom de piso,
HH hi-hat, R ride, CR crash, CS cross-stick.

Reglas de escritura:
  * cada grupo de pulso (negra con puntillo en 6/8, negra en 4/4) se escribe por separado;
  * si un grupo solo tiene corcheas, se usan duraciones de corchea agrupadas (negra+corchea, etc.);
  * si hay semicorcheas, el grupo se escribe por pares de semicorcheas con una barra que une todo el grupo;
  * apoyaturas (flam/ruff) antes del golpe principal; ghosts entre paréntesis.
"""

POS = {'BD': ('f', 4, None), 'SD': ('c', 5, None), 'HT': ('e', 5, None), 'MT': ('d', 5, None),
       'FT': ('a', 4, None), 'HH': ('g', 5, 'x'), 'HO': ('g', 5, 'x'), 'RB': ('f', 5, 'diamond'), 'R': ('f', 5, 'x'), 'CR': ('a', 5, 'x'), 'CS': ('c', 5, 'x')}
DUR16 = {1: ('16', 0), 2: ('8', 0), 3: ('8', 1), 4: ('4', 0), 6: ('4', 1), 8: ('2', 0), 12: ('2', 1)}


class BarSpec:
    """tup: {mitad: {'grid': '8t'|'4t', 'hands': {slot: [...]}, 'feet': {slot: [...]}}}  (8t: 6 slots por mitad, 4t: 3)"""
    def __init__(self, hands=None, feet=None, ghost=(), grace=None, acc=(), sub=12, group=6, tup=None, tupb=None):
        self.h = {int(k): list(v) for k, v in (hands or {}).items()}
        self.f = {int(k): list(v) for k, v in (feet or {}).items()}
        self.ghost = set(ghost); self.acc = set(acc)
        self.grace = {int(k): v for k, v in (grace or {}).items()}
        self.sub, self.group = sub, group
        self.tup = {int(k): v for k, v in (tup or {}).items()}
        # tupb: tresillos/seisillos POR TIEMPO {tiempo(0..): {'grid': '16t'|'8t', 'hands': {slot: [...]}, 'feet': {...}}}
        self.tupb = {int(k): v for k, v in (tupb or {}).items()}

    @classmethod
    def from_eighths(cls, hands, feet=None, sub=12, group=6):
        """'CR,-,R,R+SD,-,R+g'  (g = ghost de redoblante, sufijo > = acento)"""
        def parse(s):
            out, gh, ac = {}, [], []
            if not s: return out, gh, ac
            for i, x in enumerate(s.split(',')):
                if x == '-': continue
                insts = []
                for c in x.split('+'):
                    a = c.endswith('>'); c = c.rstrip('>')
                    if c == 'g': c = 'SD'; gh.append(f'{2 * i}:SD')
                    if a: ac.append(f'{2 * i}:{c}')
                    insts.append(c)
                out[2 * i] = insts
            return out, gh, ac
        h, gh, ac = parse(hands); f, _, _ = parse(feet)
        return cls(h, f, gh, None, ac, sub, group)


def _note_xml(slot, inst, spec, in_chord):
    p, o, head = POS[inst]
    a = f' head.shape="{head}"' if head else ''
    if f'{slot}:{inst}' in spec.ghost: a += ' head.mod="paren"'
    return p, o, a


def _event(spec, slot, insts, dur, dots, stem, xid=None):
    d = f' dur="{dur}"' + (f' dots="{dots}"' if dots else '')
    i = f' xml:id="{xid}"' if xid else ''
    acc = any(f'{slot}:{x}' in spec.acc for x in insts)
    art = '<artic artic="acc"/>' if acc else ''
    if 'HO' in insts: art += '<artic artic="open" place="above"/>'
    if len(insts) == 1:
        p, o, a = _note_xml(slot, insts[0], spec, False)
        return f'<note{i}{d} pname="{p}" oct="{o}"{a} stem.dir="{stem}">{art}</note>'
    inner = ''.join('<note pname="{}" oct="{}"{}/>'.format(*_note_xml(slot, x, spec, True)) for x in insts)
    return f'<chord{i}{d} stem.dir="{stem}">{inner}{art}</chord>'


def _grace(spec, slot, insts, stem):
    n = spec.grace.get(slot, 0)
    if not n: return ''
    if stem == 'down' and spec.h.get(slot): return ''      # la apoyatura va una sola vez (en la voz de manos si existe)
    inst = getattr(spec, 'grace_inst', {}).get(slot) or ('SD' if 'SD' in insts else insts[0])
    p, o, _ = POS[inst]
    g = ''.join(f'<note grace="unacc" dur="{"32" if n > 1 else "8"}" pname="{p}" oct="{o}" stem.dir="up"/>' for _ in range(n))
    return f'<beam>{g}</beam>' if n > 1 else g


def _group(spec, events, g0, stem, empty):
    G = spec.group
    sl = [g0 + j for j in range(G)]
    E = {s: events[s] for s in sl if s in events}
    R = lambda dur16: f'<{empty} dur="{DUR16[dur16][0]}"' + (f' dots="{DUR16[dur16][1]}"' if DUR16[dur16][1] else '') + '/>'
    if not E:
        return R(G)
    odd = any((s - g0) % 2 for s in E)
    if not odd:
        # escritura en corcheas: cada golpe dura hasta el siguiente (sin pasar del grupo)
        out, items, s = '', [], g0
        starts = sorted(E)
        if starts[0] > g0: items.append(('r', starts[0] - g0))
        for k, st in enumerate(starts):
            end = starts[k + 1] if k + 1 < len(starts) else g0 + G
            ln = end - st
            if ln not in DUR16: items.append(('n', 2, st)); items.append(('r', ln - 2))
            else: items.append(('n', ln, st))
        # unir corcheas consecutivas con barra
        buf = []
        def flush():
            nonlocal out, buf
            if len(buf) >= 2: out += '<beam>' + ''.join(buf) + '</beam>'
            else: out += ''.join(buf)
            buf = []
        for it in items:
            if it[0] == 'r':
                flush(); out += R(it[1])
            else:
                ln, st = it[1], it[2]
                d, dots = DUR16[ln]
                x = _grace(spec, st, E[st], stem) + _event(spec, st, E[st], d, dots, stem)
                if ln == 2 and not spec.grace.get(st):
                    buf.append(x)
                else:
                    flush(); out += x
        flush()
        return out
    # escritura en semicorcheas
    body = ''
    for j in range(0, G, 2):
        a, b = g0 + j, g0 + j + 1
        if a in E and b in E:
            body += _event(spec, a, E[a], '16', 0, stem) + _event(spec, b, E[b], '16', 0, stem)
        elif a in E:
            body += _event(spec, a, E[a], '8', 0, stem)
        elif b in E:
            body += f'<{empty} dur="16"/>' + _event(spec, b, E[b], '16', 0, stem)
        else:
            body += f'<{empty} dur="8"/>'
    pre = ''.join(_grace(spec, s, E[s], stem) for s in sorted(E) if s == g0)
    return pre + '<beam>' + body + '</beam>'


def _tuplet_half(spec, d, key, stem, empty):
    """medio compás en tresillos: 8t = dos grupos de 3 corcheas; 4t = un grupo de 3 negras"""
    ev = {int(k): v for k, v in d.get(key, {}).items()}
    if d['grid'] == '4t':
        if not ev: return f'<{empty} dur="2"/>'
        body = ''.join(_event(spec, -1, ev[k], '4', 0, stem) if k in ev else f'<rest dur="4"/>' if empty == 'rest' else '<space dur="4"/>' for k in range(3))
        vis = 'true' if empty == 'rest' else 'false'
        return f'<tuplet num="3" numbase="2" bracket.visible="{vis}" num.visible="{vis}">{body}</tuplet>'
    out = ''
    for g in range(2):
        sl = [3 * g + j for j in range(3)]
        if not any(s in ev for s in sl):
            out += f'<{empty} dur="4"/>'; continue
        body = ''.join(_event(spec, -1, ev[s], '8', 0, stem) if s in ev else (f'<rest dur="8"/>' if empty == 'rest' else '<space dur="8"/>') for s in sl)
        vis = 'true' if empty == 'rest' else 'false'
        out += f'<tuplet num="3" numbase="2" num.visible="{vis}" bracket.visible="false"><beam>{body}</beam></tuplet>'
    return out


def _tuplet_beat(spec, d, key, stem, empty):
    """un tiempo en seisillo (6 semicorcheas) o tresillo de corchea (3 corcheas)"""
    ev = {int(k): v for k, v in d.get(key, {}).items()}
    n, dur, nb = (6, '16', 4) if d['grid'] == '16t' else (3, '8', 2)
    if not ev: return f'<{empty} dur="4"/>'
    body = ''.join(_event(spec, -1, ev[s], dur, 0, stem) if s in ev else f'<{"rest" if empty == "rest" else "space"} dur="{dur}"/>' for s in range(n))
    vis = 'true' if empty == 'rest' else 'false'
    return f'<tuplet num="{n}" numbase="{nb}" num.visible="{vis}" bracket.visible="false"><beam>{body}</beam></tuplet>'


def bar_layers(spec):
    def layer(events, stem, empty, key):
        out = ''
        per_half = spec.sub // 2
        for hf in range(2):
            if hf in spec.tup:
                out += _tuplet_half(spec, spec.tup[hf], key, stem, empty)
                continue
            for g in range(hf * per_half, (hf + 1) * per_half, spec.group):
                beat = g // spec.group
                if beat in spec.tupb:
                    out += _tuplet_beat(spec, spec.tupb[beat], key, stem, empty)
                else:
                    out += _group(spec, events, g, stem, empty)
        return out
    l1 = layer(spec.h, 'up', 'rest', 'hands')
    if spec.f or any(v.get('feet') for v in spec.tup.values()) or any(v.get('feet') for v in spec.tupb.values()):
        l2 = layer(spec.f, 'down', 'space', 'feet')
        return f'<layer n="1">{l1}</layer><layer n="2">{l2}</layer>'
    return f'<layer n="1">{l1}</layer>'
