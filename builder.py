"""
builder.py — ensamblador genérico de partituras de batería (reúne lo aprendido en 5 canciones).

Entrada:
  specs     {compás: BarSpec detectado}
  sections  [dict(name, a, z, groove=BarSpec, hh='16'|'8'|'wash'|None, t='0:25', note='', kick_inferred=bool)]
  overrides {compás: dict(hands, feet, tupb, ...)}  (correcciones del músico: completas, no se les agrega nada)
Reglas:
  - un compás se escribe como el groove de su sección salvo que tenga >= extra_min golpes DE MÁS (lo detectado que el groove
    no tiene). Golpes que faltan no cuentan: no detectar no prueba ausencia (bombo tapado, hi-hat sin ataque).
  - crash detectado en el 1 se conserva.
  - hi-hat por sección: '16' cerrado en semicorcheas, '8' en corcheas, 'wash' semiabierto en semicorcheas (colchón sin
    ataques visibles → marcado como supuesto). En tiempos de fill (toms o >= 3 golpes de mano) no se pone hi-hat.
  - tresillos/seisillos por tiempo en compases de fill (prueba con golpes fuertes).
  - procedencia por compás para confidence.py: 'user', 'auto', 'inferred'.
"""
import copy, numpy as np
from notation import BarSpec, bar_layers
from score import Score, reh, above, below
from clusters import spec_diff, spec_key, beat_grid_test, tuplet_beat_from_events, best_offset

HHMAP = {'16': ('HH', range(16)), '8': ('HH', range(0, 16, 2)), 'wash': ('HH', range(16)),
         '4': ('HH', range(0, 16, 4)), 'CR4': ('CR', range(0, 16, 4)), 'R4': ('R', range(0, 16, 4)), 'R8': ('R', range(0, 16, 2)),
         'HO&': ('HO', range(2, 16, 4))}   # negras de HH / crash / ride; HH abierto en los 'y'   # semiabierto: se indica con texto


def extra_hits(det, groove):
    A = {(k, i) for k, v in det.h.items() for i in v if i not in ('HH', 'HO')} | {(k, 'BD') for k in det.f}
    G = {(k, i) for k, v in groove.h.items() for i in v} | {(k, 'BD') for k in groove.f}
    return {x for x in A - G if not (x[0] == 0 and x[1] == 'CR')}


def add_hh(spec, mode):
    if not mode: return spec
    inst, slots = HHMAP[mode]
    for beat in range(4):
        if beat in getattr(spec, 'tupb', {}): continue
        sl = range(4 * beat, 4 * beat + 4)
        hand = [i for k in sl for i in spec.h.get(k, [])]
        busy = any(i in ('HT', 'MT', 'FT') for i in hand) or sum(len([i for i in spec.h.get(k, []) if i not in ('HH', 'HO')]) for k in sl) >= 3
        if busy: continue
        for k in sl:
            if k not in slots: continue
            v = spec.h.setdefault(k, [])
            if 'CR' not in v and 'HH' not in v and 'HO' not in v: v.append(inst)
    return spec


def complete_runs(spec, min_hits=2):
    """lección (Prófugos c. 9, 37, 77): en un fill, un tiempo con carrera de semicorcheas incompleta casi siempre es
    una carrera completa a la que el detector le perdió golpes (los golpes suaves dentro de una carrera se enmascaran).
    Si un tiempo tiene >= min_hits golpes de mano en semicorcheas y huecos ENTRE el primero y el último, se rellenan con
    el instrumento dominante del tiempo. Si la carrera empieza después del tiempo y termina en la última semicorchea, se
    completa hacia el inicio del tiempo solo cuando el tiempo anterior también era carrera."""
    added = []
    def hands_at(k): return [i for i in spec.h.get(k, []) if i in ('SD', 'HT', 'MT', 'FT')]
    for beat in range(4):
        if beat in getattr(spec, 'tupb', {}): continue
        sl = list(range(4 * beat, 4 * beat + 4))
        hit = [k for k in sl if hands_at(k)]
        if len(hit) < min_hits: continue
        if all((k - sl[0]) % 2 == 0 for k in hit): continue     # corcheas (1 e &): figura completa, no se rellena (crushcrushcrush outro)
        from collections import Counter
        dom = Counter(i for k in hit for i in hands_at(k)).most_common(1)[0][0]
        prev_run = beat > 0 and sum(1 for k in range(4 * beat - 4, 4 * beat) if hands_at(k)) >= 3
        lo = sl[0] if (prev_run or hit[0] == sl[0]) else hit[0]
        for k in range(lo, hit[-1] + 1):
            if not hands_at(k):
                spec.h.setdefault(k, []).append(dom); added.append(k)
    return added


class Builder:
    def __init__(self, specs, sections, overrides=None, events=None, allbeats=None, down=None, tx=None,
                 extra_min=2, per_system=4, systems_per_page=11):
        self.specs, self.sections, self.ovr = specs, sections, overrides or {}
        self.ev, self.ab, self.down, self.tx = events, allbeats, down, tx
        self.extra_min = extra_min
        self.S = Score(per_system=per_system, systems_per_page=systems_per_page)
        self.source, self.kind, self.fills = {}, {}, set()
        self.hh_present = None          # callback(b) -> bool: ¿hay ataques de hi-hat en este compás?
        self.completed = {}

    def tuplets(self, b, spec):
        if self.tx is None: return spec
        off = best_offset(self.ev, self.down, b)
        ons = self.tx.onsets(self.down[b - 1] + off - 0.1, self.down[b] + off, rel_db=10, min_rise=8)
        for k in range(4):
            i = 4 * (b - 1) + k
            if i + 1 >= len(self.ab): break
            a, c = self.ab[i] + off, self.ab[i + 1] + off
            g, _ = beat_grid_test(ons, a, c)
            if g != '16':
                d = tuplet_beat_from_events(self.ev, a, c, g, onsets=ons, classify=lambda x: ['SD'])
                # lección (Prófugos c. 37, 65, 77): un tiempo de tresillo/seisillo debe leerse como figura completa.
                # Si las manos no llenan al menos la mitad + 1 de las subdivisiones, es ruido de tiempo en vivo -> semicorcheas.
                n = 6 if g == '16t' else 3
                need = n if n == 3 else n - 1          # tresillo: las 3 notas; seisillo: al menos 5 (figura que se lee completa)
                if len(d['hands']) >= need:
                    spec.tupb[k] = d
                    for sl in range(4 * k, 4 * k + 4): spec.h.pop(sl, None); spec.f.pop(sl, None)
        return spec

    def bar_for(self, b, sec):
        if b in self.ovr:
            d = self.ovr[b]; src = str(d.get('src', 'user'))
            self.source[b] = 'user' if src.startswith('user') else ('auto' if src.startswith('auto') else 'inferred')
            self.fills.add(b)
            sp = BarSpec(d.get('hands', {}), d.get('feet', {}), d.get('ghost', []), d.get('grace'), d.get('acc', []),
                         sub=16, group=4, tup=d.get('tup'), tupb=d.get('tupb'))
            sp.grace_inst = {int(k): v for k, v in d.get('grace_inst', {}).items()}
            return sp, True
        det = copy.deepcopy(self.specs.get(b, BarSpec({}, {}, sub=16, group=4)))
        if not hasattr(det, 'tupb'): det.tupb = {}
        g = sec.get('groove')
        force = sec.get('detect_all', False)
        if g is not None and not force and (sec.get('groove_only') or len(extra_hits(det, g)) < self.extra_min):
            out = copy.deepcopy(g); out.tupb = {}
            if 'CR' in det.h.get(0, []): out.h.setdefault(0, []); out.h[0] = ['CR'] + [i for i in out.h[0] if i != 'CR']
            self.source[b] = 'inferred' if (sec.get('hh') == 'wash' or sec.get('kick_inferred')) else 'auto'
            return add_hh(out, sec.get('hh')), False

        # compás de fill / sección especial
        self.fills.add(b)
        det = self.tuplets(b, det)
        added = complete_runs(det)
        if added: self.completed[b] = added
        self.source[b] = 'inferred' if added else 'auto'
        hh = sec.get('hh')
        if hh in ('16', '8') and self.hh_present is not None and not self.hh_present(b): hh = None   # compás escaso: sin hi-hat inventado
        return add_hh(det, hh), True

    def patch(self, b, fn, fill=True):
        """aplicar una corrección parcial del músico sobre el compás generado (p. ej. 'tiempos 1-2 perfectos, 3-4 así').
        fill=False: la corrección deja el compás como groove (no se marca 'fill'; lección crushcrushcrush c. 8)"""
        self._patches = getattr(self, '_patches', {}); self._patches[b] = (fn, fill)

    def check_count(self):
        """LECCIÓN PRINCIPAL (Prófugos): contar mal los compases deja la partitura inservible. Las secciones deben ser
        contiguas, sin huecos ni solapes, y cubrir exactamente todos los compases de la rejilla (que a su vez debe llegar
        hasta el último golpe de batería). Falla en voz alta en vez de producir una partitura con el conteo roto."""
        nbars = len(self.down) - 1 if self.down is not None else None
        exp = 1
        for sec in self.sections:
            assert sec['a'] == exp, f"hueco/solape antes de {sec['name']}: empieza en {sec['a']}, se esperaba {exp}"
            assert sec['z'] >= sec['a'], f"sección vacía {sec['name']}"
            exp = sec['z'] + 1
        if nbars is not None:
            assert exp - 1 == nbars, f"las secciones cubren {exp - 1} compases pero la rejilla tiene {nbars}"
        return [(s['name'], s['z'] - s['a'] + 1) for s in self.sections]

    def build(self, title_ctrl=None):
        self.counts = self.check_count()
        S = self.S
        for sec in self.sections:
            prev, run, first = None, 0, True
            for b in range(sec['a'], sec['z'] + 1):
                sp, is_fill = self.bar_for(b, sec)
                if b in getattr(self, '_patches', {}):
                    fn, fl = self._patches[b]
                    sp = fn(sp); self.source[b] = 'user'; is_fill = fl
                    if fl: self.fills.add(b)
                    else: self.fills.discard(b)
                ctrl = getattr(self, 'extra_ctrl', {}).get(b, '')
                if first:
                    ctrl += ('' if sec.get('noreh') else reh(sec['name'])) + (below(sec['t']) if sec.get('t') else '') + (above(sec['note'], 2) if sec.get('note') else '')
                if is_fill and not first and b not in self.ovr: ctrl += above('fill', 1)
                has_extra = bool(getattr(self, 'extra_ctrl', {}).get(b))
                empty = not sp.h and not sp.f and not sp.tupb
                same = prev is not None and spec_key(sp) == spec_key(prev) and not sp.tupb and not getattr(prev, 'tupb', None)
                if same and not ctrl and not has_extra:
                    run += 1
                else:
                    if run:
                        S.rpt(run, prev); run = 0
                    if empty:
                        S.rest(1, ctrl, sb=first); prev = None
                    else:
                        S.bar(sp, ctrl, sb=first); prev = sp
                self.kind[b] = 'fill' if is_fill else 'groove'
                first = False
            if run: S.rpt(run, prev)
            S.body[-1] = S.body[-1].replace('<measure>', '<measure right="dbl">', 1) if '<measure>' in S.body[-1][:60] else S.body[-1]
        return S
