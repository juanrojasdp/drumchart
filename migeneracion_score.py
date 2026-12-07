"""Partitura de batería de Mi Generación (Poligamia, cover) — 4/4, ~135 BPM, sin click (tempo 132-138)."""
import json, sys
sys.path.insert(0, '/home/claude/drumchart')
from notation import BarSpec
from score import Score, reh, above, below, harm, dyn, cresc
from notation import bar_layers

FILLS = {int(k): v for k, v in json.load(open('/home/claude/drumchart/fills_migeneracion.json')).items() if not k.startswith('_')}
def E(h, f=None): return BarSpec.from_eighths(h, f, sub=16, group=4)
def fill(n):
    d = FILLS[n]; return BarSpec(d['hands'], d.get('feet'), d.get('ghost', []), d.get('grace'), d.get('acc', []), sub=16, group=4, tup=d.get('tup'))

KICK = 'BD,BD,-,BD,BD,BD,-,BD'                       # 1, 1&, 2&, 3, 3&, 4&
VERSE = E('HH,HH,HH+SD,HH,HH,HH,HH+SD,HH', KICK)
VERSEC = E('CR,HH,HH+SD,HH,HH,HH,HH+SD,HH', KICK)
PRE = E('HO,HH,HO+SD,HH,HO,HH,HO+SD,HH', KICK)
PREC = E('CR,HH,HO+SD,HH,HO,HH,HO+SD,HH', KICK)
# coro: campana del ride a tiempo, cuerpo a contratiempo; bombo en el 1 solo en el 1er compás de cada par
CORO_A = E('RB,R,RB+SD,R,RB,R,RB+SD,R', 'BD,BD,-,-,-,BD,-,BD')
CORO_AC = E('CR,R,RB+SD,R,RB,R,RB+SD,R', 'BD,BD,-,-,-,BD,-,BD')
CORO_B = E('RB,R,RB+SD,R,RB,R,RB+SD,R', '-,BD,-,-,-,BD,-,BD')
SOLO = E('R,-,R,-,R+SD,-,R,-', 'BD,-,-,BD,-,-,-,BD')       # medio tiempo, ride en negras
SOLOC = E('CR,-,R,-,R+SD,-,R,-', 'BD,-,-,BD,-,-,-,BD')
V3 = E('HO,-,HO+SD,-,HO,-,HO+SD,-', KICK)
V3C = E('CR,-,HO+SD,-,HO,-,HO+SD,-', KICK)
OUTRO = E('R,-,R,-,R,-,R+SD,-', 'BD,-,-,BD,-,-,-,-')
OUTROC = E('CR,-,R,-,R,-,R+SD,-', 'BD,-,-,BD,-,-,-,-')

S = Score()
S.rest(9, reh('INTRO') + above('gtr sola') + below('0:01'))
S.bar(fill(10), above('♩ ≈ 135 (sin click)', 1, big=True) + above('entra bat.', 3))


def bloque(name, t, g, gc, fill_bar, n=16, sb=True, label_sec=''):
    """sección de 2 mitades de 8: crash al inicio de cada mitad; el último compás es fill"""
    S.bar(gc, (reh(name) if name else '') + (below(t) if t else '') + label_sec, sb=sb)
    S.rpt(7, g)
    S.bar(gc, '')
    S.rpt(6, g)
    S.bar(fill(fill_bar), above('fill', 1), right='dbl')


bloque('ESTROFA 1', '0:19', VERSE, VERSEC, 26, label_sec=harm('C'))
bloque('PRE-CORO', '0:47', PRE, PREC, 42, label_sec=above('HH abierto en negras', 2))
# CORO 1: pares de compases (bombo en el 1 cada dos compases)
def coro(name, t, f_mid, f_end, sb=True):
    S.m(bar_layers(CORO_AC), reh(name) + below(t) + above('ride: ◇ campana a tiempo, x cuerpo a contratiempo', 2) + above('Cr. solo 1ª vez', 1), left='rptstart', sb=sb)
    S.m(bar_layers(CORO_B), above('3×', 4, big=True), right='rptend')
    S.X += [CORO_AC, CORO_B, CORO_A, CORO_B, CORO_A, CORO_B]
    S.bar(CORO_A)
    S.bar(fill(f_mid), above('fill', 4))
    S.m(bar_layers(CORO_AC), '', left='rptstart', sb=True)
    S.m(bar_layers(CORO_B), above('3×', 4, big=True), right='rptend')
    S.X += [CORO_AC, CORO_B, CORO_A, CORO_B, CORO_A, CORO_B]
    S.bar(CORO_A)
    S.bar(fill(f_end), above('fill', 1), right='dbl')

coro('CORO 1', '1:16', 50, 58)
# BREAK 1
S.bar(fill(59), reh('BREAK') + above('hits con la banda · HH sigue', 2) + below('1:43'), sb=True)
S.bar(fill(60)); S.bar(fill(61)); S.bar(fill(62), above('redoble', 3) + '<hairpin form="cres" tstamp="3.5" tstamp2="0m+4.9" place="below"/>', right='dbl')
bloque('ESTROFA 2', '1:51', VERSE, VERSEC, 78)
bloque('PRE-CORO', '2:19', PRE, PREC, 94)
coro('CORO 2', '2:48', 102, 110)
S.pb()
S.bar(SOLOC, reh('SOLO') + above('medio tiempo · ride en negras', 2) + below('3:16'), sb=True)
S.rpt(6, SOLO)
S.bar(fill(118), above('fill', 2))
S.bar(SOLOC)
S.rpt(6, SOLO)
S.bar(fill(126), above('fill', 1), right='dbl')
S.bar(fill(127), reh('BREAK') + above('hits con la banda · HH sigue', 2) + below('3:45'), sb=True)
S.bar(fill(128)); S.bar(fill(129)); S.bar(fill(130), above('redoble', 2), right='dbl')
S.bar(V3C, reh('ESTROFA 3') + above('HH abierto en negras', 2) + below('3:52'), sb=True)
S.rpt(6, V3)
S.bar(fill(138), '', right='dbl')
S.bar(V3C, reh('PRE-CORO') + below('4:06'))
S.rpt(5, V3, '', right='dbl')
S.bar(OUTROC, reh('OUTRO') + below('4:17'), sb=True)
S.bar(fill(146))
S.bar(OUTRO)
S.rpt(4, OUTRO)
S.bar(fill(152), above('fill', 2) + above('rit.', 3))
fin = ('<layer n="1"><note xml:id="fin" dur="4" pname="a" oct="5" head.shape="x" stem.dir="up"><artic artic="acc"/></note>'
       '<rest dur="4"/><rest dur="2"/></layer><layer n="2"><note dur="4" pname="f" oct="4" stem.dir="down"/>'
       '<space dur="4"/><space dur="2"/></layer>')
S.m(fin, above('CORTE · l.v.', 1, big=True) + '<fermata startid="#fin" place="above"/>' + below('gtr sola hasta el final', 2), right='end')
S.X.append(E('CR,-,-,-,-,-,-,-', 'BD,-,-,-,-,-,-,-'))

if __name__ == '__main__':
    print('compases expandidos:', len(S.X))
    mei = S.mei('MI GENERACIÓN', ['Poligamia (cover) · batería · ♩ ≈ 135 · 4/4 · sin click (132–138)',
                                   'Clave: x sobre el pentagrama = hi-hat (o = abierto) · x en la 5ª línea = ride · ◇ = campana del ride · x con línea adicional = crash'])
    open('/home/claude/mg/mg.mei', 'w').write(mei)
    files, log = S.render(mei, '/home/claude/mg/mgscore', scale=44, page_factor=float(sys.argv[1]) if len(sys.argv) > 1 else 1.0)
    print(files); print(log[:500])
